# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Drop-in critic-cutoff adaptive episode truncation for UWLab RSL-RL training.

Implements the four safeguards for sparse-reward SGS (and general RSL-RL) tasks:
1. Stopping rule every ``check_seconds`` (default 1.6 s) via PPO's critic ``V_phi(s_{t+1}) < T``
   (default ``T = 0.01 * R_eff``, i.e. 0.1 for NIST's ``100 * dt=0.1 = 10`` reward) or an optional
   undiscounted ``SuccessHead`` (``p_psi(s_{t+1}) < T_p``, default ``0.005``) trained via BCE on
   detached ``gamma = 1`` TD(lambda) episode outcomes.
2. Exact pre-reset timeout bootstrapping ``r_t + gamma * V_phi(s_{t+1}^{pre-reset})`` and GAE
   reset-boundary cutting (``d_term = 0, d_reset = 1``), with true successes and physical/safety
   terminations always taking strict precedence (``d_term = 1``, never bootstrapped).
3. Randomized 15% uncut reserve for online False-Cut Rate and Missed-Success Rate audits plus
   unbiased reserve-only success tracking.
4. Asymmetric PPO/SGS accounting: cuts bootstrap as timeouts for PPO, while official SGS records
   them as failures (``0``) inside the single merged environment reset.

When ``mode == "off"``, no termination term is added and no RNG, reward, done, or timeout tensor
is modified — training is bit-for-bit identical to stock UWLab while logging identical full-curve
metrics (timeout fraction, safety-termination fraction, successes/iter, sec/iter).
"""

from __future__ import annotations

import copy
import json
import os
import time
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict

_VALID_MODES = ("off", "critic", "success_head")
_SAFETY_TERM_CANDIDATES = ("abnormal", "abnormal_robot", "rod_oob", "solver_blowup")


@dataclass(frozen=True)
class CutoffConfig:
    """Configuration for critic-cutoff truncation and full-curve diagnostics."""

    mode: str = "off"
    check_seconds: float = 1.6
    threshold: float | None = None
    upper_threshold: float | None = None
    reserve_frac: float = 0.15
    success_head_lr: float = 3e-4
    success_head_epochs: int = 5
    success_head_minibatches: int = 4
    success_head_lam: float = 0.95
    success_head_max_grad_norm: float = 1.0
    metrics_filename: str = "cutoff_metrics.jsonl"

    def __post_init__(self) -> None:
        if self.mode not in _VALID_MODES:
            raise ValueError(f"Unsupported cutoff mode {self.mode!r}; expected one of {_VALID_MODES}.")
        if self.check_seconds <= 0.0:
            raise ValueError(f"check_seconds must be positive, got {self.check_seconds}.")
        if not 0.0 <= self.reserve_frac < 1.0:
            raise ValueError(f"reserve_frac must be in [0, 1), got {self.reserve_frac}.")
        if self.upper_threshold is not None and self.threshold is not None and self.upper_threshold <= self.threshold:
            raise ValueError(
                f"upper_threshold ({self.upper_threshold}) must be strictly greater than threshold ({self.threshold})."
            )


def _distributed_normalizer_update(normalizer: nn.Module, x: torch.Tensor, is_distributed: bool) -> None:
    """Synchronized Welford update for RSL-RL EmpiricalNormalization across DDP ranks."""
    if not getattr(normalizer, "training", False):
        return
    until = getattr(normalizer, "until", None)
    if until is not None and normalizer.count >= until:
        return
    if not is_distributed:
        normalizer.update(x)
        return
    x64 = x.reshape(-1, normalizer._mean.shape[-1]).double()
    stats = torch.cat((x64.new_tensor([float(len(x64))]), x64.sum(0), (x64 * x64).sum(0)))
    dist.all_reduce(stats)
    n = int(stats[0].item())
    if n == 0:
        return
    dim = normalizer._mean.shape[-1]
    mean_x = stats[1 : 1 + dim] / n
    var_x = (stats[1 + dim :] / n - mean_x.square()).clamp_min(0.0)
    mean_x = mean_x.to(normalizer._mean.dtype)[None]
    var_x = var_x.to(normalizer._var.dtype)[None]
    if isinstance(normalizer.count, torch.Tensor):
        normalizer.count.add_(n)
        count_val = float(normalizer.count.item())
    else:
        normalizer.count += n
        count_val = float(normalizer.count)
    rate = n / count_val
    delta_mean = mean_x - normalizer._mean
    normalizer._mean += rate * delta_mean
    normalizer._var += rate * (var_x - normalizer._var + delta_mean * (mean_x - normalizer._mean))
    normalizer._std = torch.sqrt(normalizer._var)


def _reset_module_parameters(module: nn.Module) -> None:
    """Re-initialize every learnable layer and running normalizer on a deep-copied critic."""
    for child in module.modules():
        if hasattr(child, "reset_parameters"):
            child.reset_parameters()
    normalizer = getattr(module, "obs_normalizer", None)
    if normalizer is not None and hasattr(normalizer, "_mean"):
        normalizer._mean.zero_()
        normalizer._var.fill_(1.0)
        normalizer._std.fill_(1.0)
        if isinstance(normalizer.count, torch.Tensor):
            normalizer.count.zero_()
        else:
            normalizer.count = 0


def compute_undiscounted_td_lambda_targets(
    p_values: torch.Tensor,
    p_last: torch.Tensor,
    dones: torch.Tensor,
    cuts: torch.Tensor,
    term_outcomes: torch.Tensor,
    cut_bootstrap_p: torch.Tensor,
    lam: float = 0.95,
) -> torch.Tensor:
    """Compute detached undiscounted (gamma=1) TD(lambda) targets for SuccessHead.

    Args:
        p_values: Predicted success probabilities ``p_psi(s_t)``, shape ``(T, N)``.
        p_last: Predicted success probability at the post-rollout state ``p_psi(s_T)``, shape ``(N,)``.
        dones: Episode-reset mask ``d_reset`` (true terminals, natural timeouts, and cuts), shape ``(T, N)``.
        cuts: Artificial critic-cut mask (subset of ``dones``), shape ``(T, N)``.
        term_outcomes: Binary outcome ``1.0`` on true success, ``0.0`` on failure/natural timeout, shape ``(T, N)``.
        cut_bootstrap_p: Pre-reset probability ``p_psi(s_{t+1}^{pre-reset})`` on cuts, shape ``(T, N)``.
        lam: TD(lambda) trace parameter in ``[0, 1]``.

    Returns:
        Detached targets in ``[0, 1]`` of shape ``(T, N)``.
    """
    steps = p_values.shape[0]
    targets = torch.zeros_like(p_values)
    next_target = p_last.detach()
    done_f = dones.float()
    cut_b = cuts.bool()
    for t in reversed(range(steps)):
        not_done = 1.0 - done_f[t]
        boundary_target = torch.where(cut_b[t], cut_bootstrap_p[t], term_outcomes[t])
        p_next = p_last if t == steps - 1 else p_values[t + 1]
        cont_target = (1.0 - lam) * p_next + lam * next_target
        target_t = (not_done * cont_target + done_f[t] * boundary_target).clamp(0.0, 1.0)
        targets[t] = target_t
        next_target = target_t
    return targets.detach()


class SuccessHead:
    """Independent critic copy predicting undiscounted episode success probability via BCE."""

    def __init__(
        self,
        critic_template: nn.Module,
        device: str | torch.device,
        cfg: CutoffConfig,
        is_distributed: bool = False,
        gpu_world_size: int = 1,
    ) -> None:
        self.device = torch.device(device)
        self.cfg = cfg
        self.is_distributed = is_distributed
        self.gpu_world_size = gpu_world_size
        self.model: nn.Module = copy.deepcopy(critic_template).to(self.device)
        _reset_module_parameters(self.model)
        self.model.train()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.success_head_lr)
        if self.is_distributed:
            self.broadcast_parameters()

    def broadcast_parameters(self) -> None:
        for tensor in self.model.state_dict().values():
            dist.broadcast(tensor, src=0)

    def logits(self, obs: TensorDict) -> torch.Tensor:
        return self.model(obs).squeeze(-1)

    @torch.no_grad()
    def prob(self, obs: TensorDict) -> torch.Tensor:
        return torch.sigmoid(self.logits(obs))

    def _update_normalizer(self, flat_obs: TensorDict) -> None:
        normalizer = getattr(self.model, "obs_normalizer", None)
        obs_groups = getattr(self.model, "obs_groups", None)
        if normalizer is None or not getattr(self.model, "obs_normalization", False) or not obs_groups:
            return
        rows = torch.cat([flat_obs[g] for g in obs_groups], dim=-1)
        _distributed_normalizer_update(normalizer, rows, self.is_distributed)

    def update(
        self,
        obs_seq: TensorDict,
        p_seq: torch.Tensor,
        last_obs: TensorDict,
        dones: torch.Tensor,
        cuts: torch.Tensor,
        term_outcomes: torch.Tensor,
        cut_bootstrap_p: torch.Tensor,
    ) -> dict[str, float]:
        """Train SuccessHead with BCE on detached undiscounted TD(lambda) targets."""
        with torch.no_grad():
            p_last = self.prob(last_obs)
            targets = compute_undiscounted_td_lambda_targets(
                p_values=p_seq,
                p_last=p_last,
                dones=dones,
                cuts=cuts,
                term_outcomes=term_outcomes,
                cut_bootstrap_p=cut_bootstrap_p,
                lam=self.cfg.success_head_lam,
            )
        flat_obs = obs_seq.flatten(0, 1)
        flat_targets = targets.flatten()
        batch_size = flat_targets.numel()
        total_loss = torch.zeros((), device=self.device)
        num_updates = 0
        self.model.train()
        for _ in range(self.cfg.success_head_epochs):
            perm = torch.randperm(batch_size, device=self.device)
            for mb_idx in perm.chunk(self.cfg.success_head_minibatches):
                if mb_idx.numel() == 0:
                    continue
                pred_logits = self.logits(flat_obs[mb_idx])
                loss = F.binary_cross_entropy_with_logits(pred_logits, flat_targets[mb_idx])
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if self.is_distributed:
                    for param in self.model.parameters():
                        if param.grad is not None:
                            dist.all_reduce(param.grad)
                            param.grad.div_(self.gpu_world_size)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.success_head_max_grad_norm)
                self.optimizer.step()
                total_loss += loss.detach()
                num_updates += 1
        self._update_normalizer(flat_obs)
        return {
            "cutoff/success_head_loss": float((total_loss / max(num_updates, 1)).item()),
            "cutoff/success_head_mean_p": float(p_seq.mean().item()),
            "cutoff/success_head_mean_target": float(flat_targets.mean().item()),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.model.load_state_dict(state["model"])
        if "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])
        if self.is_distributed:
            self.broadcast_parameters()


def critic_cutoff_term(env: Any) -> torch.Tensor:
    """Isaac Lab ``TerminationTermCfg(time_out=True)`` hook evaluated at ``s_{t+1}^{pre-reset}``."""
    controller = getattr(env, "_cutoff_controller", None)
    if controller is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return controller.evaluate_pre_reset(env)


def configure_cutoff(env_cfg: Any, cutoff_cfg: CutoffConfig) -> Any:
    """Attach the critic-cutoff timeout termination term before ``gym.make`` when enabled.

    When ``cutoff_cfg.mode == "off"``, ``env_cfg`` is returned completely untouched.
    """
    if cutoff_cfg.mode == "off":
        return env_cfg
    from isaaclab.managers import TerminationTermCfg

    env_cfg.terminations.critic_cutoff = TerminationTermCfg(func=critic_cutoff_term, time_out=True)
    return env_cfg


def resolve_effective_success_reward(env: Any) -> float:
    """Infer actual per-episode sparse success reward ``weight * step_dt`` from RewardManager."""
    step_dt = float(getattr(env, "step_dt", 0.1))
    reward_manager = getattr(env, "reward_manager", None)
    if reward_manager is not None:
        try:
            term_cfg = reward_manager.get_term_cfg("success_reward")
            return float(term_cfg.weight) * step_dt
        except Exception:
            pass
    return 100.0 * step_dt


def _detect_success_mask(env: Any, num_envs: int, device: torch.device) -> torch.Tensor:
    """Read this step's binary episode-success mask without recomputing physics."""
    term_mgr = getattr(env, "termination_manager", None)
    if term_mgr is not None:
        try:
            return term_mgr.get_term("success").bool()
        except Exception:
            pass
    reward_mgr = getattr(env, "reward_manager", None)
    if reward_mgr is not None:
        try:
            ctx = reward_mgr.get_term_cfg("progress_context").func
            if hasattr(ctx, "success"):
                return ctx.success.bool()
        except Exception:
            pass
    return torch.zeros(num_envs, dtype=torch.bool, device=device)


def _detect_natural_timeout_mask(env: Any, num_envs: int, device: torch.device) -> torch.Tensor:
    term_mgr = getattr(env, "termination_manager", None)
    if term_mgr is not None:
        try:
            return term_mgr.get_term("time_out").bool()
        except Exception:
            pass
    return torch.zeros(num_envs, dtype=torch.bool, device=device)


def _detect_safety_terms(env: Any, num_envs: int, device: torch.device) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    term_mgr = getattr(env, "termination_manager", None)
    if term_mgr is None:
        return out
    for name in _SAFETY_TERM_CANDIDATES:
        try:
            out[name] = term_mgr.get_term(name).bool()
        except Exception:
            continue
    return out


def _get_reset_family_info(env: Any) -> tuple[list[str], torch.Tensor | None]:
    """Return ``(family_names, per_env_family_ids)`` for NIST ``reset_accumulator`` if present."""
    event_mgr = getattr(env, "event_manager", None)
    if event_mgr is None:
        return [], None
    try:
        reset_term = event_mgr.get_term_cfg("reset_positioning").func
        names = list(getattr(reset_term, "names", []))
        tags = getattr(reset_term, "sampled_tags", None)
        if names and tags is not None:
            return names, tags
    except Exception:
        pass
    return [], None


class CriticCutoffController:
    """Coordinates critic-cutoff truncation, exact pre-reset bootstrapping, audits, and logging."""

    def __init__(self, runner: Any, cfg: CutoffConfig) -> None:
        self.runner = runner
        self.cfg = cfg
        self.env = runner.env
        self.unwrapped = runner.env.unwrapped
        self.device = torch.device(runner.device)
        self.num_envs = int(self.unwrapped.num_envs)
        self.step_dt = float(getattr(self.unwrapped, "step_dt", 0.1))
        self.max_episode_length = int(self.unwrapped.max_episode_length)
        self.every = max(1, round(cfg.check_seconds / self.step_dt))
        self.effective_success_reward = resolve_effective_success_reward(self.unwrapped)

        if cfg.threshold is not None:
            self.threshold = float(cfg.threshold)
        elif cfg.mode == "critic":
            self.threshold = 0.01 * self.effective_success_reward
        elif cfg.mode == "success_head":
            self.threshold = 0.005
        else:
            self.threshold = 0.0

        self.upper_threshold: float | None = (
            float(cfg.upper_threshold) if (cfg.upper_threshold is not None and cfg.mode != "off") else None
        )
        if self.upper_threshold is not None and self.upper_threshold <= self.threshold:
            raise ValueError(
                f"Resolved upper_threshold ({self.upper_threshold}) must exceed threshold ({self.threshold})."
            )

        self.is_distributed = bool(getattr(runner, "is_distributed", False))
        self.gpu_global_rank = int(getattr(runner, "gpu_global_rank", 0))
        self.gpu_world_size = int(getattr(runner, "gpu_world_size", 1))

        # Critic observation groups needed to evaluate V_phi / p_psi at pre-reset states.
        obs_groups = runner.cfg.get("obs_groups", {})
        self.critic_obs_groups: list[str] = list(obs_groups.get("critic", obs_groups.get("actor", [])))
        self.steps_per_env = int(runner.cfg["num_steps_per_env"])

        # Reserve state (strictly NOT allocated/drawn when mode == "off" for bit-for-bit parity).
        self.active = cfg.mode != "off"
        self.protected: torch.Tensor | None = None
        self.flagged: torch.Tensor | None = None
        self.flagged_upper: torch.Tensor | None = None
        self._rng: torch.Generator | None = None
        if self.active:
            seed = int(runner.cfg.get("seed", 42)) + 10007 + 997 * self.gpu_global_rank
            self._rng = torch.Generator(device=self.device).manual_seed(seed)
            self.protected = torch.rand(self.num_envs, generator=self._rng, device=self.device) < cfg.reserve_frac
            self.flagged = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            self.flagged_upper = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # Optional undiscounted SuccessHead.
        self.success_head: SuccessHead | None = None
        if cfg.mode == "success_head":
            raw_critic = getattr(runner.alg, "_raw_critic", runner.alg.critic)
            self.success_head = SuccessHead(
                raw_critic,
                device=self.device,
                cfg=cfg,
                is_distributed=self.is_distributed,
                gpu_world_size=self.gpu_world_size,
            )

        # Per-step transient handoff between evaluate_pre_reset() and process_env_step().
        self._last_cut_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._last_cut_is_upper = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._last_cut_bootstrap_v = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._last_cut_bootstrap_p = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._last_cut_steps_remaining = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._last_pre_reset_families: torch.Tensor | None = None
        self._last_step_obs: TensorDict | None = None

        # SuccessHead rollout buffer (list of tuples per rollout step).
        self._sh_buffer: list[tuple[TensorDict, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self._sh_last_obs: TensorDict | None = None
        self._sh_last_metrics: dict[str, float] = {}

        # Per-iteration & cumulative counters (float64 tensors for clean DDP all_reduce).
        self._family_names, _ = _get_reset_family_info(self.unwrapped)
        self._iter_counts: dict[str, float] = {}
        self._cum_counts: dict[str, float] = {
            "reserve_episodes": 0.0,
            "reserve_successes": 0.0,
            "reserve_flagged": 0.0,
            "reserve_flagged_successes": 0.0,
            "reserve_flagged_upper": 0.0,
            "reserve_flagged_upper_failures": 0.0,
            "cuts": 0.0,
            "lower_cuts": 0.0,
            "upper_cuts": 0.0,
            "episodes": 0.0,
            "steps_saved": 0.0,
        }
        self._reset_iter_counts()
        self._start_wall = time.perf_counter()

        log_dir = getattr(runner.logger, "log_dir", None)
        self.metrics_path = os.path.join(log_dir, cfg.metrics_filename) if log_dir else None
        if log_dir and self.gpu_global_rank == 0:
            os.makedirs(log_dir, exist_ok=True)
            meta = {
                **asdict(cfg),
                "resolved_threshold": self.threshold,
                "resolved_upper_threshold": self.upper_threshold,
                "every_steps": self.every,
                "step_dt": self.step_dt,
                "max_episode_length": self.max_episode_length,
                "effective_success_reward": self.effective_success_reward,
                "num_envs_per_rank": self.num_envs,
                "world_size": self.gpu_world_size,
            }
            with open(os.path.join(log_dir, "cutoff_config.json"), "w") as f:
                json.dump(meta, f, indent=2)

        # Install hooks on env, alg, and logger.
        if self.active:
            self.unwrapped._cutoff_controller = self
        runner._cutoff_controller = self

        self._inner_env_step = self.env.step
        self.env.step = self._wrapped_env_step

        self._inner_process_env_step = runner.alg.process_env_step
        runner.alg.process_env_step = self._wrapped_process_env_step

        self._inner_alg_update = runner.alg.update
        runner.alg.update = self._wrapped_alg_update

        self._inner_logger_log = runner.logger.log
        runner.logger.log = self._wrapped_logger_log

    def _reset_iter_counts(self) -> None:
        self._iter_counts = {
            "episodes": 0.0,
            "successes": 0.0,
            "natural_timeouts": 0.0,
            "safety_terms": 0.0,
            "cuts": 0.0,
            "lower_cuts": 0.0,
            "upper_cuts": 0.0,
            "checks": 0.0,
            "steps_saved": 0.0,
            "reserve_episodes": 0.0,
            "reserve_successes": 0.0,
            "reserve_flagged": 0.0,
            "reserve_flagged_successes": 0.0,
            "reserve_flagged_upper": 0.0,
            "reserve_flagged_upper_failures": 0.0,
            **{f"term_{k}": 0.0 for k in _SAFETY_TERM_CANDIDATES},
            **{f"step_share_{name}": 0.0 for name in self._family_names},
            **{f"live_ep_{name}": 0.0 for name in self._family_names},
            **{f"live_succ_{name}": 0.0 for name in self._family_names},
            **{f"reserve_ep_{name}": 0.0 for name in self._family_names},
            **{f"reserve_succ_{name}": 0.0 for name in self._family_names},
        }

    def _compute_pre_reset_obs(self, env: Any, env_ids: torch.Tensor) -> TensorDict:
        """Compute exact pre-reset observations ``s_{t+1}^{pre-reset}`` for the requested env IDs."""
        obs_mgr = env.observation_manager
        if self.critic_obs_groups:
            raw = {g: obs_mgr.compute_group(g, update_history=False) for g in self.critic_obs_groups}
        else:
            raw = obs_mgr.compute(update_history=False)
        sliced = {k: v[env_ids].to(self.device) for k, v in raw.items() if isinstance(v, torch.Tensor)}
        return TensorDict(sliced, batch_size=[int(env_ids.numel())], device=self.device)

    @torch.no_grad()
    def evaluate_pre_reset(self, env: Any) -> torch.Tensor:
        """Called inside ``TerminationManager.compute()`` at state ``s_{t+1}^{pre-reset}``."""
        zeros = torch.zeros(self.num_envs, dtype=torch.bool, device=env.device)
        with torch.inference_mode(False):
            self._last_cut_mask.zero_()
            self._last_cut_is_upper.zero_()
            self._last_cut_bootstrap_v.zero_()
            self._last_cut_bootstrap_p.zero_()
            self._last_cut_steps_remaining.zero_()
        if not self.active:
            return zeros

        term_mgr = env.termination_manager
        # All prior termination terms (true terminals + natural time_out) have already run.
        already_done = term_mgr._terminated_buf | term_mgr._truncated_buf
        ep_len = env.episode_length_buf
        check = (~already_done) & (ep_len > 0) & (ep_len % self.every == 0)
        # Never cut an episode already in a success state (relevant for non-terminating tasks).
        success_now = _detect_success_mask(env, self.num_envs, env.device)
        check = check & ~success_now
        if not check.any():
            return zeros

        check_ids = check.nonzero(as_tuple=False).flatten()
        self._iter_counts["checks"] += float(check_ids.numel())
        obs_check = self._compute_pre_reset_obs(env, check_ids)

        critic_v = self.runner.alg.critic(obs_check).squeeze(-1).detach()
        if self.cfg.mode == "critic":
            score = critic_v
            pred_p = None
        else:
            assert self.success_head is not None
            pred_p = self.success_head.prob(obs_check).detach()
            score = pred_p

        finite = torch.isfinite(score) & torch.isfinite(critic_v)
        low_sub = finite & (score < self.threshold)
        if self.upper_threshold is not None:
            high_sub = finite & (score > self.upper_threshold)
        else:
            high_sub = torch.zeros_like(low_sub)

        assert self.protected is not None and self.flagged is not None and self.flagged_upper is not None
        check_ids_dev = check_ids.to(self.device)
        prot_sub = self.protected[check_ids_dev]
        flagged_low_sub = low_sub & prot_sub
        flagged_high_sub = high_sub & prot_sub
        cut_low_sub = low_sub & ~prot_sub
        cut_high_sub = high_sub & ~prot_sub
        cut_sub = cut_low_sub | cut_high_sub

        with torch.inference_mode(False):
            if flagged_low_sub.any():
                self.flagged[check_ids_dev[flagged_low_sub]] = True
            if flagged_high_sub.any():
                self.flagged_upper[check_ids_dev[flagged_high_sub]] = True
            if cut_sub.any():
                cut_ids_dev = check_ids_dev[cut_sub]
                self._last_cut_mask[cut_ids_dev] = True
                if cut_high_sub.any():
                    self._last_cut_is_upper[check_ids_dev[cut_high_sub]] = True
                self._last_cut_bootstrap_v[cut_ids_dev] = critic_v[cut_sub].float()
                self._last_cut_steps_remaining[cut_ids_dev] = (
                    (self.max_episode_length - ep_len[check_ids[cut_sub]].to(self.device)).clamp_min(0).float()
                )
                if pred_p is not None:
                    self._last_cut_bootstrap_p[cut_ids_dev] = pred_p[cut_sub].float()

        cut_out = torch.zeros(self.num_envs, dtype=torch.bool, device=env.device)
        if cut_sub.any():
            cut_out[check_ids[cut_sub]] = True
        return cut_out

    def _wrapped_env_step(self, actions: torch.Tensor):
        # Capture pre-reset family IDs before env.step() resets finished environments.
        if self._family_names:
            _, tags = _get_reset_family_info(self.unwrapped)
            if tags is not None:
                self._last_pre_reset_families = tags.detach().clone()
                for i, name in enumerate(self._family_names):
                    self._iter_counts[f"step_share_{name}"] += float((tags == i).sum().item())
        # Cache s_t observations for SuccessHead training if enabled.
        if self.success_head is not None:
            st = self.runner.alg.storage
            if st.step < st.num_transitions_per_env:
                self._last_step_obs = st.observations[st.step]

        obs, rewards, dones, extras = self._inner_env_step(actions)
        return obs, rewards, dones, extras

    def _wrapped_process_env_step(
        self,
        obs: TensorDict,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        extras: dict[str, Any],
    ) -> dict[str, torch.Tensor]:
        done_b = dones.bool().reshape(-1).to(self.device)
        success_b = _detect_success_mask(self.unwrapped, self.num_envs, self.device)
        natural_to_b = _detect_natural_timeout_mask(self.unwrapped, self.num_envs, self.device)
        safety_map = _detect_safety_terms(self.unwrapped, self.num_envs, self.device)
        safety_any = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        for m in safety_map.values():
            safety_any |= m.to(self.device)

        # Gate cuts by extras["time_outs"] so true terminations (incl. post-step NaN sanitize) ALWAYS win.
        if self.active:
            time_outs = extras.get("time_outs")
            if time_outs is not None:
                time_outs_b = time_outs.bool().reshape(-1).to(self.device)
                effective_cut = self._last_cut_mask & time_outs_b
            else:
                effective_cut = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        else:
            effective_cut = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # Clear extras["time_outs"] on artificial cuts so RSL-RL does NOT double-bootstrap from V_phi(s_t).
        extras_for_ppo = extras
        if self.active and effective_cut.any() and "time_outs" in extras:
            extras_for_ppo = dict(extras)
            cleaned_to = extras["time_outs"].clone()
            cleaned_to[effective_cut.to(cleaned_to.device)] = False
            extras_for_ppo["time_outs"] = cleaned_to

        step_idx = self.runner.alg.storage.step
        step_dict = self._inner_process_env_step(obs, rewards, dones, extras_for_ppo)

        # Exact pre-reset timeout bootstrapping: y_t = r_t + gamma * V_phi(s_{t+1}^{pre-reset}).
        if self.active and effective_cut.any():
            boot = self.runner.alg.gamma * self._last_cut_bootstrap_v[effective_cut]
            self.runner.alg.storage.rewards[step_idx, effective_cut, 0] += boot.to(
                self.runner.alg.storage.rewards.dtype
            )

        # Record transition for SuccessHead undiscounted TD(lambda) training.
        if self.success_head is not None and self._last_step_obs is not None:
            obs_t = TensorDict(
                {k: self._last_step_obs[k].detach().clone() for k in self.critic_obs_groups if k in self._last_step_obs.keys()},
                batch_size=[self.num_envs],
                device=self.device,
            )
            p_t = self.success_head.prob(obs_t).detach().clone()
            term_outcome = (success_b & done_b & ~effective_cut).float().clone()
            cut_boot_p = torch.where(effective_cut, self._last_cut_bootstrap_p, torch.zeros_like(p_t)).detach().clone()
            self._sh_buffer.append((obs_t, p_t, done_b.clone(), effective_cut.clone(), term_outcome, cut_boot_p))
            if len(self._sh_buffer) == self.steps_per_env:
                self._sh_last_obs = TensorDict(
                    {k: obs[k].detach().clone() for k in self.critic_obs_groups if k in obs.keys()},
                    batch_size=[self.num_envs],
                    device=self.device,
                )

        # Episode accounting & online reserve audits.
        if done_b.any():
            n_done = float(done_b.sum().item())
            self._iter_counts["episodes"] += n_done
            self._iter_counts["successes"] += float((done_b & success_b).sum().item())
            self._iter_counts["safety_terms"] += float((done_b & safety_any & ~success_b).sum().item())
            self._iter_counts["natural_timeouts"] += float(
                (done_b & natural_to_b & ~success_b & ~safety_any & ~effective_cut).sum().item()
            )
            for name, m in safety_map.items():
                self._iter_counts[f"term_{name}"] += float((done_b & m.to(self.device)).sum().item())
            if self._last_pre_reset_families is not None and self._family_names:
                done_ids_all = done_b.nonzero(as_tuple=False).flatten()
                done_fam_all = self._last_pre_reset_families[done_ids_all]
                done_succ_all = success_b[done_ids_all]
                for i, name in enumerate(self._family_names):
                    fm = done_fam_all == i
                    if fm.any():
                        self._iter_counts[f"live_ep_{name}"] += float(fm.sum().item())
                        self._iter_counts[f"live_succ_{name}"] += float((fm & done_succ_all).sum().item())

            if self.active:
                if effective_cut.any():
                    n_cuts = float(effective_cut.sum().item())
                    n_upper = float((effective_cut & self._last_cut_is_upper).sum().item())
                    self._iter_counts["cuts"] += n_cuts
                    self._iter_counts["upper_cuts"] += n_upper
                    self._iter_counts["lower_cuts"] += n_cuts - n_upper
                    # Note: episode_length_buf was already reset to 0 for cut envs; approximate remaining
                    # via check cadence if needed, or exact pre-reset saved below.
                    self._iter_counts["steps_saved"] += float(self._last_steps_saved_on_cut(effective_cut))

                assert (
                    self.protected is not None
                    and self.flagged is not None
                    and self.flagged_upper is not None
                    and self._rng is not None
                )
                done_ids = done_b.nonzero(as_tuple=False).flatten()
                prot_done = self.protected[done_ids]
                if prot_done.any():
                    res_ids = done_ids[prot_done]
                    res_succ = success_b[res_ids]
                    res_flag = self.flagged[res_ids]
                    res_flag_upper = self.flagged_upper[res_ids]
                    self._iter_counts["reserve_episodes"] += float(res_ids.numel())
                    self._iter_counts["reserve_successes"] += float(res_succ.sum().item())
                    self._iter_counts["reserve_flagged"] += float(res_flag.sum().item())
                    self._iter_counts["reserve_flagged_successes"] += float((res_flag & res_succ).sum().item())
                    self._iter_counts["reserve_flagged_upper"] += float(res_flag_upper.sum().item())
                    self._iter_counts["reserve_flagged_upper_failures"] += float(
                        (res_flag_upper & ~res_succ).sum().item()
                    )
                    if self._last_pre_reset_families is not None and self._family_names:
                        res_fam = self._last_pre_reset_families[res_ids]
                        for i, name in enumerate(self._family_names):
                            fm = res_fam == i
                            if fm.any():
                                self._iter_counts[f"reserve_ep_{name}"] += float(fm.sum().item())
                                self._iter_counts[f"reserve_succ_{name}"] += float((fm & res_succ).sum().item())

                with torch.inference_mode(False):
                    self.flagged[done_ids] = False
                    self.flagged_upper[done_ids] = False
                    self.protected[done_ids] = (
                        torch.rand(done_ids.numel(), generator=self._rng, device=self.device) < self.cfg.reserve_frac
                    )

        return step_dict

    def _last_steps_saved_on_cut(self, effective_cut: torch.Tensor) -> float:
        # Cached during evaluate_pre_reset when available.
        saved = getattr(self, "_last_cut_steps_remaining", None)
        if saved is None:
            return 0.0
        return float(saved[effective_cut].sum().item())

    def _wrapped_alg_update(self, *args, **kwargs):
        result = self._inner_alg_update(*args, **kwargs)
        if self.success_head is not None and len(self._sh_buffer) == self.steps_per_env and self._sh_last_obs is not None:
            obs_seq = TensorDict(
                {
                    k: torch.stack([b[0][k] for b in self._sh_buffer], dim=0).clone()
                    for k in self._sh_buffer[0][0].keys()
                },
                batch_size=[self.steps_per_env, self.num_envs],
                device=self.device,
            )
            p_seq = torch.stack([b[1] for b in self._sh_buffer], dim=0).clone()
            dones = torch.stack([b[2] for b in self._sh_buffer], dim=0).clone()
            cuts = torch.stack([b[3] for b in self._sh_buffer], dim=0).clone()
            term_outcomes = torch.stack([b[4] for b in self._sh_buffer], dim=0).clone()
            cut_boot_p = torch.stack([b[5] for b in self._sh_buffer], dim=0).clone()
            last_obs = TensorDict(
                {k: v.clone() for k, v in self._sh_last_obs.items()},
                batch_size=[self.num_envs],
                device=self.device,
            )
            self._sh_last_metrics = self.success_head.update(
                obs_seq=obs_seq,
                p_seq=p_seq,
                last_obs=last_obs,
                dones=dones,
                cuts=cuts,
                term_outcomes=term_outcomes,
                cut_bootstrap_p=cut_boot_p,
            )
        self._sh_buffer.clear()
        self._sh_last_obs = None
        return result

    def _all_reduce_counts(self) -> dict[str, float]:
        keys = list(self._iter_counts.keys())
        vec = torch.tensor([self._iter_counts[k] for k in keys], dtype=torch.float64, device=self.device)
        if self.is_distributed:
            dist.all_reduce(vec, op=dist.ReduceOp.SUM)
        return dict(zip(keys, vec.tolist()))

    def _collect_env_sgs_metrics(self) -> dict[str, float]:
        out: dict[str, float] = {}
        event_mgr = getattr(self.unwrapped, "event_manager", None)
        if event_mgr is not None:
            try:
                reset_term = event_mgr.get_term_cfg("reset_positioning").func
                sr = reset_term.success_rate
                out["sgs/mean_success_rate"] = float(sr.mean().item())
                probs = getattr(reset_term, "last_sampling_probs", None)
                membership = getattr(reset_term, "_tag_membership", None)
                names = getattr(reset_term, "names", [])
                if membership is not None and probs is not None:
                    counts = membership.sum(dim=0).clamp_min(1.0)
                    fam_sr = (sr @ membership) / counts
                    fam_p = probs @ membership
                    for i, name in enumerate(names):
                        out[f"sgs/success_rate/{name}"] = float(fam_sr[i].item())
                        out[f"sgs/prob/{name}"] = float(fam_p[i].item())
            except Exception:
                pass
        curr_mgr = getattr(self.unwrapped, "curriculum_manager", None)
        if curr_mgr is not None:
            try:
                grav = curr_mgr.cfg.gravity.func
                out["curriculum/gravity_frac"] = float(grav.difficulty_frac)
            except Exception:
                pass
        return out

    def _wrapped_logger_log(
        self,
        it: int,
        start_it: int,
        total_it: int,
        collect_time: float,
        learn_time: float,
        loss_dict: dict[str, float],
        stats_dict: dict[str, float],
        *args,
        **kwargs,
    ) -> None:
        counts = self._all_reduce_counts()
        self._reset_iter_counts()

        for k in self._cum_counts:
            self._cum_counts[k] += counts.get(k, 0.0)

        episodes = counts["episodes"]
        denom_ep = max(episodes, 1.0)
        sec_per_iter = float(collect_time + learn_time)
        total_steps = self.steps_per_env * self.num_envs * self.gpu_world_size

        extra_stats: dict[str, float] = {
            "train/episodes": episodes,
            "train/successes_per_iter": counts["successes"],
            "train/success_fraction": counts["successes"] / denom_ep,
            "train/timeout_fraction": counts["natural_timeouts"] / denom_ep,
            "train/safety_term_fraction": counts["safety_terms"] / denom_ep,
            "cutoff/cuts_per_iter": counts["cuts"],
            "cutoff/cut_fraction": counts["cuts"] / denom_ep,
            "cutoff/lower_cuts_per_iter": counts["lower_cuts"],
            "cutoff/lower_cut_fraction": counts["lower_cuts"] / denom_ep,
            "cutoff/upper_cuts_per_iter": counts["upper_cuts"],
            "cutoff/upper_cut_fraction": counts["upper_cuts"] / denom_ep,
            "cutoff/checks": counts["checks"],
            "cutoff/steps_saved": counts["steps_saved"],
            "performance/sec_per_iter": sec_per_iter,
            "performance/collect_sec": float(collect_time),
            "performance/learn_sec": float(learn_time),
            "performance/steps_per_sec": float(total_steps / max(sec_per_iter, 1e-9)),
            "performance/wall_time_s": float(time.perf_counter() - self._start_wall),
        }
        for name in _SAFETY_TERM_CANDIDATES:
            if counts.get(f"term_{name}", 0.0) > 0.0:
                extra_stats[f"train/term_{name}_fraction"] = counts[f"term_{name}"] / denom_ep

        if self._family_names:
            total_step_slots = max(sum(counts[f"step_share_{n}"] for n in self._family_names), 1.0)
            live_fam_rates: list[float] = []
            for name in self._family_names:
                extra_stats[f"train/step_share/{name}"] = counts[f"step_share_{name}"] / total_step_slots
                l_ep = counts[f"live_ep_{name}"]
                if l_ep > 0.0:
                    l_rate = counts[f"live_succ_{name}"] / l_ep
                    extra_stats[f"train/live_success_rate/{name}"] = l_rate
                    live_fam_rates.append(l_rate)
            if live_fam_rates:
                extra_stats["train/live_mean_success_rate"] = sum(live_fam_rates) / len(live_fam_rates)

        if self.active:
            res_ep = counts["reserve_episodes"]
            res_succ = counts["reserve_successes"]
            res_flag = counts["reserve_flagged"]
            res_flag_succ = counts["reserve_flagged_successes"]
            res_flag_u = counts["reserve_flagged_upper"]
            res_flag_u_fail = counts["reserve_flagged_upper_failures"]
            extra_stats.update({
                "cutoff/reserve_episodes": res_ep,
                "cutoff/reserve_successes": res_succ,
                "cutoff/reserve_flagged": res_flag,
                "cutoff/reserve_flagged_successes": res_flag_succ,
                "cutoff/reserve_flagged_upper": res_flag_u,
                "cutoff/reserve_flagged_upper_failures": res_flag_u_fail,
                "cutoff/reserve_success_rate": res_succ / max(res_ep, 1.0),
                "cutoff/false_cut_rate": res_flag_succ / max(res_flag, 1.0),
                "cutoff/missed_success_rate": res_flag_succ / max(res_succ, 1.0),
                "cutoff/false_mastery_rate": res_flag_u_fail / max(res_flag_u, 1.0),
                "cutoff/cum_false_cut_rate": self._cum_counts["reserve_flagged_successes"]
                / max(self._cum_counts["reserve_flagged"], 1.0),
                "cutoff/cum_missed_success_rate": self._cum_counts["reserve_flagged_successes"]
                / max(self._cum_counts["reserve_successes"], 1.0),
                "cutoff/cum_false_mastery_rate": self._cum_counts["reserve_flagged_upper_failures"]
                / max(self._cum_counts["reserve_flagged_upper"], 1.0),
                "cutoff/cum_cut_fraction": self._cum_counts["cuts"] / max(self._cum_counts["episodes"], 1.0),
            })
            fam_rates: list[float] = []
            for name in self._family_names:
                f_ep = counts[f"reserve_ep_{name}"]
                if f_ep > 0.0:
                    rate = counts[f"reserve_succ_{name}"] / f_ep
                    extra_stats[f"cutoff/reserve_success_rate/{name}"] = rate
                    fam_rates.append(rate)
            if fam_rates:
                extra_stats["cutoff/reserve_mean_success_rate"] = sum(fam_rates) / len(fam_rates)

        extra_stats.update(self._sh_last_metrics)
        extra_stats.update(self._collect_env_sgs_metrics())

        merged_stats = dict(stats_dict)
        merged_stats.update(extra_stats)

        if self.metrics_path and self.gpu_global_rank == 0:
            record = {
                "iteration": int(it),
                "total_steps": int((it + 1) * total_steps),
                **extra_stats,
                **{f"loss/{k}": float(v) for k, v in loss_dict.items()},
                "ppo/learning_rate": float(stats_dict.get("Optimizer/learning_rate", 0.0)),
                "ppo/mean_policy_std": float(stats_dict.get("Model/mean_policy_std", 0.0)),
            }
            with open(self.metrics_path, "a") as f:
                f.write(json.dumps(record) + "\n")

        self._inner_logger_log(
            it,
            start_it,
            total_it,
            collect_time,
            learn_time,
            loss_dict,
            merged_stats,
            *args,
            **kwargs,
        )

    def state_dict(self) -> dict[str, Any]:
        state: dict[str, Any] = {
            "cfg": asdict(self.cfg),
            "threshold": self.threshold,
            "upper_threshold": self.upper_threshold,
            "cum_counts": dict(self._cum_counts),
        }
        if self.success_head is not None:
            state["success_head"] = self.success_head.state_dict()
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "cum_counts" in state:
            for k, v in state["cum_counts"].items():
                if k in self._cum_counts:
                    self._cum_counts[k] = float(v)
        if self.success_head is not None and "success_head" in state:
            self.success_head.load_state_dict(state["success_head"])


def attach_cutoff(runner: Any, cutoff_cfg: CutoffConfig) -> CriticCutoffController:
    """Attach a ``CriticCutoffController`` to an ``OnPolicyRunner`` (even for ``mode='off'`` logging)."""
    return CriticCutoffController(runner, cutoff_cfg)
