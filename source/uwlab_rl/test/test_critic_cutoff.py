# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CPU unit tests for critic-cutoff truncation, bootstrapping, reserve audits, and SGS accounting."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from tensordict import TensorDict

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_module(name: str, rel_path: str):
    path = _REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


try:
    from uwlab_rl.rsl_rl.critic_cutoff import (
        CutoffConfig,
        attach_cutoff,
        compute_undiscounted_td_lambda_targets,
        critic_cutoff_term,
    )
    from uwlab_tasks.manager_based.manipulation.nist.utils.success_monitor import SuccessMonitor
except ModuleNotFoundError:
    _cc = _load_module("critic_cutoff", "source/uwlab_rl/uwlab_rl/rsl_rl/critic_cutoff.py")
    _sm = _load_module("success_monitor", "source/uwlab_tasks/uwlab_tasks/manager_based/manipulation/nist/utils/success_monitor.py")
    CutoffConfig = _cc.CutoffConfig
    attach_cutoff = _cc.attach_cutoff
    compute_undiscounted_td_lambda_targets = _cc.compute_undiscounted_td_lambda_targets
    critic_cutoff_term = _cc.critic_cutoff_term
    SuccessMonitor = _sm.SuccessMonitor


class _FakeObsNormalizer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("_mean", torch.zeros(1, dim))
        self.register_buffer("_var", torch.ones(1, dim))
        self.register_buffer("_std", torch.ones(1, dim))
        self.count = 0
        self.until = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self._mean) / (self._std + 1e-6)

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        if not self.training:
            return
        n = x.shape[0]
        if n == 0:
            return
        mean_x = x.mean(dim=0, keepdim=True)
        var_x = x.var(dim=0, unbiased=False, keepdim=True)
        self.count += n
        rate = n / self.count
        delta = mean_x - self._mean
        self._mean += rate * delta
        self._var += rate * (var_x - self._var + delta * (mean_x - self._mean))
        self._std = torch.sqrt(self._var.clamp_min(1e-8))


class _LinearCritic(nn.Module):
    """Deterministic critic reading obs['proprio'][:, 0] directly when weights are set."""

    def __init__(self, dim: int = 4, use_norm: bool = False):
        super().__init__()
        self.obs_groups = ["proprio"]
        self.obs_normalization = use_norm
        self.obs_normalizer = _FakeObsNormalizer(dim) if use_norm else nn.Identity()
        self.net = nn.Linear(dim, 1)

    def forward(self, obs: TensorDict) -> torch.Tensor:
        x = self.obs_normalizer(obs["proprio"])
        return self.net(x)

    def reset(self, dones=None, hidden_state=None) -> None:
        pass


class _FakeTerminationManager:
    def __init__(self, num_envs: int, device: str = "cpu"):
        self.num_envs = num_envs
        self.device = device
        self._terminated_buf = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self._truncated_buf = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self._terms: dict[str, torch.Tensor] = {
            "success": torch.zeros(num_envs, dtype=torch.bool, device=device),
            "time_out": torch.zeros(num_envs, dtype=torch.bool, device=device),
            "abnormal": torch.zeros(num_envs, dtype=torch.bool, device=device),
            "rod_oob": torch.zeros(num_envs, dtype=torch.bool, device=device),
            "solver_blowup": torch.zeros(num_envs, dtype=torch.bool, device=device),
        }

    def get_term(self, name: str) -> torch.Tensor:
        return self._terms[name]


class _FakeEnv:
    """Minimal ManagerBasedRLEnv + RslRlVecEnvWrapper stub matching Isaac Lab 3.1.0 step order."""

    def __init__(
        self,
        num_envs: int,
        max_len: int = 160,
        step_dt: float = 0.1,
        success_weight: float = 100.0,
        enable_cutoff_term: bool = False,
        device: str = "cpu",
    ):
        self.num_envs = num_envs
        self.max_episode_length = max_len
        self.step_dt = step_dt
        self.device = torch.device(device)
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.termination_manager = _FakeTerminationManager(num_envs, device)
        self.reward_manager = SimpleNamespace(
            get_term_cfg=lambda name: SimpleNamespace(weight=success_weight if name == "success_reward" else 0.0)
        )
        # SGS stub matching NIST reset_accumulator.
        self.sgs_rates = torch.full((num_envs,), 0.5, device=device)
        self.sgs_monitor = SuccessMonitor(num_envs, 10, device, self.sgs_rates)
        self.reset_positioning = SimpleNamespace(
            names=["air", "assembled", "grasped"],
            sampled_tags=torch.arange(num_envs, device=device) % 3,
            sampled_slots=torch.arange(num_envs, device=device),
            success_rate=self.sgs_rates,
            success_monitor=self.sgs_monitor,
            last_sampling_probs=torch.ones(num_envs, device=device) / num_envs,
            _tag_membership=None,
        )
        self.event_manager = SimpleNamespace(
            get_term_cfg=lambda name: SimpleNamespace(func=self.reset_positioning)
        )
        self.curriculum_manager = SimpleNamespace(
            cfg=SimpleNamespace(gravity=SimpleNamespace(func=SimpleNamespace(difficulty_frac=0.3)))
        )
        self.enable_cutoff_term = enable_cutoff_term
        self.pre_reset_obs = torch.zeros(num_envs, 4, device=device)
        self.post_reset_obs = torch.full((num_envs, 4), 5.0, device=device)
        self.next_raw_reward = torch.zeros(num_envs, device=device)
        self.next_success = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.next_abnormal = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.next_timeout = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.sgs_recorded: list[tuple[list[int], list[float]]] = []
        self.observation_manager = SimpleNamespace(
            compute_group=lambda g, update_history=False: self.pre_reset_obs.clone(),
            compute=lambda update_history=False: {"proprio": self.pre_reset_obs.clone()},
        )
        self.unwrapped = self

    def step(self, actions: torch.Tensor):
        self.episode_length_buf += 1
        tm = self.termination_manager
        tm._terms["success"] = self.next_success.clone()
        tm._terms["abnormal"] = self.next_abnormal.clone()
        tm._terms["rod_oob"] = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        tm._terms["solver_blowup"] = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        tm._terms["time_out"] = self.next_timeout.clone() | (self.episode_length_buf >= self.max_episode_length)
        tm._terminated_buf = tm._terms["success"] | tm._terms["abnormal"]
        tm._truncated_buf = tm._terms["time_out"].clone()

        if self.enable_cutoff_term:
            cut_mask = critic_cutoff_term(self)
            tm._truncated_buf = tm._truncated_buf | cut_mask
            tm._terms["critic_cutoff"] = cut_mask

        terminated = tm._terminated_buf.clone()
        truncated = tm._truncated_buf.clone()
        dones = (terminated | truncated).long()
        reset_ids = dones.bool().nonzero(as_tuple=False).flatten()

        # Single merged _reset_idx: SGS reads termination_manager.get_term("success")[reset_ids].
        if reset_ids.numel() > 0:
            succ_f = tm.get_term("success")[reset_ids].float()
            self.sgs_monitor.success_update(self.reset_positioning.sampled_slots[reset_ids], succ_f)
            self.sgs_recorded.append((reset_ids.tolist(), succ_f.tolist()))
            self.episode_length_buf[reset_ids] = 0

        obs_out = torch.where(dones.bool()[:, None], self.post_reset_obs, self.pre_reset_obs)
        extras = {"time_outs": truncated & ~terminated}
        return TensorDict({"proprio": obs_out}, batch_size=[self.num_envs]), self.next_raw_reward.clone(), dones, extras


class _FakeStorage:
    def __init__(self, steps: int, num_envs: int, obs_dim: int = 4):
        self.num_transitions_per_env = steps
        self.num_envs = num_envs
        self.observations = TensorDict(
            {"proprio": torch.zeros(steps, num_envs, obs_dim)},
            batch_size=[steps, num_envs],
        )
        self.rewards = torch.zeros(steps, num_envs, 1)
        self.dones = torch.zeros(steps, num_envs, 1, dtype=torch.uint8)
        self.values = torch.zeros(steps, num_envs, 1)
        self.returns = torch.zeros(steps, num_envs, 1)
        self.advantages = torch.zeros(steps, num_envs, 1)
        self.step = 0

    def clear(self) -> None:
        self.step = 0


class _FakePPO:
    """Matches RSL-RL 6.1.0 PPO.act / process_env_step / compute_returns / update semantics."""

    def __init__(self, critic: nn.Module, steps: int, num_envs: int, gamma: float = 0.99, lam: float = 0.95):
        self.critic = critic
        self._raw_critic = critic
        self.gamma = gamma
        self.lam = lam
        self.storage = _FakeStorage(steps, num_envs)
        self._last_values = torch.zeros(num_envs, 1)

    def act(self, obs: TensorDict) -> torch.Tensor:
        self.storage.observations[self.storage.step].copy_(obs)
        self._last_values = self.critic(obs).detach()
        return torch.zeros(self.storage.num_envs, 1)

    def process_env_step(self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict):
        step_dict = {"Training/mean_reward": rewards}
        rew = rewards.clone()
        # Exact RSL-RL 6.1.0 timeout bootstrap from previous-state self._last_values:
        if "time_outs" in extras:
            rew = rew + self.gamma * torch.squeeze(self._last_values * extras["time_outs"].unsqueeze(1).float(), 1)
        s = self.storage.step
        self.storage.rewards[s].copy_(rew.view(-1, 1))
        self.storage.dones[s].copy_(dones.view(-1, 1).byte())
        self.storage.values[s].copy_(self._last_values)
        self.storage.step += 1
        return step_dict

    def compute_returns(self, last_obs: TensorDict) -> None:
        st = self.storage
        last_values = self.critic(last_obs).detach()
        advantage = torch.zeros_like(last_values)
        for step in reversed(range(st.num_transitions_per_env)):
            next_values = last_values if step == st.num_transitions_per_env - 1 else st.values[step + 1]
            not_term = 1.0 - st.dones[step].float()
            delta = st.rewards[step] + not_term * self.gamma * next_values - st.values[step]
            advantage = delta + not_term * self.gamma * self.lam * advantage
            st.returns[step] = advantage + st.values[step]
        st.advantages.copy_(st.returns - st.values)

    def update(self):
        self.storage.clear()
        return {"value": 0.1, "surrogate": 0.01}, {"Optimizer/learning_rate": 1e-4, "Model/mean_policy_std": 0.5}


class _FakeLogger:
    def __init__(self, log_dir: str | None):
        self.log_dir = log_dir
        self.logged: list[dict] = []

    def log(self, it, start_it, total_it, collect_time, learn_time, loss_dict, stats_dict):
        self.logged.append({"it": it, "stats": dict(stats_dict)})


def _make_runner(env: _FakeEnv, critic: nn.Module, steps: int = 4, log_dir: str | None = None):
    alg = _FakePPO(critic, steps=steps, num_envs=env.num_envs)
    return SimpleNamespace(
        env=env,
        alg=alg,
        logger=_FakeLogger(log_dir),
        device="cpu",
        is_distributed=False,
        gpu_global_rank=0,
        gpu_world_size=1,
        cfg={"num_steps_per_env": steps, "obs_groups": {"actor": ["proprio"], "critic": ["proprio"]}, "seed": 7},
    )


def test_auto_threshold_and_cadence_for_nist():
    env = _FakeEnv(num_envs=8, max_len=160, step_dt=0.1, success_weight=100.0, enable_cutoff_term=True)
    critic = _LinearCritic()
    runner = _make_runner(env, critic)
    ctrl = attach_cutoff(runner, CutoffConfig(mode="critic", check_seconds=1.6, reserve_frac=0.15))
    assert ctrl.every == 16
    assert ctrl.effective_success_reward == pytest.approx(10.0)
    assert ctrl.threshold == pytest.approx(0.1)

    runner_sh = _make_runner(_FakeEnv(num_envs=8, enable_cutoff_term=True), _LinearCritic())
    ctrl_sh = attach_cutoff(runner_sh, CutoffConfig(mode="success_head", check_seconds=1.6))
    assert ctrl_sh.threshold == pytest.approx(0.005)


def test_cutoff_off_is_bit_for_bit_identical(tmp_path):
    def run_once(attach: bool):
        torch.manual_seed(123)
        env = _FakeEnv(num_envs=4, max_len=160, enable_cutoff_term=False)
        critic = _LinearCritic()
        runner = _make_runner(env, critic, steps=3, log_dir=str(tmp_path) if attach else None)
        if attach:
            attach_cutoff(runner, CutoffConfig(mode="off"))
        obs = TensorDict({"proprio": torch.randn(4, 4)}, batch_size=[4])
        with torch.inference_mode():
            for t in range(3):
                env.pre_reset_obs = torch.randn(4, 4)
                env.next_raw_reward = torch.tensor([0.0, 10.0 if t == 1 else 0.0, -0.1 if t == 2 else 0.0, 0.0])
                env.next_success = torch.tensor([False, t == 1, False, False])
                env.next_abnormal = torch.tensor([False, False, t == 2, False])
                env.next_timeout = torch.tensor([False, False, False, t == 2])
                act = runner.alg.act(obs)
                obs, rew, dones, extras = runner.env.step(act)
                runner.alg.process_env_step(obs, rew, dones, extras)
            runner.alg.compute_returns(obs)
        returns = runner.alg.storage.returns.clone()
        losses, stats = runner.alg.update()
        runner.logger.log(0, 0, 1, 0.4, 0.1, losses, stats)
        return returns, torch.rand(5), runner.logger.logged[-1]["stats"]

    ret_stock, rng_stock, _ = run_once(attach=False)
    ret_off, rng_off, stats_off = run_once(attach=True)
    torch.testing.assert_close(ret_stock, ret_off)
    torch.testing.assert_close(rng_stock, rng_off)
    assert stats_off["train/episodes"] == pytest.approx(3.0)
    assert stats_off["train/successes_per_iter"] == pytest.approx(1.0)
    assert stats_off["train/safety_term_fraction"] == pytest.approx(1.0 / 3.0)
    assert stats_off["train/timeout_fraction"] == pytest.approx(1.0 / 3.0)
    assert stats_off["cutoff/cut_fraction"] == pytest.approx(0.0)
    assert stats_off["performance/sec_per_iter"] == pytest.approx(0.5)
    lines = (tmp_path / "cutoff_metrics.jsonl").read_text().strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["train/safety_term_fraction"] == pytest.approx(1.0 / 3.0)


def test_pre_reset_bootstrap_gae_boundary_and_asymmetric_sgs():
    # Critic outputs obs['proprio'][:, 0] exactly.
    critic = _LinearCritic()
    with torch.no_grad():
        critic.net.weight.zero_()
        critic.net.weight[0, 0] = 1.0
        critic.net.bias.zero_()

    env = _FakeEnv(num_envs=4, max_len=160, enable_cutoff_term=True)
    runner = _make_runner(env, critic, steps=2)
    ctrl = attach_cutoff(runner, CutoffConfig(mode="critic", check_seconds=1.6, threshold=0.1, reserve_frac=0.0))
    # Force all envs non-protected for deterministic cut behavior.
    ctrl.protected[:] = False
    # Put all 4 envs at length 15 so next step hits length 16 (check step!).
    env.episode_length_buf[:] = 15

    # Env 0: active, V(s_0)=0.80, V(s_1^{pre-reset})=0.05 < 0.1 -> CUT (bootstrap 0.99*0.05, NOT 0.99*0.80, SGS=0)
    # Env 1: succeeds on step 16 even though V(s_1^{pre-reset})=0.02 < 0.1 -> TRUE TERMINAL wins (NO cut, NO bootstrap, SGS=1)
    # Env 2: abnormal safety fail on step 16 even though V=0.01 < 0.1 -> TRUE TERMINAL wins (NO cut, NO bootstrap, SGS=0)
    # Env 3: active, V(s_1^{pre-reset})=0.50 >= 0.1 -> continues normally
    obs0 = TensorDict({"proprio": torch.tensor([[0.80, 0, 0, 0], [0.80, 0, 0, 0], [0.80, 0, 0, 0], [0.80, 0, 0, 0]])}, batch_size=[4])
    with torch.inference_mode():
        # Step 0 (reaches length 16)
        env.pre_reset_obs = torch.tensor([[0.05, 0, 0, 0], [0.02, 0, 0, 0], [0.01, 0, 0, 0], [0.50, 0, 0, 0]])
        env.post_reset_obs = torch.full((4, 4), 9.0)  # Deliberately huge to catch any post-reset leak!
        env.next_raw_reward = torch.tensor([-0.01, 10.0, -0.1, -0.01])
        env.next_success = torch.tensor([False, True, False, False])
        env.next_abnormal = torch.tensor([False, False, True, False])
        act = runner.alg.act(obs0)
        obs1, rew, dones, extras = runner.env.step(act)
        step_dict = runner.alg.process_env_step(obs1, rew, dones, extras)

        # Raw reward in step_dict must NOT include bootstrap.
        assert step_dict["Training/mean_reward"][0].item() == pytest.approx(-0.01)
        # Stored reward for cut env 0 must be r_0 + gamma * V(s_1^{pre-reset}) = -0.01 + 0.99 * 0.05.
        assert runner.alg.storage.rewards[0, 0, 0].item() == pytest.approx(-0.01 + 0.99 * 0.05)
        # True terminals (env 1 success, env 2 abnormal) must NOT be bootstrapped.
        assert runner.alg.storage.rewards[0, 1, 0].item() == pytest.approx(10.0)
        assert runner.alg.storage.rewards[0, 2, 0].item() == pytest.approx(-0.1)
        # Cut env 0 has done=1 (GAE boundary!), env 3 continues (done=0).
        assert runner.alg.storage.dones[0, :, 0].tolist() == [1, 1, 1, 0]

        # Step 1 (new episode for envs 0,1,2 with huge reward +100 — must NOT bleed back into step 0!).
        env.pre_reset_obs = torch.tensor([[9.0, 0, 0, 0], [9.0, 0, 0, 0], [9.0, 0, 0, 0], [0.60, 0, 0, 0]])
        env.next_raw_reward = torch.tensor([100.0, 100.0, 100.0, 0.0])
        env.next_success = torch.zeros(4, dtype=torch.bool)
        env.next_abnormal = torch.zeros(4, dtype=torch.bool)
        act1 = runner.alg.act(obs1)
        obs2, rew1, dones1, extras1 = runner.env.step(act1)
        runner.alg.process_env_step(obs2, rew1, dones1, extras1)
        runner.alg.compute_returns(obs2)

    # Return at step 0 for env 0 equals exact pre-reset bootstrap return (zero bleed from step 1's +100!).
    assert runner.alg.storage.returns[0, 0, 0].item() == pytest.approx(-0.01 + 0.99 * 0.05)
    # Asymmetric SGS accounting: env 0 (cut) recorded 0.0, env 1 (success) recorded 1.0, env 2 (abnormal) recorded 0.0!
    assert env.sgs_recorded[0] == ([0, 1, 2], [0.0, 1.0, 0.0])
    assert env.sgs_rates[0].item() == pytest.approx(0.0)
    assert env.sgs_rates[1].item() == pytest.approx(1.0)
    assert env.sgs_rates[2].item() == pytest.approx(0.0)


def test_reserve_false_cut_and_missed_success_audits():
    critic = _LinearCritic()
    with torch.no_grad():
        critic.net.weight.zero_()
        critic.net.weight[0, 0] = 1.0
        critic.net.bias.zero_()

    env = _FakeEnv(num_envs=4, max_len=160, enable_cutoff_term=True)
    runner = _make_runner(env, critic, steps=2)
    ctrl = attach_cutoff(runner, CutoffConfig(mode="critic", check_seconds=1.6, threshold=0.1, reserve_frac=0.15))
    # Put all 4 envs in the uncut reserve!
    ctrl.protected[:] = True
    env.episode_length_buf[:] = 15

    obs = TensorDict({"proprio": torch.zeros(4, 4)}, batch_size=[4])
    with torch.inference_mode():
        # Step 0 (len=16): envs 0,1,2 have V < 0.1 -> flagged (NOT cut because protected!); env 3 has V=0.5 (not flagged).
        env.pre_reset_obs = torch.tensor([[0.01, 0, 0, 0], [0.02, 0, 0, 0], [0.03, 0, 0, 0], [0.50, 0, 0, 0]])
        act = runner.alg.act(obs)
        obs, rew, dones, extras = runner.env.step(act)
        assert dones.sum().item() == 0  # Reserve episodes are NEVER cut!
        runner.alg.process_env_step(obs, rew, dones, extras)

        # Step 1 (len=17): env 0 (flagged) succeeds, env 1 (flagged) times out, env 2 (flagged) times out, env 3 (unflagged) succeeds.
        env.next_success = torch.tensor([True, False, False, True])
        env.next_timeout = torch.tensor([False, True, True, False])
        act = runner.alg.act(obs)
        obs, rew, dones, extras = runner.env.step(act)
        runner.alg.process_env_step(obs, rew, dones, extras)

    losses, stats = runner.alg.update()
    runner.logger.log(0, 0, 1, 0.2, 0.1, losses, stats)
    logged = runner.logger.logged[-1]["stats"]
    # Flagged reserve episodes = 3 (envs 0, 1, 2); flagged reserve successes = 1 (env 0); all reserve successes = 2 (envs 0, 3).
    assert logged["cutoff/reserve_flagged"] == pytest.approx(3.0)
    assert logged["cutoff/reserve_flagged_successes"] == pytest.approx(1.0)
    assert logged["cutoff/reserve_successes"] == pytest.approx(2.0)
    assert logged["cutoff/false_cut_rate"] == pytest.approx(1.0 / 3.0)
    assert logged["cutoff/missed_success_rate"] == pytest.approx(1.0 / 2.0)
    assert logged["cutoff/reserve_success_rate"] == pytest.approx(2.0 / 4.0)


def test_undiscounted_td_lambda_targets_and_success_head_update():
    # T=3, N=3:
    # Env 0: t=0 cont, t=1 success (d=1, cut=0, y=1), t=2 cont -> p_last=0.2
    # Env 1: t=0 cont, t=1 cut (d=1, cut=1, p_boot=0.003), t=2 cont -> p_last=0.9
    # Env 2: t=0 cont, t=1 safety fail (d=1, cut=0, y=0), t=2 timeout (d=1, cut=0, y=0)
    p_values = torch.tensor([[0.4, 0.3, 0.5], [0.6, 0.2, 0.1], [0.8, 0.7, 0.9]])
    p_last = torch.tensor([0.2, 0.9, 0.5])
    dones = torch.tensor([[0, 0, 0], [1, 1, 1], [0, 0, 1]], dtype=torch.bool)
    cuts = torch.tensor([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=torch.bool)
    term_outcomes = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    cut_boot = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.003, 0.0], [0.0, 0.0, 0.0]])
    lam = 0.5
    targets = compute_undiscounted_td_lambda_targets(p_values, p_last, dones, cuts, term_outcomes, cut_boot, lam=lam)

    # Step 2: env 0 -> p_last=0.2; env 1 -> p_last=0.9; env 2 -> timeout 0.0
    assert targets[2].tolist() == pytest.approx([0.2, 0.9, 0.0])
    # Step 1: env 0 -> success 1.0 (no bleed from step 2!); env 1 -> cut bootstrap 0.003 (no bleed from 0.9!); env 2 -> fail 0.0
    assert targets[1].tolist() == pytest.approx([1.0, 0.003, 0.0])
    # Step 0: (1 - lam) * p_values[1] + lam * targets[1]
    expected_0 = [0.5 * 0.6 + 0.5 * 1.0, 0.5 * 0.2 + 0.5 * 0.003, 0.5 * 0.1 + 0.5 * 0.0]
    assert targets[0].tolist() == pytest.approx(expected_0)

    # End-to-end SuccessHead rollout under inference_mode + update + checkpoint round-trip.
    critic = _LinearCritic(use_norm=True)
    env = _FakeEnv(num_envs=4, max_len=160, enable_cutoff_term=True)
    runner = _make_runner(env, critic, steps=2)
    ctrl = attach_cutoff(runner, CutoffConfig(mode="success_head", check_seconds=1.6, threshold=0.005, reserve_frac=0.0))
    assert ctrl.success_head is not None
    before_weight = ctrl.success_head.model.net.weight.detach().clone()

    obs = TensorDict({"proprio": torch.randn(4, 4)}, batch_size=[4])
    with torch.inference_mode():
        for t in range(2):
            env.pre_reset_obs = torch.randn(4, 4)
            env.next_success = torch.tensor([t == 1, False, False, False])
            act = runner.alg.act(obs)
            obs, rew, dones, extras = runner.env.step(act)
            runner.alg.process_env_step(obs, rew, dones, extras)
        runner.alg.compute_returns(obs)
    losses, stats = runner.alg.update()
    runner.logger.log(0, 0, 1, 0.1, 0.1, losses, stats)
    assert not torch.equal(before_weight, ctrl.success_head.model.net.weight)
    assert "cutoff/success_head_loss" in runner.logger.logged[-1]["stats"]

    saved = ctrl.state_dict()
    ctrl.load_state_dict(saved)
    assert ctrl.state_dict()["cum_counts"] == saved["cum_counts"]


def test_real_rsl_rl_ppo_and_mlp_encoder_integration(tmp_path):
    rsl_rl_ppo = pytest.importorskip("rsl_rl.algorithms.ppo")
    rsl_rl_storage = pytest.importorskip("rsl_rl.storage")
    enc_mod = _load_module("encoder_model", "source/uwlab_rl/uwlab_rl/rsl_rl/encoder_model.py")

    num_envs, steps = 4, 4
    obs_groups = {"actor": ["proprio", "pointcloud"], "critic": ["proprio", "pointcloud"]}
    obs_template = TensorDict(
        {"proprio": torch.zeros(num_envs, 25), "pointcloud": torch.zeros(num_envs, 64)},
        batch_size=[num_envs],
    )
    enc_cfg = {"pointcloud": {"hidden_dims": [32], "output_dim": 8}}
    actor = enc_mod.MLPEncoderModel(
        obs_template,
        obs_groups,
        "actor",
        7,
        hidden_dims=[32],
        obs_normalization=True,
        distribution_cfg={"class_name": "HeteroscedasticGaussianDistribution", "init_std": 1.0, "std_type": "log"},
        encoder_cfg=enc_cfg,
    )
    critic = enc_mod.MLPEncoderModel(
        obs_template,
        obs_groups,
        "critic",
        1,
        hidden_dims=[32],
        obs_normalization=True,
        encoder_cfg=enc_cfg,
    )
    storage = rsl_rl_storage.RolloutStorage("rl", num_envs, steps, obs_template, [7], "cpu")
    ppo = rsl_rl_ppo.PPO(actor, critic, storage, num_learning_epochs=1, num_mini_batches=2, device="cpu")

    env = _FakeEnv(num_envs=num_envs, max_len=160, enable_cutoff_term=True)
    pc_pre = torch.randn(num_envs, 64)
    pc_post = torch.randn(num_envs, 64)
    env.pre_reset_obs = torch.randn(num_envs, 25)
    env.post_reset_obs = torch.randn(num_envs, 25)
    env.observation_manager = SimpleNamespace(
        compute_group=lambda g, update_history=False: env.pre_reset_obs.clone() if g == "proprio" else pc_pre.clone(),
        compute=lambda update_history=False: {"proprio": env.pre_reset_obs.clone(), "pointcloud": pc_pre.clone()},
    )
    orig_step = env.step

    def _step_with_pc(actions):
        obs_td, rew, dones, extras = orig_step(actions)
        obs_td["pointcloud"] = torch.where(dones.bool()[:, None], pc_post, pc_pre)
        return obs_td, rew, dones, extras

    env.step = _step_with_pc
    runner = SimpleNamespace(
        env=env,
        alg=ppo,
        logger=_FakeLogger(str(tmp_path)),
        device="cpu",
        is_distributed=False,
        gpu_global_rank=0,
        gpu_world_size=1,
        cfg={"num_steps_per_env": steps, "obs_groups": obs_groups, "seed": 11},
    )
    ctrl = attach_cutoff(runner, CutoffConfig(mode="success_head", check_seconds=1.6, threshold=0.99, reserve_frac=0.0))
    ctrl.protected[:] = False
    env.episode_length_buf[:] = 15

    obs = TensorDict({"proprio": torch.randn(num_envs, 25), "pointcloud": torch.randn(num_envs, 64)}, batch_size=[num_envs])
    with torch.inference_mode():
        for _ in range(steps):
            act = ppo.act(obs)
            obs, rew, dones, extras = runner.env.step(act)
            ppo.process_env_step(obs, rew, dones, extras)
        ppo.compute_returns(obs)
    losses, stats = ppo.update()
    runner.logger.log(0, 0, 1, 0.2, 0.1, losses, stats)
    logged = runner.logger.logged[-1]["stats"]
    assert logged["cutoff/cuts_per_iter"] >= 1.0
    assert logged["cutoff/success_head_loss"] > 0.0
    assert all(torch.isfinite(p).all() for p in ctrl.success_head.model.parameters())


def test_bandpass_upper_and_lower_cutoff_and_false_mastery(tmp_path):
    """Band-pass mode cuts p < low and p > high, leaves frontier untouched, and audits False-Mastery."""
    torch.manual_seed(0)
    num_envs = 6
    steps = 2
    critic = _LinearCritic(dim=4)
    with torch.no_grad():
        critic.net.weight.zero_()
        critic.net.weight[0, 0] = 1.0
        critic.net.bias.zero_()

    env = _FakeEnv(num_envs=num_envs, max_len=160, enable_cutoff_term=True)
    ppo = _FakePPO(critic=critic, steps=steps, num_envs=num_envs, gamma=0.99)
    runner = SimpleNamespace(
        env=env,
        alg=ppo,
        logger=_FakeLogger(str(tmp_path)),
        device="cpu",
        is_distributed=False,
        gpu_global_rank=0,
        gpu_world_size=1,
        cfg={"num_steps_per_env": steps, "obs_groups": {"critic": ["proprio"]}, "seed": 7},
    )
    ctrl = attach_cutoff(
        runner,
        CutoffConfig(mode="success_head", check_seconds=1.6, threshold=0.05, upper_threshold=0.90, reserve_frac=0.5),
    )
    # Force SuccessHead logits = obs[:, 0] directly so sigmoid(-6)=0.0025 (<0.05), sigmoid(0)=0.5 (frontier), sigmoid(6)=0.9975 (>0.90).
    with torch.no_grad():
        ctrl.success_head.model.net.weight.zero_()
        ctrl.success_head.model.net.weight[0, 0] = 1.0
        ctrl.success_head.model.net.bias.zero_()

    # Env layout:
    #   0: low (p=0.0025), non-reserve -> lower cut
    #   1: frontier (p=0.50), non-reserve -> NOT cut
    #   2: high (p=0.9975), non-reserve -> upper cut + bootstrap V=6.0
    #   3: low (p=0.0025), reserve -> NOT cut, flagged_low, succeeds next step (False-Cut)
    #   4: high (p=0.9975), reserve -> NOT cut, flagged_upper, fails next step (False-Mastery)
    #   5: high (p=0.9975), reserve -> NOT cut, flagged_upper, succeeds next step (True Mastery)
    ctrl.protected[:] = torch.tensor([False, False, False, True, True, True])
    env.episode_length_buf[:] = 15
    env.pre_reset_obs.zero_()
    env.pre_reset_obs[:, 0] = torch.tensor([-6.0, 0.0, 6.0, -6.0, 6.0, 6.0])
    env.next_raw_reward[:] = 0.0

    obs = TensorDict({"proprio": torch.zeros(num_envs, 4)}, batch_size=[num_envs])
    act = ppo.act(obs)
    obs, rew, dones, extras = runner.env.step(act)
    ppo.process_env_step(obs, rew, dones, extras)

    # Only envs 0 (lower) and 2 (upper) should be cut on step 0.
    assert dones.tolist() == [1, 0, 1, 0, 0, 0]
    # Exact pre-reset bootstrap gamma * V(s_{t+1}^{pre-reset}) applied to BOTH lower (-6) and upper (+6) cuts.
    assert torch.isclose(ppo.storage.rewards[0, 0, 0], torch.tensor(0.99 * -6.0), atol=1e-5)
    assert torch.isclose(ppo.storage.rewards[0, 2, 0], torch.tensor(0.99 * 6.0), atol=1e-5)
    assert torch.isclose(ppo.storage.rewards[0, 1, 0], torch.tensor(0.0), atol=1e-5)
    assert ctrl.flagged.tolist() == [False, False, False, True, False, False]
    assert ctrl.flagged_upper.tolist() == [False, False, False, False, True, True]

    # Step 1: resolve reserve episodes: env 3 succeeds (false cut), env 4 times out (false mastery), env 5 succeeds.
    env.next_success = torch.tensor([False, False, False, True, False, True])
    env.next_timeout = torch.tensor([False, False, False, False, True, False])
    act = ppo.act(obs)
    obs, rew, dones, extras = runner.env.step(act)
    ppo.process_env_step(obs, rew, dones, extras)

    runner.logger.log(0, 0, 1, 0.2, 0.1, {}, {})
    stats = runner.logger.logged[-1]["stats"]
    assert stats["cutoff/cuts_per_iter"] == 2.0
    assert stats["cutoff/lower_cuts_per_iter"] == 1.0
    assert stats["cutoff/upper_cuts_per_iter"] == 1.0
    assert stats["cutoff/false_cut_rate"] == pytest.approx(1.0)
    assert stats["cutoff/false_mastery_rate"] == pytest.approx(0.5)
    assert stats["cutoff/reserve_flagged_upper"] == 2.0
    assert stats["cutoff/reserve_flagged_upper_failures"] == 1.0
    assert "cutoff/reserve_mean_success_rate" in stats


