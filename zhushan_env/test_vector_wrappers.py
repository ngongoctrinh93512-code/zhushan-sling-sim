"""Verification and parallel throughput benchmark for ZhushanSlingEnv wrappers.

Run on gpu016-via115 or worker14-pub:
  /data/bamboo_mujoco_sim/.venv/bin/python /data/bamboo_mujoco_sim/zhushan_env/test_vector_wrappers.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

SIM_ROOT = Path("/data/bamboo_mujoco_sim")
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from zhushan_env.env_gym import ZhushanSlingEnv
from zhushan_env.site_library import load_site_manifest
from zhushan_env.wrappers import (
    DomainRandomizationWrapper,
    ObservationNormalizeWrapper,
    SafetyShapingWrapper,
    make_vec_env,
)


class _DummyTelemetryEnv(gym.Env):
    """Minimal synthetic env to unit-test SafetyShapingWrapper penalty terms deterministically."""

    def __init__(self) -> None:
        super().__init__()
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        self._step_idx = 0
        self._script: List[Dict[str, Any]] = []

    def configure_script(self, script: List[Dict[str, Any]]) -> None:
        self._script = list(script)

    def reset(self, *, seed: int | None = None, options: Dict[str, Any] | None = None):
        super().reset(seed=seed)
        self._step_idx = 0
        return np.zeros(4, dtype=np.float32), {"phase": "TAKEOFF_A"}

    def step(self, action: np.ndarray):
        item = self._script[min(self._step_idx, len(self._script) - 1)]
        self._step_idx += 1
        obs = np.zeros(4, dtype=np.float32)
        reward = float(item["reward"])
        info = {
            "swing_deg": float(item["swing_deg"]),
            "clearance_m": float(item["clearance_m"]),
            "phase": str(item.get("phase", "CLIMB_CRUISE_TO_A")),
        }
        return obs, reward, False, False, info


def test_domain_randomization_wrapper() -> Dict[str, Any]:
    """Verify reproducibility, diversity, bounds, train/val site split, and mujoco reset."""
    print("[1/5] Testing DomainRandomizationWrapper ...")

    # A. Fixed-seed exact reproducibility across 8 sequential resets
    def collect_sequence(seed: int, n_resets: int = 8) -> List[Tuple[Dict[str, Any], np.ndarray]]:
        env = DomainRandomizationWrapper(
            ZhushanSlingEnv(backend="reduced"),
            site_indices=None,
            start_soc_range=(75.0, 95.0),
            wind_ms_range=(0.5, 8.0),
            gust_amp_ms_range=(0.0, 3.0),
            airframes=("T100S", "T100", "Future120"),
        )
        seq = []
        try:
            obs, info = env.reset(seed=seed)
            seq.append((dict(info["domain_rand"]), obs.copy()))
            for _ in range(n_resets - 1):
                obs, info = env.reset()
                seq.append((dict(info["domain_rand"]), obs.copy()))
        finally:
            env.close()
        return seq

    seq_a = collect_sequence(seed=2026, n_resets=10)
    seq_b = collect_sequence(seed=2026, n_resets=10)
    seq_c = collect_sequence(seed=9999, n_resets=10)

    for i in range(10):
        dr_a, obs_a = seq_a[i]
        dr_b, obs_b = seq_b[i]
        assert dr_a == dr_b, f"Reproducibility mismatch at reset {i}: {dr_a} != {dr_b}"
        assert np.array_equal(obs_a, obs_b), f"Obs mismatch at reset {i}"
        assert 75.0 <= dr_a["start_soc_pct"] <= 95.0
        assert 0.5 <= dr_a["wind_ms"] <= 8.0
        assert 0.0 <= dr_a["gust_amp_ms"] <= 3.0
        assert dr_a["airframe"] in ("T100S", "T100", "Future120")

    # Diversity across different seeds and sequential resets
    sites_a = {dr["site_id"] for dr, _ in seq_a}
    airframes_a = {dr["airframe"] for dr, _ in seq_a}
    winds_a = [dr["wind_ms"] for dr, _ in seq_a]
    assert len(sites_a) >= 3, f"Expected diverse sites across 10 resets, got {sites_a}"
    assert len(airframes_a) >= 2, f"Expected diverse airframes across 10 resets, got {airframes_a}"
    assert np.std(winds_a) > 0.5, f"Expected diverse wind speeds, got {winds_a}"
    assert seq_a[0][0] != seq_c[0][0], "Different seeds produced identical first episode!"

    # B. Strict train / validation site isolation
    manifest = load_site_manifest()
    assert len(manifest) == 20, f"Expected 20 sites, got {len(manifest)}"
    train_indices = list(range(0, 16))
    val_indices = list(range(16, 20))
    train_allowed = {manifest[i]["site_id"] for i in train_indices}
    val_allowed = {manifest[i]["site_id"] for i in val_indices}
    assert train_allowed.isdisjoint(val_allowed)

    env_train = DomainRandomizationWrapper(ZhushanSlingEnv(backend="reduced"), site_indices=train_indices)
    env_val = DomainRandomizationWrapper(ZhushanSlingEnv(backend="reduced"), site_indices=val_indices)
    try:
        seen_train = set()
        seen_val = set()
        for k in range(30):
            _, info_t = env_train.reset(seed=100 if k == 0 else None)
            _, info_v = env_val.reset(seed=200 if k == 0 else None)
            st = info_t["domain_rand"]["site_id"]
            sv = info_v["domain_rand"]["site_id"]
            assert st in train_allowed, f"Train leaked site {st}"
            assert sv in val_allowed, f"Val leaked site {sv}"
            seen_train.add(st)
            seen_val.add(sv)
        assert seen_train.isdisjoint(seen_val)
        assert len(seen_val) >= 3, f"Expected val split coverage, got {seen_val}"
    finally:
        env_train.close()
        env_val.close()

    # C. MuJoCo backend DR reset smoke test (verifies model rebuild & wind randomization)
    env_mj = DomainRandomizationWrapper(
        ZhushanSlingEnv(backend="mujoco", max_laps=1),
        site_indices=[0, 1],
        airframes=("T100S", "T100"),
    )
    try:
        obs_m1, info_m1 = env_mj.reset(seed=77)
        assert obs_m1.shape == (22,) and np.all(np.isfinite(obs_m1))
        obs_m2, rew_m, _, _, _ = env_mj.step(np.zeros(4, dtype=np.float32))
        assert obs_m2.shape == (22,) and np.all(np.isfinite(obs_m2)) and np.isfinite(rew_m)
    finally:
        env_mj.close()

    print(
        f"  PASS: fixed-seed 10/10 exact match, {len(sites_a)} unique sites & "
        f"{len(airframes_a)} airframes in 10 resets, train/val 16/4 isolation verified, mujoco DR reset OK."
    )
    return {"passed": True, "unique_sites_10": len(sites_a), "unique_airframes_10": len(airframes_a)}


def test_observation_normalize_wrapper() -> Dict[str, Any]:
    """Verify Welford accuracy, clip [-10, 10], float32, no NaN, training toggle, save/load."""
    print("[2/5] Testing ObservationNormalizeWrapper ...")

    base_env = DomainRandomizationWrapper(ZhushanSlingEnv(backend="reduced"), site_indices=[0, 1, 2, 3])
    norm_env = ObservationNormalizeWrapper(base_env, training=True, clip_obs=10.0)

    raw_samples: List[np.ndarray] = []
    try:
        obs, _ = norm_env.reset(seed=123)
        assert obs.dtype == np.float32
        assert np.all(np.isfinite(obs))
        assert np.all(obs >= -10.0) and np.all(obs <= 10.0)

        # Collect 60 steps while checking exact Welford stats against numpy
        raw_env_copy = DomainRandomizationWrapper(ZhushanSlingEnv(backend="reduced"), site_indices=[0, 1, 2, 3])
        try:
            r0, _ = raw_env_copy.reset(seed=123)
            raw_samples.append(r0.astype(np.float64))
            act = np.array([1.0, 0.8, 0.5], dtype=np.float32)
            for _ in range(50):
                n_obs, _, term, trunc, _ = norm_env.step(act)
                r_obs, _, r_term, r_trunc, _ = raw_env_copy.step(act)
                raw_samples.append(r_obs.astype(np.float64))
                assert n_obs.dtype == np.float32
                assert np.all(np.isfinite(n_obs))
                assert np.all(n_obs >= -10.0) and np.all(n_obs <= 10.0)
                if term or trunc:
                    assert r_term or r_trunc
                    n_obs, _ = norm_env.reset()
                    r_obs, _ = raw_env_copy.reset()
                    raw_samples.append(r_obs.astype(np.float64))
        finally:
            raw_env_copy.close()

        arr = np.stack(raw_samples, axis=0)
        ref_mean = np.mean(arr, axis=0)
        ref_var = np.var(arr, axis=0)
        assert norm_env.count == len(raw_samples)
        assert np.allclose(norm_env.mean, ref_mean, atol=1e-6), "Welford mean drift"
        assert np.allclose(norm_env.var, ref_var, atol=1e-6), "Welford var drift"

        # Freeze training and verify stats do not change
        norm_env.set_training(False)
        frozen_count = norm_env.count
        frozen_mean = norm_env.mean.copy()
        frozen_var = norm_env.var.copy()

        # Test extreme outlier + NaN sanitization -> clipped within [-10, 10], no NaN
        extreme_obs = np.full(norm_env.observation_space.shape, 1e6, dtype=np.float32)
        extreme_obs[0] = np.nan
        extreme_out = norm_env.observation(extreme_obs)
        assert extreme_out.dtype == np.float32
        assert np.all(np.isfinite(extreme_out))
        assert np.all(extreme_out >= -10.0) and np.all(extreme_out <= 10.0)
        assert norm_env.count == frozen_count
        assert np.array_equal(norm_env.mean, frozen_mean)
        assert np.array_equal(norm_env.var, frozen_var)

        # Save stats to .npz and load into a fresh wrapper instance
        with tempfile.TemporaryDirectory() as tmpdir:
            stats_path = norm_env.save_stats(Path(tmpdir) / "obs_stats.npz")
            assert stats_path.exists()

            fresh_env = ObservationNormalizeWrapper(
                ZhushanSlingEnv(backend="reduced"),
                training=False,
                clip_obs=10.0,
            )
            try:
                fresh_env.load_stats(stats_path)
                assert fresh_env.count == frozen_count
                assert np.array_equal(fresh_env.mean, frozen_mean)
                assert np.array_equal(fresh_env.var, frozen_var)

                probe = raw_samples[-1].astype(np.float32)
                y1 = norm_env.observation(probe)
                y2 = fresh_env.observation(probe)
                assert np.array_equal(y1, y2), f"Loaded stats mismatch: {y1} vs {y2}"
            finally:
                fresh_env.close()
    finally:
        norm_env.close()

    print(
        f"  PASS: Welford exact vs numpy (n={len(raw_samples)}), [-10, 10] clip & NaN-free, "
        f"training=False freeze & .npz save/load bit-exact."
    )
    return {"passed": True, "samples": len(raw_samples)}


def test_safety_shaping_wrapper() -> Dict[str, Any]:
    """Verify raw_reward_yuan preservation, 3 shaping terms, and eval-mode disable."""
    print("[3/5] Testing SafetyShapingWrapper ...")

    # A. Deterministic synthetic test of all 3 penalty terms + eval disable
    dummy = _DummyTelemetryEnv()
    dummy.configure_script(
        [
            {"reward": 10.0, "swing_deg": 5.0, "clearance_m": 12.0, "phase": "CLIMB_CRUISE_TO_A"},
            {"reward": 10.0, "swing_deg": 30.0, "clearance_m": 12.0, "phase": "CLIMB_CRUISE_TO_A"},
            {"reward": 10.0, "swing_deg": 5.0, "clearance_m": 2.0, "phase": "CLIMB_CRUISE_TO_A"},
            {"reward": 10.0, "swing_deg": 5.0, "clearance_m": 12.0, "phase": "CLIMB_CRUISE_TO_A"},
        ]
    )
    shaped_env = SafetyShapingWrapper(
        dummy,
        enabled=True,
        swing_weight=0.01,
        swing_threshold_deg=20.0,
        clearance_weight=0.05,
        clearance_threshold_m=5.0,
        action_smooth_weight=0.5,
        max_step_penalty=10.0,
    )
    shaped_env.reset(seed=0)

    # Step 0: safe, first step -> zero penalty
    _, r0, _, _, i0 = shaped_env.step(np.zeros(4, dtype=np.float32))
    assert abs(i0["raw_reward_yuan"] - 10.0) < 1e-9
    assert abs(r0 - 10.0) < 1e-9 and abs(i0["shaping_penalty"]) < 1e-9

    # Step 1: swing=30 deg (>20 deg -> excess=10 -> pen=0.01*100=1.0), same action -> smooth=0
    _, r1, _, _, i1 = shaped_env.step(np.zeros(4, dtype=np.float32))
    assert abs(i1["raw_reward_yuan"] - 10.0) < 1e-9
    assert abs(i1["shaping_swing_penalty"] - 1.0) < 1e-6
    assert abs(r1 - 9.0) < 1e-6

    # Step 2: clearance=2 m (<5 m -> deficit=3 -> pen=0.05*9=0.45), same action -> smooth=0
    _, r2, _, _, i2 = shaped_env.step(np.zeros(4, dtype=np.float32))
    assert abs(i2["raw_reward_yuan"] - 10.0) < 1e-9
    assert abs(i2["shaping_clearance_penalty"] - 0.45) < 1e-6
    assert abs(r2 - 9.55) < 1e-6

    # Step 3: large action jump 0 -> 1 -> mean(delta^2)=1.0 -> pen=0.5
    _, r3, _, _, i3 = shaped_env.step(np.ones(4, dtype=np.float32))
    assert abs(i3["raw_reward_yuan"] - 10.0) < 1e-9
    assert abs(i3["shaping_action_smooth_penalty"] - 0.5) < 1e-6
    assert abs(r3 - 9.5) < 1e-6

    # Eval mode: disable shaping -> reward strictly equals raw_reward_yuan
    shaped_env.set_enabled(False)
    shaped_env.reset(seed=0)
    _, _, _, _, _ = shaped_env.step(np.zeros(4, dtype=np.float32))
    _, r_eval, _, _, i_eval = shaped_env.step(np.ones(4, dtype=np.float32))
    assert abs(i_eval["raw_reward_yuan"] - 10.0) < 1e-9
    assert abs(r_eval - 10.0) < 1e-9
    assert abs(i_eval["shaping_penalty"]) < 1e-9

    # B. Real ZhushanSlingEnv (reduced) integration check
    real_env = SafetyShapingWrapper(
        ZhushanSlingEnv(backend="reduced"),
        enabled=True,
        action_smooth_weight=0.1,
    )
    try:
        real_env.reset(seed=42)
        _, rw1, _, _, inf1 = real_env.step(np.array([1.0, 0.8, 0.5], dtype=np.float32))
        assert "raw_reward_yuan" in inf1 and abs(rw1 - inf1["raw_reward_yuan"]) < 1e-9
        _, rw2, _, _, inf2 = real_env.step(np.array([1.0, 0.1, 0.9], dtype=np.float32))
        assert inf2["shaping_action_smooth_penalty"] > 0.0
        assert abs(rw2 - (inf2["raw_reward_yuan"] - inf2["shaping_penalty"])) < 1e-9
    finally:
        real_env.close()

    print(
        "  PASS: raw_reward_yuan preserved, swing/clearance/action-smooth penalties exact, "
        "eval-mode disable strictly restores raw RMB reward."
    )
    return {"passed": True}


def benchmark_vec_reduced(num_envs: int = 4, n_vec_steps: int = 1000) -> Dict[str, Any]:
    """Benchmark AsyncVectorEnv throughput on reduced backend (steps/s & episodes/s)."""
    print(f"[4/5] Benchmarking make_vec_env(backend='reduced', num_envs={num_envs}, async_mode=True) ...")

    # Also quick smoke-check SyncVectorEnv parity
    sync_env = make_vec_env(
        backend="reduced",
        num_envs=2,
        site_indices=[0, 1],
        async_mode=False,
        domain_rand=True,
        safety_shaping=True,
        obs_normalize=True,
        seed=42,
    )
    try:
        s_obs, _ = sync_env.reset(seed=42)
        assert s_obs.shape == (2, 9) and np.all(np.isfinite(s_obs))
        s_act = np.tile(np.array([1.0, 0.8, 0.5], dtype=np.float32), (2, 1))
        s_obs, s_rew, _, _, s_info = sync_env.step(s_act)
        assert s_obs.shape == (2, 9) and np.all(np.isfinite(s_obs)) and np.all(np.isfinite(s_rew))
        assert "raw_reward_yuan" in s_info
    finally:
        sync_env.close()

    vec_env = make_vec_env(
        backend="reduced",
        num_envs=num_envs,
        site_indices=list(range(16)),
        async_mode=True,
        domain_rand=True,
        safety_shaping=True,
        obs_normalize=True,
        seed=42,
    )
    try:
        assert os.environ.get("OMP_NUM_THREADS") == "1"
        assert os.environ.get("OPENBLAS_NUM_THREADS") == "1"
        assert os.environ.get("MKL_NUM_THREADS") == "1"

        obs, info = vec_env.reset(seed=42)
        assert obs.shape == (num_envs, 9), f"Unexpected obs shape: {obs.shape}"
        assert np.all(np.isfinite(obs))

        rng = np.random.default_rng(1234)
        # Warmup 20 vector steps
        for _ in range(20):
            act = np.column_stack(
                [
                    np.full(num_envs, 0.8, dtype=np.float32),
                    rng.uniform(0.4, 1.0, size=num_envs).astype(np.float32),
                    rng.uniform(0.3, 0.7, size=num_envs).astype(np.float32),
                ]
            )
            vec_env.step(act)

        episodes_done = 0
        t0 = time.perf_counter()
        for _ in range(n_vec_steps):
            act = np.column_stack(
                [
                    np.full(num_envs, 0.8, dtype=np.float32),
                    rng.uniform(0.4, 1.0, size=num_envs).astype(np.float32),
                    rng.uniform(0.3, 0.7, size=num_envs).astype(np.float32),
                ]
            )
            obs, rew, term, trunc, info = vec_env.step(act)
            assert np.all(np.isfinite(obs))
            assert np.all(np.isfinite(rew))
            assert "raw_reward_yuan" in info
            episodes_done += int(np.sum(np.logical_or(term, trunc)))
        elapsed = time.perf_counter() - t0
    finally:
        vec_env.close()

    total_env_steps = num_envs * n_vec_steps
    steps_per_sec = total_env_steps / max(elapsed, 1e-9)
    episodes_per_sec = episodes_done / max(elapsed, 1e-9)

    print(
        f"  PASS: {n_vec_steps} vec steps ({total_env_steps} env steps, {episodes_done} episodes) "
        f"in {elapsed:.3f}s -> {steps_per_sec:,.1f} steps/s | {episodes_per_sec:,.1f} episodes/s"
    )
    return {
        "passed": True,
        "num_envs": num_envs,
        "vec_steps": n_vec_steps,
        "env_steps": total_env_steps,
        "episodes_done": episodes_done,
        "elapsed_s": elapsed,
        "steps_per_s": steps_per_sec,
        "episodes_per_s": episodes_per_sec,
    }


def benchmark_vec_mujoco(num_envs: int = 4, n_vec_steps: int = 200) -> Dict[str, Any]:
    """Benchmark AsyncVectorEnv real 3D MuJoCo parallel throughput and zero-crash stability."""
    print(
        f"[5/5] Benchmarking make_vec_env(backend='mujoco', num_envs={num_envs}, async_mode=True) "
        f"for {n_vec_steps} vector steps ({num_envs * n_vec_steps} MuJoCo env steps) ..."
    )

    t_init0 = time.perf_counter()
    vec_env = make_vec_env(
        backend="mujoco",
        num_envs=num_envs,
        site_indices=[0, 1, 2, 3],
        async_mode=True,
        domain_rand=True,
        safety_shaping=True,
        obs_normalize=False,
        seed=42,
        max_laps=2,
    )
    try:
        obs, info = vec_env.reset(seed=42)
        init_elapsed = time.perf_counter() - t_init0
        assert obs.shape == (num_envs, 22), f"Unexpected mujoco obs shape: {obs.shape}"
        assert np.all(np.isfinite(obs))

        rng = np.random.default_rng(2026)
        t0 = time.perf_counter()
        episodes_done = 0
        for step_idx in range(n_vec_steps):
            # Mild smooth residual actions in [-0.25, 0.25]^4
            act = rng.uniform(-0.25, 0.25, size=(num_envs, 4)).astype(np.float32)
            obs, rew, term, trunc, info = vec_env.step(act)
            assert obs.shape == (num_envs, 22), f"Shape drift at step {step_idx}"
            assert np.all(np.isfinite(obs)), f"Non-finite obs at step {step_idx}"
            assert np.all(np.isfinite(rew)), f"Non-finite reward at step {step_idx}"
            assert "raw_reward_yuan" in info, f"Missing raw_reward_yuan at step {step_idx}"
            episodes_done += int(np.sum(np.logical_or(term, trunc)))
        elapsed = time.perf_counter() - t0
    finally:
        vec_env.close()

    total_env_steps = num_envs * n_vec_steps
    steps_per_sec = total_env_steps / max(elapsed, 1e-9)
    vec_steps_per_sec = n_vec_steps / max(elapsed, 1e-9)
    sim_seconds_simulated = total_env_steps / 20.0  # 20 Hz control
    realtime_factor = sim_seconds_simulated / max(elapsed, 1e-9)

    print(
        f"  PASS: init+reset {init_elapsed:.2f}s | {n_vec_steps} vec steps "
        f"({total_env_steps} MuJoCo env steps = {total_env_steps * 25:,} physics substeps) "
        f"in {elapsed:.3f}s -> {steps_per_sec:,.1f} steps/s ({vec_steps_per_sec:,.1f} vec steps/s, "
        f"{realtime_factor:.2f}x real-time), zero crashes."
    )
    return {
        "passed": True,
        "num_envs": num_envs,
        "vec_steps": n_vec_steps,
        "env_steps": total_env_steps,
        "episodes_done": episodes_done,
        "init_s": init_elapsed,
        "elapsed_s": elapsed,
        "steps_per_s": steps_per_sec,
        "vec_steps_per_s": vec_steps_per_sec,
        "realtime_factor": realtime_factor,
    }


def main() -> None:
    print("=" * 72)
    print("ZhushanSlingEnv Parallel Vector Env & Wrapper Verification Suite")
    print("=" * 72)
    r1 = test_domain_randomization_wrapper()
    r2 = test_observation_normalize_wrapper()
    r3 = test_safety_shaping_wrapper()
    r4 = benchmark_vec_reduced(num_envs=4, n_vec_steps=1000)
    r5 = benchmark_vec_mujoco(num_envs=4, n_vec_steps=200)

    print("=" * 72)
    print("ALL 5/5 TESTS PASSED")
    print(
        f"  [reduced 4-async] {r4['steps_per_s']:,.1f} env steps/s | "
        f"{r4['episodes_per_s']:,.1f} episodes/s ({r4['env_steps']} steps in {r4['elapsed_s']:.3f}s)"
    )
    print(
        f"  [mujoco  4-async] {r5['steps_per_s']:,.1f} env steps/s | "
        f"{r5['vec_steps_per_s']:,.1f} vec steps/s | {r5['realtime_factor']:.2f}x real-time "
        f"({r5['env_steps']} steps in {r5['elapsed_s']:.3f}s)"
    )
    print("=" * 72)


if __name__ == "__main__":
    main()
