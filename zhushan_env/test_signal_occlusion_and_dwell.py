"""Verification test suite for zhushan_env v2.1:
  - Mountain GNSS/RTK sky-occlusion degradation (valley vs ridge)
  - SINGLE_POINT observation drift vs continuous 500 Hz MuJoCo physics
  - Gymnasium check_env compliance (9D/13D reduced & 22D/26D mujoco), strict bounds,
    info schema, and DomainRandomizationWrapper reproducibility/variation
  - Empirical f10.7 dwell calibration KS-distance reduction against real DJI lift cycles
    (all 20 sites on reduced backend + 5-site 500 Hz MuJoCo subset)

Both pytest-compatible (``test_*`` functions) and directly executable:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    PYTHONPATH=/data/bamboo_mujoco_sim \\
    /data/bamboo_mujoco_sim/.venv/bin/python \\
    /data/bamboo_mujoco_sim/zhushan_env/test_signal_occlusion_and_dwell.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from gymnasium.utils.env_checker import check_env
from scipy.stats import ks_2samp, mannwhitneyu

from src.terrain.elevation import TerrainQuery
from zhushan_env import (
    DomainRandomizationWrapper,
    MountainSignalModel,
    RTK_FIX,
    RTK_FLOAT,
    RTK_SINGLE,
    ZhushanSlingEnv,
    compute_sky_occlusion_frac,
    kg_to_payload_ratio,
    load_site_manifest,
    mult_to_speed_ratio,
)

ZHUSHAN_ROOT = Path(__file__).resolve().parent
REAL_EMPIRICAL_JSON = (
    ZHUSHAN_ROOT / "experiments" / "v21_calibration_analysis" / "real_lift_empirical.json"
)
REAL_LIFT_PARQUET_SHARD0 = Path(
    "/data/zh_dji_pool/parquet_10hz/trajectories_lift/part_00000.parquet"
)

REQUIRED_SIGNAL_INFO_KEYS: Tuple[str, ...] = (
    "rtk_state",
    "sat_cnt",
    "sky_occlusion_frac",
    "pos_drift_m",
    "telemetry_holdout",
)


# ---------------------------------------------------------------------------
# Test 1: Valley vs Ridge Sky Occlusion & RTK Degradation
# ---------------------------------------------------------------------------
def test_valley_vs_ridge_rtk_degradation() -> Dict[str, float]:
    """Verify valley low-alt has much higher sky occlusion and non-FIX rate than ridge high-alt."""
    t0 = time.perf_counter()
    print("\n[Test 1] Valley vs Ridge sky occlusion & RTK degradation (scenes_20/A0009_S0026)...")

    meta_path = ZHUSHAN_ROOT / "scenes_20" / "A0009_S0026" / "scene_meta.json"
    assert meta_path.exists(), f"Missing scene_meta.json at {meta_path}"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    tq = TerrainQuery(meta_path)

    # Valley low-altitude point (vegetated valley floor, 3 m AGL) and canopy-sheltered pad_B (3 m AGL)
    vx, vy = 175.0, 150.0
    vz_ground = float(tq.get_elevation(vx, vy))
    occ_valley = float(compute_sky_occlusion_frac(tq, vx, vy, vz_ground + 3.0))

    pb_x, pb_y = float(meta["pad_B"][0]), float(meta["pad_B"][1])
    pb_z_ground = float(tq.get_elevation(pb_x, pb_y))
    occ_pad_b_low = float(compute_sky_occlusion_frac(tq, pb_x, pb_y, pb_z_ground + 3.0))

    # Open ridge high-altitude point (highest ridge in scene + canopy + 35 m clearance)
    rx, ry = 225.0, -225.0
    rz_ground = float(tq.get_elevation(rx, ry))
    r_chm = float(tq.get_canopy_height(rx, ry)) if getattr(tq, "has_canopy_height", False) else 0.0
    occ_ridge = float(compute_sky_occlusion_frac(tq, rx, ry, rz_ground + r_chm + 35.0))

    assert 0.0 <= occ_ridge <= 1.0 and 0.0 <= occ_valley <= 1.0
    assert occ_valley > 0.40, f"Expected high valley low-alt occlusion (>0.40), got {occ_valley:.4f}"
    assert occ_pad_b_low > 0.45, f"Expected high pad_B low-alt occlusion (>0.45), got {occ_pad_b_low:.4f}"
    assert occ_ridge < 0.05, f"Expected low open ridge high-alt occlusion (<0.05), got {occ_ridge:.4f}"
    assert occ_valley > occ_ridge + 0.35, (
        f"Expected valley occlusion >> ridge occlusion, got valley={occ_valley:.4f} vs ridge={occ_ridge:.4f}"
    )

    # Monte Carlo episodes with MountainSignalModel
    n_episodes = 60
    n_steps = 600  # 300 s per episode at dt = 0.5 s
    dt = 0.5

    def _run_mc(sky_occ: float, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        model = MountainSignalModel()
        ep_non_fix_fracs = np.zeros(n_episodes, dtype=np.float64)
        for ep in range(n_episodes):
            model.reset(rng=rng, occlusion_scale=1.0, initial_sky_occlusion=sky_occ)
            non_fix = 0
            for _ in range(n_steps):
                out = model.step(dt=dt, sky_occlusion_frac=sky_occ, rng=rng)
                if int(out["rtk_state"]) < RTK_FIX:
                    non_fix += 1
            ep_non_fix_fracs[ep] = non_fix / float(n_steps)
        return ep_non_fix_fracs

    valley_non_fix = _run_mc(occ_valley, seed=101)
    ridge_non_fix = _run_mc(occ_ridge, seed=202)

    valley_mean = float(np.mean(valley_non_fix))
    ridge_mean = float(np.mean(ridge_non_fix))
    ratio = valley_mean / max(ridge_mean, 1e-6)
    _u_stat, p_val = mannwhitneyu(valley_non_fix, ridge_non_fix, alternative="greater")

    assert valley_mean > 0.10, f"Valley non-FIX rate unexpectedly low: {valley_mean:.4f}"
    assert ratio > 5.0, f"Expected valley/ridge non-FIX ratio > 5x, got {ratio:.2f}x"
    assert p_val < 1e-3, f"Expected Mann-Whitney U p < 0.001, got p={p_val:.3e}"

    elapsed = time.perf_counter() - t0
    print(
        f"  PASS ({elapsed:.2f}s): occ_valley={occ_valley:.4f} (pad_B_low={occ_pad_b_low:.4f}) "
        f"vs occ_ridge={occ_ridge:.4f} | non-FIX rate valley={valley_mean:.4f} vs "
        f"ridge={ridge_mean:.4f} ({ratio:.1f}x, Mann-Whitney p={p_val:.2e})"
    )
    return {
        "occ_valley": occ_valley,
        "occ_pad_b_low": occ_pad_b_low,
        "occ_ridge": occ_ridge,
        "valley_non_fix_rate": valley_mean,
        "ridge_non_fix_rate": ridge_mean,
        "ratio": ratio,
        "p_value": float(p_val),
    }


# ---------------------------------------------------------------------------
# Test 2: SINGLE_POINT Observation Drift vs Continuous 500 Hz MuJoCo Physics
# ---------------------------------------------------------------------------
def test_single_point_obs_drift_vs_continuous_physics() -> Dict[str, float]:
    """Verify SINGLE_POINT injects realistic obs drift while 500 Hz physics stays continuous."""
    t0 = time.perf_counter()
    print("\n[Test 2] SINGLE_POINT obs drift vs continuous 500 Hz MuJoCo physics...")

    env = ZhushanSlingEnv(
        backend="mujoco",
        scene_id="A0009_S0026",
        enable_signal_occlusion=True,
        include_signal_obs=True,
        canopy_aware_clearance=True,
    )
    try:
        zero_act = np.zeros(4, dtype=np.float32)

        # Part A: Controlled FIX (steps 0..49) -> SINGLE_POINT (steps 50..129) in one 130-step episode
        obs, info = env.reset(seed=77, options={"signal_occlusion_scale": 0.0})
        prev_true_pos = env._get_uav_state()[0].copy()

        fix_pos_drifts: List[float] = []
        fix_obs_errs: List[float] = []
        single_pos_drifts: List[float] = []
        single_obs_errs: List[float] = []
        max_physics_jump_m = 0.0
        n_steps = 130

        for step_idx in range(n_steps):
            if step_idx == 50:
                # Transition signal model into sustained SINGLE_POINT degradation
                env._active_signal_occlusion_scale = 12.0
                env._signal_model.occlusion_scale = 12.0
                env._signal_model.rtk_state = RTK_SINGLE

            obs, _rew, term, trunc, info = env.step(zero_act)
            true_pos = env._get_uav_state()[0].copy()
            step_jump = float(np.linalg.norm(true_pos - prev_true_pos))
            if step_jump > max_physics_jump_m:
                max_physics_jump_m = step_jump
            prev_true_pos = true_pos

            # Check strict continuity on every 20 Hz step (dt = 0.05 s)
            assert step_jump < 1.2, (
                f"Ground-truth physics teleportation at step {step_idx}: jump={step_jump:.4f} m >= 1.2 m"
            )

            obs_err = float(np.linalg.norm(obs[:3] - true_pos))
            if not bool(info.get("telemetry_holdout", False)):
                st = int(info["rtk_state"])
                if st == RTK_FIX and step_idx < 50:
                    fix_pos_drifts.append(float(info["pos_drift_m"]))
                    fix_obs_errs.append(obs_err)
                elif st == RTK_SINGLE:
                    single_pos_drifts.append(float(info["pos_drift_m"]))
                    single_obs_errs.append(obs_err)

            if term or trunc:
                break

        # Part B: Verify organic Markov degradation inside live MuJoCo env under high occlusion_scale
        obs_org, info_org = env.reset(seed=99, options={"signal_occlusion_scale": 120.0})
        prev_org_pos = env._get_uav_state()[0].copy()
        organic_non_fix_steps = 0
        for _ in range(120):
            obs_org, _r, term_o, trunc_o, info_org = env.step(zero_act)
            cur_org_pos = env._get_uav_state()[0].copy()
            org_jump = float(np.linalg.norm(cur_org_pos - prev_org_pos))
            max_physics_jump_m = max(max_physics_jump_m, org_jump)
            prev_org_pos = cur_org_pos
            if int(info_org["rtk_state"]) < RTK_FIX:
                organic_non_fix_steps += 1
            if term_o or trunc_o:
                break
    finally:
        env.close()

    assert len(fix_pos_drifts) >= 30, f"Too few FIX samples: {len(fix_pos_drifts)}"
    assert len(single_pos_drifts) >= 25, f"Too few SINGLE_POINT samples: {len(single_pos_drifts)}"
    assert organic_non_fix_steps >= 1, "Expected organic non-FIX transition at high occlusion_scale"

    fix_drift_mean = float(np.mean(fix_pos_drifts))
    fix_err_mean = float(np.mean(fix_obs_errs))
    single_drift_mean = float(np.mean(single_pos_drifts))
    single_err_mean = float(np.mean(single_obs_errs))

    assert fix_drift_mean < 0.10, f"Expected FIX mean pos_drift < 0.10 m, got {fix_drift_mean:.4f} m"
    assert fix_err_mean < 0.10, f"Expected FIX mean ||obs[:3]-true|| < 0.10 m, got {fix_err_mean:.4f} m"
    assert single_drift_mean > 0.35, (
        f"Expected SINGLE_POINT mean pos_drift > 0.35 m, got {single_drift_mean:.4f} m"
    )
    assert single_err_mean > 0.35, (
        f"Expected SINGLE_POINT mean ||obs[:3]-true|| > 0.35 m, got {single_err_mean:.4f} m"
    )
    assert single_err_mean > 5.0 * fix_err_mean, (
        f"Expected SINGLE_POINT obs error >> FIX obs error: {single_err_mean:.4f} vs {fix_err_mean:.4f}"
    )
    assert max_physics_jump_m < 1.2, f"Max true physics jump {max_physics_jump_m:.4f} m >= 1.2 m"

    elapsed = time.perf_counter() - t0
    print(
        f"  PASS ({elapsed:.2f}s): FIX mean drift={fix_drift_mean:.4f}m (obs_err={fix_err_mean:.4f}m, n={len(fix_pos_drifts)}) | "
        f"SINGLE_POINT mean drift={single_drift_mean:.4f}m (obs_err={single_err_mean:.4f}m, n={len(single_pos_drifts)}) | "
        f"max 20Hz true physics jump={max_physics_jump_m:.4f}m (<1.2m) | organic non-FIX steps={organic_non_fix_steps}"
    )
    return {
        "fix_drift_mean_m": fix_drift_mean,
        "fix_obs_err_mean_m": fix_err_mean,
        "single_drift_mean_m": single_drift_mean,
        "single_obs_err_mean_m": single_err_mean,
        "max_physics_jump_m": max_physics_jump_m,
        "organic_non_fix_steps": float(organic_non_fix_steps),
    }


# ---------------------------------------------------------------------------
# Test 3: check_env (9D/13D & 22D/26D), Strict Bounds, Info Keys & DR Wrapper
# ---------------------------------------------------------------------------
def test_signal_obs_bounds_and_dr_wrapper() -> Dict[str, float]:
    """Validate Gymnasium check_env across 4 configs, strict bounds, info keys & DR wrapper."""
    t0 = time.perf_counter()
    print("\n[Test 3] Gymnasium check_env (9D/13D & 22D/26D), bounds, info schema & DR wrapper...")

    # 3.1 check_env on all 4 configurations
    configs = [
        (
            "reduced_9d",
            dict(
                backend="reduced",
                scene_id="A0009_S0026",
                enable_signal_occlusion=False,
                include_signal_obs=False,
                dwell_calibration="v5_default",
            ),
            (9,),
        ),
        (
            "reduced_13d",
            dict(
                backend="reduced",
                scene_id="A0009_S0026",
                enable_signal_occlusion=True,
                include_signal_obs=True,
                dwell_calibration="empirical_f10_7",
            ),
            (13,),
        ),
        (
            "mujoco_22d",
            dict(
                backend="mujoco",
                scene_id="A0009_S0026",
                enable_signal_occlusion=False,
                include_signal_obs=False,
                canopy_aware_clearance=False,
                dwell_calibration="v5_default",
            ),
            (22,),
        ),
        (
            "mujoco_26d",
            dict(
                backend="mujoco",
                scene_id="A0009_S0026",
                enable_signal_occlusion=True,
                include_signal_obs=True,
                canopy_aware_clearance=True,
                dwell_calibration="empirical_f10_7",
            ),
            (26,),
        ),
    ]

    for label, kwargs, expected_shape in configs:
        env = ZhushanSlingEnv(**kwargs)
        try:
            assert env.observation_space.shape == expected_shape, (
                f"{label}: expected shape {expected_shape}, got {env.observation_space.shape}"
            )
            check_env(env, skip_render_check=True)
        finally:
            env.close()

    # 3.2 Strict bounds, zero NaN/Inf, and required info keys during 13D & 26D rollouts
    def _verify_rollout(env: ZhushanSlingEnv, n_steps: int, action: np.ndarray, seed: int) -> None:
        obs, info = env.reset(seed=seed, options={"signal_occlusion_scale": 4.0})
        assert obs.shape == env.observation_space.shape
        assert np.all(np.isfinite(obs)), "Non-finite obs on reset"
        assert env.observation_space.contains(obs), "Reset obs outside observation_space"
        for key in REQUIRED_SIGNAL_INFO_KEYS:
            assert key in info, f"Missing info key '{key}' on reset"

        for step_idx in range(n_steps):
            obs, rew, term, trunc, info = env.step(action)
            assert obs.shape == env.observation_space.shape
            assert np.all(np.isfinite(obs)), f"Non-finite obs at step {step_idx}"
            assert np.isfinite(rew), f"Non-finite reward at step {step_idx}"
            assert env.observation_space.contains(obs), (
                f"Obs outside bounds at step {step_idx}: obs={obs}"
            )
            for key in REQUIRED_SIGNAL_INFO_KEYS:
                assert key in info, f"Missing info key '{key}' at step {step_idx}"
            if term or trunc:
                obs, info = env.reset(seed=seed + step_idx + 1, options={"signal_occlusion_scale": 4.0})
                assert env.observation_space.contains(obs)
                for key in REQUIRED_SIGNAL_INFO_KEYS:
                    assert key in info

    env_13d = ZhushanSlingEnv(
        backend="reduced",
        scene_id="A0009_S0026",
        enable_signal_occlusion=True,
        include_signal_obs=True,
        dwell_calibration="empirical_f10_7",
    )
    try:
        _verify_rollout(env_13d, n_steps=20, action=np.array([1.0, 0.7, 0.5], dtype=np.float32), seed=11)
    finally:
        env_13d.close()

    env_26d = ZhushanSlingEnv(
        backend="mujoco",
        scene_id="A0009_S0026",
        enable_signal_occlusion=True,
        include_signal_obs=True,
        canopy_aware_clearance=True,
        dwell_calibration="empirical_f10_7",
    )
    try:
        _verify_rollout(env_26d, n_steps=60, action=np.zeros(4, dtype=np.float32), seed=22)
    finally:
        env_26d.close()

    # 3.3 DomainRandomizationWrapper determinism & variation of signal_occlusion_scale and dwell timers
    def _make_dr_env() -> DomainRandomizationWrapper:
        base = ZhushanSlingEnv(
            backend="reduced",
            scene_id="A0009_S0026",
            enable_signal_occlusion=True,
            include_signal_obs=True,
            dwell_calibration="empirical_f10_7",
        )
        return DomainRandomizationWrapper(
            base,
            site_indices=[0, 1, 2, 3, 4],
            signal_occlusion_scale_range=(0.5, 2.0),
            dwell_randomize=True,
        )

    dr_a = _make_dr_env()
    dr_b = _make_dr_env()
    try:
        act = np.array([1.0, 0.75, 0.5], dtype=np.float32)
        obs_a, info_a = dr_a.reset(seed=2026)
        obs_b, info_b = dr_b.reset(seed=2026)
        assert np.array_equal(obs_a, obs_b), "DR reset obs not deterministic for identical seed"
        assert info_a["domain_rand"] == info_b["domain_rand"], "DR metadata mismatch on identical seed"
        assert np.isclose(
            dr_a.unwrapped._active_signal_occlusion_scale,
            dr_b.unwrapped._active_signal_occlusion_scale,
        ), "DR signal_occlusion_scale not deterministic"
        for k in ("hook_first_s", "hook_repeat_s", "release_s"):
            assert np.isclose(
                dr_a.unwrapped._ap_base[k], dr_b.unwrapped._ap_base[k]
            ), f"DR dwell timer {k} not deterministic"

        for _ in range(3):
            oa, ra, ta, tra, _ia = dr_a.step(act)
            ob, rb, tb, trb, _ib = dr_b.step(act)
            assert np.array_equal(oa, ob), "DR step obs diverged under identical seed"
            assert np.isclose(ra, rb), "DR step reward diverged under identical seed"
            assert ta == tb and tra == trb
            if ta or tra:
                break

        # Verify variation across 12 consecutive resets
        sig_scales: List[float] = []
        hook_firsts: List[float] = []
        releases: List[float] = []
        dr_a.reset(seed=3030)
        for _ in range(12):
            obs_i, _info_i = dr_a.reset()
            assert dr_a.observation_space.contains(obs_i)
            s_val = float(dr_a.unwrapped._active_signal_occlusion_scale)
            assert 0.5 <= s_val <= 2.0, f"signal_occlusion_scale {s_val} outside [0.5, 2.0]"
            sig_scales.append(s_val)
            hook_firsts.append(float(dr_a.unwrapped._ap_base["hook_first_s"]))
            releases.append(float(dr_a.unwrapped._ap_base["release_s"]))
    finally:
        dr_a.close()
        dr_b.close()

    sig_std = float(np.std(sig_scales))
    hook_std = float(np.std(hook_firsts))
    rel_std = float(np.std(releases))
    assert len(set(round(v, 6) for v in sig_scales)) >= 6 and sig_std > 0.10, (
        f"signal_occlusion_scale did not vary sufficiently across resets: {sig_scales}"
    )
    assert len(set(round(v, 6) for v in hook_firsts)) >= 6 and hook_std > 0.5, (
        f"hook_first_s dwell did not vary across resets: {hook_firsts}"
    )
    assert len(set(round(v, 6) for v in releases)) >= 6 and rel_std > 0.2, (
        f"release_s dwell did not vary across resets: {releases}"
    )

    elapsed = time.perf_counter() - t0
    print(
        f"  PASS ({elapsed:.2f}s): check_env passed for 9D/13D/22D/26D | "
        f"all rollout obs in-bounds & finite | DR deterministic + varied "
        f"(sig_scale std={sig_std:.3f}, hook_first std={hook_std:.2f}s, release std={rel_std:.2f}s)"
    )
    return {
        "dr_sig_scale_std": sig_std,
        "dr_hook_first_std_s": hook_std,
        "dr_release_std_s": rel_std,
    }


# ---------------------------------------------------------------------------
# Test 4: f10.7 Empirical Dwell Calibration KS-Distance Reduction
# ---------------------------------------------------------------------------
def _load_real_lift_cycles() -> Tuple[np.ndarray, str, Optional[np.ndarray]]:
    """Load real DJI lift single-lap cycle times from parquet shard 0 and/or empirical JSON."""
    json_cycles: Optional[np.ndarray] = None
    if REAL_EMPIRICAL_JSON.exists():
        emp = json.loads(REAL_EMPIRICAL_JSON.read_text(encoding="utf-8"))
        dist = emp.get("distributions", {}).get("lap_cycle_up2up")
        if dist is not None:
            # Piecewise-linear inverse-CDF reconstruction from 51,355-flight exact empirical quantiles
            qs = np.array([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95], dtype=np.float64)
            p05_est = max(35.0, float(dist["p10"]) - 0.5 * (float(dist["p25"]) - float(dist["p10"])))
            vs = np.array(
                [
                    p05_est,
                    float(dist["p10"]),
                    float(dist["p25"]),
                    float(dist["median"]),
                    float(dist["p75"]),
                    float(dist["p90"]),
                    float(dist["p95"]),
                ],
                dtype=np.float64,
            )
            grid = np.linspace(0.05, 0.95, 2000)
            json_cycles = np.interp(grid, qs, vs)

    if REAL_LIFT_PARQUET_SHARD0.exists():
        import pyarrow.parquet as pq

        tbl = pq.read_table(
            str(REAL_LIFT_PARQUET_SHARD0), columns=["rid", "t_s", "load_kg"]
        )
        rid = tbl["rid"].to_numpy(zero_copy_only=False)
        ts = tbl["t_s"].to_numpy()
        lkg = tbl["load_kg"].to_numpy()
        cycles: List[float] = []
        change = np.flatnonzero(rid[1:] != rid[:-1]) + 1
        starts = np.concatenate([[0], change])
        ends = np.concatenate([change, [len(rid)]])
        for s, e in zip(starts, ends):
            w = lkg[s:e]
            t = ts[s:e]
            loaded = np.isfinite(w) & (w >= 25.0)
            up = np.flatnonzero((~loaded[:-1]) & loaded[1:]) + 1
            if len(up) >= 2:
                up_t = [float(t[up[0]])]
                for idx in up[1:]:
                    if float(t[idx]) - up_t[-1] >= 25.0:
                        up_t.append(float(t[idx]))
                for a, b in zip(up_t[:-1], up_t[1:]):
                    dt = b - a
                    if 35.0 <= dt <= 240.0:
                        cycles.append(dt)
        if len(cycles) >= 100:
            return np.asarray(cycles, dtype=np.float64), "trajectories_lift/part_00000.parquet", json_cycles

    assert json_cycles is not None, (
        f"Neither {REAL_LIFT_PARQUET_SHARD0} nor {REAL_EMPIRICAL_JSON} available!"
    )
    return json_cycles, "real_lift_empirical.json (51,355-flight quantiles)", json_cycles


def test_f10_7_dwell_ks_distance_reduction() -> Dict[str, float]:
    """Verify empirical_f10_7 strictly reduces KS distance to real DJI lift cycle times."""
    t0 = time.perf_counter()
    print("\n[Test 4] Empirical f10.7 dwell calibration KS-distance reduction (20-site reduced + 5-site MuJoCo)...")

    real_cycles, real_src, json_cycles = _load_real_lift_cycles()
    manifest = load_site_manifest()
    assert len(manifest) == 20, f"Expected 20 sites in manifest, got {len(manifest)}"

    # 4.1 All 20 sites on reduced backend with realistic payload & wind sampling
    def _collect_reduced_cycles(dwell_mode: str, seed: int = 42, n_per_site: int = 15) -> np.ndarray:
        rng = np.random.default_rng(seed)
        cycles: List[float] = []
        for spec in manifest:
            env = ZhushanSlingEnv(
                backend="reduced",
                scene_id=spec["site_id"],
                airframe="T100",
                dwell_calibration=dwell_mode,
            )
            try:
                for _ in range(n_per_site):
                    wind = float(rng.uniform(0.5, 5.0))
                    payload_kg = float(np.clip(rng.normal(71.3, 12.0), 40.0, 95.0))
                    speed_mult = float(rng.uniform(0.85, 1.05))
                    env.reset(seed=int(rng.integers(0, 100000)), options={"wind_ms": wind})
                    act = np.array(
                        [
                            1.0,
                            kg_to_payload_ratio(payload_kg, env.cap_kg),
                            mult_to_speed_ratio(speed_mult),
                        ],
                        dtype=np.float32,
                    )
                    for _lap in range(2):
                        _o, _r, term, trunc, info = env.step(act)
                        ls = info.get("lap_stats")
                        if ls is not None:
                            cycles.append(float(ls["lap_time_s"]))
                        if term or trunc:
                            break
            finally:
                env.close()
        return np.asarray(cycles, dtype=np.float64)

    t_red = time.perf_counter()
    red_v5 = _collect_reduced_cycles("v5_default")
    red_emp = _collect_reduced_cycles("empirical_f10_7")
    red_elapsed = time.perf_counter() - t_red

    ks_red_v5 = float(ks_2samp(red_v5, real_cycles).statistic)
    ks_red_emp = float(ks_2samp(red_emp, real_cycles).statistic)

    assert ks_red_emp < ks_red_v5, (
        f"Reduced empirical_f10_7 KS ({ks_red_emp:.4f}) did not improve over v5_default ({ks_red_v5:.4f})"
    )

    ks_json_v5 = float(ks_2samp(red_v5, json_cycles).statistic) if json_cycles is not None else float("nan")
    ks_json_emp = float(ks_2samp(red_emp, json_cycles).statistic) if json_cycles is not None else float("nan")
    if json_cycles is not None:
        assert ks_json_emp < ks_json_v5, (
            f"Reduced empirical_f10_7 KS vs 51k-flight JSON ({ks_json_emp:.4f}) >= v5_default ({ks_json_v5:.4f})"
        )

    # 4.2 5-site 500 Hz MuJoCo single-lap cycle verification (downhill + uphill mix)
    mujoco_sites5 = [
        "A0048_S0036",  # d=116.5 m, dh=-50.5 m
        "A0034_S0115",  # d=154.2 m, dh=-53.2 m
        "A0058_S0167",  # d=163.5 m, dh=+97.8 m
        "A0058_S0141",  # d=173.3 m, dh=+57.7 m
        "A0058_S0019",  # d=175.6 m, dh=-60.8 m
    ]

    def _collect_mujoco_5sites(dwell_mode: str) -> np.ndarray:
        out_cycles: List[float] = []
        zero_act = np.zeros(4, dtype=np.float32)
        for sid in mujoco_sites5:
            env = ZhushanSlingEnv(
                backend="mujoco",
                scene_id=sid,
                airframe="T100",
                wind_ms=2.5,
                gust_amp_ms=0.5,
                max_laps=1,
                canopy_aware_clearance=True,
                dwell_calibration=dwell_mode,
            )
            try:
                env.reset(seed=7)
                lap_t: Optional[float] = None
                for _ in range(4500):
                    _o, _r, term, trunc, info = env.step(zero_act)
                    if info.get("lap_completed") and info.get("lap_stats") is not None:
                        lap_t = float(info["lap_stats"]["lap_time_s"])
                        break
                    if term or trunc:
                        break
                assert lap_t is not None, f"MuJoCo site {sid} ({dwell_mode}) did not complete lap 1"
                out_cycles.append(lap_t)
            finally:
                env.close()
        return np.asarray(out_cycles, dtype=np.float64)

    t_mj = time.perf_counter()
    mj_v5 = _collect_mujoco_5sites("v5_default")
    mj_emp = _collect_mujoco_5sites("empirical_f10_7")
    mj_elapsed = time.perf_counter() - t_mj

    ks_mj_v5 = float(ks_2samp(mj_v5, real_cycles).statistic)
    ks_mj_emp = float(ks_2samp(mj_emp, real_cycles).statistic)
    mj_deltas = mj_emp - mj_v5

    assert np.all(mj_deltas < -1.0), (
        f"Expected empirical_f10_7 to reduce MuJoCo lap cycle time on all 5 sites, deltas={mj_deltas}"
    )
    assert ks_mj_emp < ks_mj_v5, (
        f"MuJoCo 5-site empirical_f10_7 KS ({ks_mj_emp:.4f}) >= v5_default ({ks_mj_v5:.4f})"
    )

    elapsed = time.perf_counter() - t0
    print(
        f"  Real DJI reference ({real_src}, n={len(real_cycles)}): "
        f"median={np.median(real_cycles):.2f}s, mean={np.mean(real_cycles):.2f}s"
    )
    if json_cycles is not None:
        print(
            f"  Real 51,355-flight JSON reference (lap_cycle_up2up): "
            f"median={np.median(json_cycles):.2f}s | KS v5={ks_json_v5:.4f} -> emp={ks_json_emp:.4f}"
        )
    print(
        f"  [20-site reduced ({red_elapsed:.2f}s, n={len(red_v5)})] "
        f"v5_default median={np.median(red_v5):.2f}s (KS={ks_red_v5:.4f}) -> "
        f"empirical_f10_7 median={np.median(red_emp):.2f}s (KS={ks_red_emp:.4f}, delta={ks_red_emp - ks_red_v5:+.4f})"
    )
    print(
        f"  [5-site MuJoCo 500Hz ({mj_elapsed:.1f}s)] "
        f"v5_default median={np.median(mj_v5):.2f}s (cycles={[round(x, 2) for x in mj_v5]}, KS={ks_mj_v5:.4f}) -> "
        f"empirical_f10_7 median={np.median(mj_emp):.2f}s (cycles={[round(x, 2) for x in mj_emp]}, KS={ks_mj_emp:.4f}, delta={ks_mj_emp - ks_mj_v5:+.4f})"
    )
    print(f"  PASS ({elapsed:.2f}s): empirical_f10_7 strictly reduces KS distance on both reduced & MuJoCo!")

    return {
        "real_median_s": float(np.median(real_cycles)),
        "reduced_v5_median_s": float(np.median(red_v5)),
        "reduced_emp_median_s": float(np.median(red_emp)),
        "reduced_v5_ks": ks_red_v5,
        "reduced_emp_ks": ks_red_emp,
        "reduced_json_v5_ks": ks_json_v5,
        "reduced_json_emp_ks": ks_json_emp,
        "mujoco5_v5_median_s": float(np.median(mj_v5)),
        "mujoco5_emp_median_s": float(np.median(mj_emp)),
        "mujoco5_v5_ks": ks_mj_v5,
        "mujoco5_emp_ks": ks_mj_emp,
    }


def main() -> None:
    t_all = time.perf_counter()
    print("=" * 76)
    print("ZhushanSlingEnv v2.1 Signal Occlusion & Empirical Dwell Verification Suite")
    print("=" * 76)

    r1 = test_valley_vs_ridge_rtk_degradation()
    r2 = test_single_point_obs_drift_vs_continuous_physics()
    r3 = test_signal_obs_bounds_and_dr_wrapper()
    r4 = test_f10_7_dwell_ks_distance_reduction()

    total_s = time.perf_counter() - t_all
    print("=" * 76)
    print(f"ALL 4/4 v2.1 SIGNAL & DWELL TESTS PASSED in {total_s:.2f}s")
    print(
        f"  [T1] occ valley={r1['occ_valley']:.3f} vs ridge={r1['occ_ridge']:.3f} | "
        f"non-FIX ratio={r1['ratio']:.1f}x (p={r1['p_value']:.2e})"
    )
    print(
        f"  [T2] drift FIX={r2['fix_drift_mean_m']:.3f}m vs SINGLE={r2['single_drift_mean_m']:.3f}m | "
        f"max physics jump={r2['max_physics_jump_m']:.3f}m"
    )
    print(
        f"  [T3] check_env 9D/13D/22D/26D OK | DR sig_std={r3['dr_sig_scale_std']:.3f}, "
        f"hook_std={r3['dr_hook_first_std_s']:.2f}s"
    )
    print(
        f"  [T4] 20-site reduced KS: {r4['reduced_v5_ks']:.4f} -> {r4['reduced_emp_ks']:.4f} | "
        f"5-site MuJoCo KS: {r4['mujoco5_v5_ks']:.4f} -> {r4['mujoco5_emp_ks']:.4f}"
    )
    print("=" * 76)


if __name__ == "__main__":
    main()
