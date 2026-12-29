#!/usr/bin/env python3
"""Unit & integration tests for v2.4 downward radar, sling tension q_std, and altitude limit regimes."""
from __future__ import annotations

import math
import numpy as np
import zhushan_env as ze


def test_obs_shapes_and_unpack() -> None:
    # Reduced backend: 9 / 13 / 13 / 17
    for sig, rt, exp_dim in [
        (False, False, 9),
        (True, False, 13),
        (False, True, 13),
        (True, True, 17),
    ]:
        env = ze.ZhushanSlingEnv(
            backend="reduced",
            airframe="T100S",
            scene_id="A0009_S0026",
            include_signal_obs=sig,
            include_radar_tension_obs=rt,
            alt_limit_regime="t100s_120m_soft60" if rt else "none",
            seed=42,
        )
        obs, info = env.reset(seed=42)
        assert obs.shape == (exp_dim,), f"reduced expected ({exp_dim},), got {obs.shape}"
        assert env.observation_space.contains(obs)
        obs2, _, _, _, info2 = env.step(np.array([0.8, 0.85, 0.6], dtype=np.float32))
        assert obs2.shape == (exp_dim,)
        assert env.observation_space.contains(obs2)
        dec = ze.unpack_reduced_obs(obs2, include_signal_obs=sig, include_radar_tension_obs=rt)
        if rt:
            assert dec["prev_lap_q_std_kg"] > 0.2
            assert abs(dec["radar_obs_m"] - info2["radar_obs_m"]) < 1e-4
        env.close()

    # MuJoCo backend: 22..36D combinations
    for sig, att, rt, exp_dim in [
        (False, False, False, 22),
        (False, False, True, 26),
        (True, False, True, 30),
        (False, True, True, 32),
        (True, True, True, 36),
    ]:
        env = ze.ZhushanSlingEnv(
            backend="mujoco",
            airframe="T100S",
            scene_id="A0009_S0026",
            max_laps=1,
            wind_ms=4.0,
            canopy_aware_clearance=True,
            include_signal_obs=sig,
            include_attitude_obs=att,
            include_radar_tension_obs=rt,
            seed=42,
        )
        obs, info = env.reset(seed=42)
        assert obs.shape == (exp_dim,), f"mujoco expected ({exp_dim},), got {obs.shape}"
        assert env.observation_space.contains(obs)
        for _ in range(25):
            obs, _, term, trunc, info = env.step(np.zeros(4, dtype=np.float32))
            if term or trunc:
                break
        assert obs.shape == (exp_dim,)
        assert env.observation_space.contains(obs)
        dec = ze.unpack_mujoco_obs(obs, include_signal_obs=sig, include_attitude_obs=att, include_radar_tension_obs=rt)
        if rt:
            assert abs(dec["radar_obs_m"] - info["radar_obs_m"]) < 1e-4
            assert dec["radar_locked"] == info["radar_locked"]
        env.close()
    print("[PASS] test_obs_shapes_and_unpack (reduced 9..17D, mujoco 22..36D)")


def test_zero_physics_drift_when_opt_in() -> None:
    env_off = ze.ZhushanSlingEnv(
        backend="mujoco", airframe="T100S", scene_id="A0009_S0026",
        max_laps=1, wind_ms=4.0, canopy_aware_clearance=True,
        include_radar_tension_obs=False, alt_limit_regime="none", seed=42,
    )
    env_on = ze.ZhushanSlingEnv(
        backend="mujoco", airframe="T100S", scene_id="A0009_S0026",
        max_laps=1, wind_ms=4.0, canopy_aware_clearance=True,
        include_radar_tension_obs=True, alt_limit_regime="none", seed=42,
    )
    o0, _ = env_off.reset(seed=42)
    o1, _ = env_on.reset(seed=42)
    assert o0.shape == (22,) and o1.shape == (26,)
    max_diff = 0.0
    for _ in range(200):
        z = np.zeros(4, dtype=np.float32)
        o0, r0, t0, tr0, _ = env_off.step(z)
        o1, r1, t1, tr1, _ = env_on.step(z)
        max_diff = max(max_diff, float(np.max(np.abs(o0 - o1[:22]))), abs(r0 - r1))
        if t0 or tr0 or t1 or tr1:
            break
    env_off.close()
    env_on.close()
    assert max_diff == 0.0, f"expected zero physics/reward drift, got {max_diff}"
    print("[PASS] test_zero_physics_drift_when_opt_in (diff=0.0)")


def test_radar_handoff_and_altitude_regimes() -> None:
    # 1) Test radar lock -> 30m DEM handoff directly at 30m vs 75m AGL
    env = ze.ZhushanSlingEnv(
        backend="mujoco", airframe="T100S", scene_id="A0009_S0026",
        max_laps=1, wind_ms=3.0, canopy_aware_clearance=True,
        include_radar_tension_obs=True, alt_limit_regime="t100s_120m_soft60", seed=42,
    )
    env.reset(seed=42)
    gnd = env._ground_z(50.0, 0.0)
    env._update_radar_tension_sensors(np.array([50.0, 0.0, gnd + 30.0]), 30.0, 8.0, is_init=False)
    assert env._last_radar_locked is True and env._last_radar_source_mode == "mmwave_f14_6"
    assert 18.0 <= env._last_radar_obs_m <= 26.0
    env._update_radar_tension_sensors(np.array([50.0, 0.0, gnd + 85.0]), 85.0, 8.0, is_init=False)
    assert env._last_radar_locked is False and env._last_radar_source_mode == "dem30m_f14_8"
    assert env._last_radar_obs_m > 58.0
    env.close()

    # 2) Test full 1-lap rollout produces positive loaded q_std and clean 120m compliance
    env2 = ze.ZhushanSlingEnv(
        backend="mujoco", airframe="T100S", scene_id="A0009_S0026",
        max_laps=1, wind_ms=4.0, canopy_aware_clearance=True,
        include_radar_tension_obs=True, alt_limit_regime="t100s_120m_soft60", seed=42,
    )
    summ = env2.run_episode(ze.V5BaselinePolicy(), seed=42, telemetry_hz=2.0)
    assert summ["safety_passed"] is True, f"violations={summ['safety_violations']}"
    assert len(summ["laps"]) == 1
    assert summ["laps"][0]["loaded_q_std_kg"] > 0.05, f"expected >0 q_std, got {summ['laps'][0]}"
    assert summ["prev_lap_q_std_kg"] == summ["laps"][0]["loaded_q_std_kg"]
    assert summ["alt_limit_regime"] == "t100s_120m_soft60"
    assert summ["max_uav_agl_m"] > 10.0 and summ["max_uav_agl_m"] <= 120.0
    env2.close()

    # 3) Test asymmetric 60m climb cap regime runs cleanly
    env3 = ze.ZhushanSlingEnv(
        backend="mujoco", airframe="T100", scene_id="A0009_S0026",
        max_laps=1, wind_ms=4.0, canopy_aware_clearance=True,
        include_radar_tension_obs=True, alt_limit_regime="t100_asym60_cap120", seed=42,
    )
    summ3 = env3.run_episode(ze.V5BaselinePolicy(), seed=42, telemetry_hz=1.0)
    assert summ3["safety_passed"] is True
    assert summ3["alt_limit_regime"] == "t100_asym60_cap120"
    env3.close()
    print(f"[PASS] test_radar_handoff_and_altitude_regimes (lap1_q_std={summ['laps'][0]['loaded_q_std_kg']:.2f}kg, max_agl={summ['max_uav_agl_m']:.1f}m, soft_pen={summ['alt_soft_penalty_cum_yuan']:.3f}RMB)")


if __name__ == "__main__":
    test_obs_shapes_and_unpack()
    test_zero_physics_drift_when_opt_in()
    test_radar_handoff_and_altitude_regimes()
    print("ALL_RADAR_TENSION_ALT_TESTS_PASSED")
