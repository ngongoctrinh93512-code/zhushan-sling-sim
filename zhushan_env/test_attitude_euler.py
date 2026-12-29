#!/usr/bin/env python3
"""Unit & integration tests for UAV attitude / intrinsic ZYX Euler angle interface."""
from __future__ import annotations

import math
import numpy as np

import zhushan_env as ze
from src.control.se3_controller import quat_wxyz_to_rotmat


def _rotmat_zyx(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return Rz @ Ry @ Rx


def test_euler_quat_roundtrip_and_gimbal_lock() -> None:
    rng = np.random.default_rng(20261223)
    max_err_r = 0.0
    max_err_e = 0.0
    for _ in range(50):
        r = float(rng.uniform(-math.pi + 0.05, math.pi - 0.05))
        p = float(rng.uniform(-0.48 * math.pi, 0.48 * math.pi))
        y = float(rng.uniform(-math.pi + 0.05, math.pi - 0.05))
        q = ze.euler_zyx_to_quat_wxyz(r, p, y)
        assert abs(float(np.linalg.norm(q)) - 1.0) < 1e-12
        R_q = quat_wxyz_to_rotmat(q)
        R_e = _rotmat_zyx(r, p, y)
        max_err_r = max(max_err_r, float(np.max(np.abs(R_q - R_e))))
        rec = ze.quat_wxyz_to_euler_zyx(q)
        max_err_e = max(max_err_e, float(np.max(np.abs(rec - np.array([r, p, y])))))
    assert max_err_r < 1e-12, f"rotmat err={max_err_r}"
    assert max_err_e < 1e-12, f"euler roundtrip err={max_err_e}"

    for p_pole in (0.5 * math.pi, -0.5 * math.pi):
        for y_test in (-1.1, 0.0, 0.7, 2.3):
            q_pole = ze.euler_zyx_to_quat_wxyz(0.0, p_pole, y_test)
            e_pole = ze.quat_wxyz_to_euler_zyx(q_pole)
            assert np.all(np.isfinite(e_pole))
            assert abs(e_pole[1] - p_pole) < 1e-7
            R_ref = quat_wxyz_to_rotmat(q_pole)
            R_rec = _rotmat_zyx(float(e_pole[0]), float(e_pole[1]), float(e_pole[2]))
            assert float(np.max(np.abs(R_ref - R_rec))) < 1e-6, "gimbal-lock rotmat mismatch"
    print(f"[PASS] test_euler_quat_roundtrip_and_gimbal_lock (max_R={max_err_r:.2e}, max_E={max_err_e:.2e})")


def test_mujoco_obs_shapes_and_unpack() -> None:
    for sig, att, exp_dim in [
        (False, False, 22),
        (True, False, 26),
        (False, True, 28),
        (True, True, 32),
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
            seed=42,
        )
        obs, info = env.reset(seed=42)
        assert obs.shape == (exp_dim,), f"expected ({exp_dim},), got {obs.shape}"
        assert env.observation_space.contains(obs), f"reset obs outside space for dim={exp_dim}"
        for _ in range(30):
            obs, _, term, trunc, info = env.step(np.zeros(4, dtype=np.float32))
            if term or trunc:
                break
        assert obs.shape == (exp_dim,)
        assert env.observation_space.contains(obs), f"step obs outside space for dim={exp_dim}"
        att_live = env.get_uav_attitude()
        assert att_live["is_physics_truth"] is True
        assert att_live["euler_convention"] == "intrinsic_ZYX_ENU"
        for k in ("uav_roll_rad", "uav_pitch_rad", "uav_yaw_rad", "uav_roll_deg", "uav_pitch_deg", "uav_yaw_deg", "uav_tilt_deg"):
            assert k in info and math.isfinite(info[k])
            assert abs(info[k] - att_live[k]) < 1e-12
        dec = ze.unpack_mujoco_obs(obs)
        if att:
            assert abs(dec["uav_roll_rad"] - info["uav_roll_rad"]) < 1e-5
            assert abs(dec["uav_pitch_rad"] - info["uav_pitch_rad"]) < 1e-5
            assert abs(dec["uav_yaw_rad"] - info["uav_yaw_rad"]) < 1e-5
            assert np.max(np.abs(np.array(dec["uav_angvel_rad_s"]) - np.array(info["uav_angvel_rad_s"]))) < 1e-5
        else:
            assert "uav_roll_rad" not in dec
        if sig:
            assert "rtk_state" in dec
        env.close()
    print("[PASS] test_mujoco_obs_shapes_and_unpack (22/26/28/32D)")


def test_dynamic_attitude_and_zero_physics_drift() -> None:
    env_off = ze.ZhushanSlingEnv(
        backend="mujoco", airframe="T100S", scene_id="A0009_S0026",
        max_laps=1, wind_ms=4.0, canopy_aware_clearance=True,
        include_attitude_obs=False, seed=42,
    )
    env_on = ze.ZhushanSlingEnv(
        backend="mujoco", airframe="T100S", scene_id="A0009_S0026",
        max_laps=1, wind_ms=4.0, canopy_aware_clearance=True,
        include_attitude_obs=True, seed=42,
    )
    obs0, _ = env_off.reset(seed=42)
    obs1, _ = env_on.reset(seed=42)
    assert obs0.shape == (22,) and obs1.shape == (28,)
    max_pos_diff = 0.0
    max_quat_diff = 0.0
    max_abs_pitch = 0.0
    for _ in range(400):
        z = np.zeros(4, dtype=np.float32)
        o0, _, t0, tr0, i0 = env_off.step(z)
        o1, _, t1, tr1, i1 = env_on.step(z)
        max_pos_diff = max(max_pos_diff, float(np.max(np.abs(o0[:3] - o1[:3]))))
        max_quat_diff = max(max_quat_diff, float(np.max(np.abs(np.array(i0["uav_quat_wxyz"]) - np.array(i1["uav_quat_wxyz"])))))
        max_abs_pitch = max(max_abs_pitch, abs(float(i1["uav_pitch_deg"])))
        if t0 or tr0 or t1 or tr1:
            break
    env_off.close()
    env_on.close()
    assert max_pos_diff == 0.0, f"physics pos drift={max_pos_diff}"
    assert max_quat_diff == 0.0, f"physics quat drift={max_quat_diff}"
    assert max_abs_pitch > 1.0, f"expected dynamic pitch > 1 deg, got {max_abs_pitch}"
    print(f"[PASS] test_dynamic_attitude_and_zero_physics_drift (pos_diff={max_pos_diff}, quat_diff={max_quat_diff}, max_pitch={max_abs_pitch:.2f}deg)")


def test_run_episode_and_reduced_backend() -> None:
    env_m = ze.ZhushanSlingEnv(
        backend="mujoco", airframe="T100S", scene_id="A0009_S0026",
        max_laps=1, wind_ms=4.0, canopy_aware_clearance=True, seed=42,
    )
    summary = env_m.run_episode(ze.V5BaselinePolicy(), seed=42, telemetry_hz=2.0)
    assert len(summary["telemetry"]) > 5
    fr = summary["telemetry"][len(summary["telemetry"]) // 2]
    for k in ("uav_euler_deg", "uav_euler_rad", "uav_quat_wxyz", "uav_angvel_rad_s", "uav_tilt_deg"):
        assert k in fr
    for k in ("max_tilt_deg", "max_abs_roll_deg", "max_abs_pitch_deg"):
        assert k in summary and math.isfinite(summary[k])
    assert summary["max_tilt_deg"] > 1.0
    env_m.close()

    env_r = ze.ZhushanSlingEnv(backend="reduced", airframe="T100S", scene_id="A0009_S0026", seed=42)
    obs_r, info_r = env_r.reset(seed=42)
    assert obs_r.shape == (9,)
    assert info_r["is_physics_truth"] is False
    assert info_r["uav_euler_deg"] == [0.0, 0.0, 0.0]
    obs_r2, _, _, _, info_r2 = env_r.step(np.array([0.8, 0.7, 0.5], dtype=np.float32))
    assert obs_r2.shape == (9,) and info_r2["is_physics_truth"] is False
    env_r.close()
    print(f"[PASS] test_run_episode_and_reduced_backend (max_tilt={summary['max_tilt_deg']:.2f}deg, max_roll={summary['max_abs_roll_deg']:.2f}deg, max_pitch={summary['max_abs_pitch_deg']:.2f}deg)")


if __name__ == "__main__":
    test_euler_quat_roundtrip_and_gimbal_lock()
    test_mujoco_obs_shapes_and_unpack()
    test_dynamic_attitude_and_zero_physics_drift()
    test_run_episode_and_reduced_backend()
    print("ALL_ATTITUDE_EULER_TESTS_PASSED")
