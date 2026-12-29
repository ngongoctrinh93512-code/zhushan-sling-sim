"""Automated Verification Suite for Zhushan UAV Bamboo-Sling Gymnasium SDK.

Run on gpu016-via115:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    /data/bamboo_mujoco_sim/.venv/bin/python /data/bamboo_mujoco_sim/zhushan_env/test_env.py
"""

from __future__ import annotations

import math
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

SIM_ROOT = Path("/data/bamboo_mujoco_sim")
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

import numpy as np
from gymnasium.utils.env_checker import check_env

from zhushan_env import (
    BasePilotPolicy,
    Heuristic90DoDPolicy,
    V5BaselinePolicy,
    ZhushanSlingEnv,
)

REQUIRED_SUMMARY_KEYS = {
    "backend",
    "airframe",
    "scene_id",
    "success",
    "safety_passed",
    "n_laps_completed",
    "total_payload_kg",
    "total_flight_s",
    "total_energy_Wh",
    "start_soc_pct",
    "end_soc_pct",
    "ton_per_hour",
    "yuan_per_ton",
    "cum_profit_yuan",
    "max_swing_deg",
    "min_clearance_m",
    "n_warnings",
    "n_violations",
    "events",
    "laps",
    "telemetry",
}

REQUIRED_FRAME_KEYS = {
    "t_s",
    "lap",
    "phase",
    "uav_pos",
    "uav_vel",
    "hook_pos",
    "bundle_pos",
    "is_loaded",
    "swing_deg",
    "cable_tension_N",
    "min_clearance_m",
    "power_kw",
    "energy_wh",
    "soc_pct",
    "v_cont",
    "v_swap",
    "p_cont",
    "cum_profit_yuan",
    "events",
    "wind_ms",
}


def _assert_no_nans(obj: Any, path: str = "root") -> None:
    if isinstance(obj, (float, np.floating)):
        assert math.isfinite(float(obj)), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, np.ndarray):
        assert np.all(np.isfinite(obj)), f"Non-finite array at {path}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nans(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_no_nans(v, f"{path}[{i}]")


def _assert_summary_schema(res: Dict[str, Any], expected_backend: str) -> None:
    missing = REQUIRED_SUMMARY_KEYS - set(res.keys())
    assert not missing, f"Missing summary keys: {missing}"
    assert res["backend"] == expected_backend
    _assert_no_nans(res, f"summary({expected_backend})")


def _assert_frame_schema(frame: Dict[str, Any]) -> None:
    missing = REQUIRED_FRAME_KEYS - set(frame.keys())
    assert not missing, f"Missing frame keys: {missing}"
    _assert_no_nans(frame, "frame")
    for k in ("uav_pos", "uav_vel", "hook_pos", "bundle_pos"):
        assert len(frame[k]) == 3, f"Expected 3D vector for {k}, got {frame[k]}"


def test_1_gymnasium_check_env() -> None:
    print("[1/7] Running gymnasium.utils.env_checker.check_env on reduced & mujoco...")
    env_r = ZhushanSlingEnv(backend="reduced", airframe="T100S", max_laps=6)
    check_env(env_r, skip_render_check=True)
    env_r.close()

    env_m = ZhushanSlingEnv(backend="mujoco", airframe="T100S", max_laps=1)
    check_env(env_m, skip_render_check=True)
    env_m.close()
    print("  PASS: check_env passed cleanly on BOTH backend='reduced' and backend='mujoco'!")


def test_2_reduced_speed_and_policies() -> None:
    print("[2/7] Testing reduced-order speed (< 0.5 ms/ep), V5BaselinePolicy, Heuristic90DoDPolicy, & low-SOC penalty...")
    env = ZhushanSlingEnv(backend="reduced", airframe="T100S", max_laps=6, wind_ms=4.0)
    v5 = V5BaselinePolicy()
    h90 = Heuristic90DoDPolicy()

    # Warmup + benchmark 100 episodes of pure Gym step loop
    act_cont = np.array([1.0, 0.65, 0.5], dtype=np.float32)
    act_swap = np.array([-1.0, 0.65, 0.5], dtype=np.float32)
    n_ep = 100
    t0 = time.perf_counter()
    for _ in range(n_ep):
        env.reset(seed=42)
        for k in range(4):
            _, _, term, trunc, _ = env.step(act_cont if k < 3 else act_swap)
            if term or trunc:
                break
    ms_per_ep = (time.perf_counter() - t0) * 1000.0 / n_ep
    assert ms_per_ep < 0.5, f"Reduced backend too slow: {ms_per_ep:.3f} ms/ep (expected < 0.5 ms/ep)"

    frames_r: List[Dict[str, Any]] = []
    res_v5 = env.run_episode(v5, frame_cb=frames_r.append, seed=42)
    _assert_summary_schema(res_v5, "reduced")
    assert res_v5["success"] is True and res_v5["safety_passed"] is True
    assert res_v5["n_laps_completed"] >= 2
    assert res_v5["end_soc_pct"] >= 10.0
    assert len(frames_r) >= res_v5["n_laps_completed"]
    for fr in frames_r:
        _assert_frame_schema(fr)

    env_90 = ZhushanSlingEnv(backend="reduced", airframe="T100S", max_laps=6, start_soc_pct=90.0, wind_ms=4.0)
    res_v5_90 = env_90.run_episode(v5, seed=42)
    res_h90 = env_90.run_episode(h90, seed=42)
    _assert_summary_schema(res_v5_90, "reduced")
    _assert_summary_schema(res_h90, "reduced")
    assert res_v5_90["safety_passed"] is True and res_h90["safety_passed"] is False
    assert res_v5_90["cum_profit_yuan"] > res_h90["cum_profit_yuan"] + 100.0
    env_90.close()

    # Force low-SOC landing penalty check (< 10% SOC)
    env.reset(seed=42, options={"start_soc_pct": 18.0})
    _, r_pen, term, _, info = env.step(act_cont)
    assert term is True, "Expected terminated=True on SOC < 10%"
    assert r_pen < -100.0, f"Expected severe low-SOC penalty, got {r_pen}"
    ev_types = [e["type"] for e in info["events"]]
    assert "LOW_SOC_FORCED_LAND" in ev_types, f"Expected LOW_SOC_FORCED_LAND in {ev_types}"
    assert info["safety_passed"] is False

    env.close()
    print(
        f"  PASS: reduced={ms_per_ep:.3f} ms/ep | V5 laps={res_v5['n_laps_completed']}, "
        f"end_soc={res_v5['end_soc_pct']:.1f}%, profit={res_v5['cum_profit_yuan']:+.2f} RMB | "
        f"H90 laps={res_h90['n_laps_completed']}, end_soc={res_h90['end_soc_pct']:.1f}%, safe={res_h90['safety_passed']}"
    )


def test_3_mujoco_v5_baseline_2laps() -> None:
    print("[3/7] Running MuJoCo 2-lap closed-loop sortie with V5BaselinePolicy & live frame_cb...")
    env = ZhushanSlingEnv(
        backend="mujoco",
        airframe="T100S",
        max_laps=2,
        wind_ms=4.0,
        gust_amp_ms=1.0,
        control_hz=20.0,
    )
    v5 = V5BaselinePolicy()
    frames: List[Dict[str, Any]] = []

    t0 = time.perf_counter()
    res = env.run_episode(v5, frame_cb=frames.append, seed=42, frame_cb_hz=15.0)
    wall_s = time.perf_counter() - t0

    _assert_summary_schema(res, "mujoco")
    assert res["success"] is True, f"MuJoCo sortie failed: {res}"
    assert res["safety_passed"] is True
    assert res["n_laps_completed"] == 2, f"Expected 2 laps, got {res['n_laps_completed']}"
    assert res["n_violations"] == 0
    assert res["total_energy_Wh"] > 100.0
    assert res["end_soc_pct"] < res["start_soc_pct"]
    assert res["min_clearance_m"] > 3.0
    assert res["max_swing_deg"] < 25.0
    assert len(frames) > 200, f"Expected live frame_cb firing ~15 Hz, got only {len(frames)} frames"
    _assert_frame_schema(frames[0])
    _assert_frame_schema(frames[len(frames) // 2])
    _assert_frame_schema(frames[-1])

    eff_hz = len(frames) / max(res["total_flight_s"], 1.0)
    assert 8.0 <= eff_hz <= 25.0, f"Unexpected frame_cb rate: {eff_hz:.2f} Hz"

    env.close()
    print(
        f"  PASS: MuJoCo V5 2-lap | flight={res['total_flight_s']:.1f}s | "
        f"energy={res['total_energy_Wh']:.1f} Wh | SOC={res['start_soc_pct']:.1f}%->{res['end_soc_pct']:.1f}% | "
        f"max_swing={res['max_swing_deg']:.2f} deg | min_clr={res['min_clearance_m']:.2f} m | "
        f"profit={res['cum_profit_yuan']:+.2f} RMB | frames={len(frames)} ({eff_hz:.1f} Hz) | wall={wall_s:.2f}s"
    )


class _DynamicPayloadAndParamsPolicy(BasePilotPolicy):
    """Changes payload_kg from 62 kg (Lap 1) -> 84 kg (Lap 2) + custom v_cruise, h_margin, waypoints."""

    def __init__(self) -> None:
        self.calls = 0

    def plan_next_lap(self, lap_obs: Dict[str, Any]) -> Dict[str, Any]:
        self.calls += 1
        if int(lap_obs["lap_idx"]) == 1:
            return {
                "action": "continue",
                "payload_kg": 84.0,
                "v_cruise_ms": 11.5,
                "h_margin_m": 24.0,
                "waypoints_xyz": [[0.0, 0.0, 148.0], [128.0, 4.0, 140.0], [255.0, 0.0, 110.0]],
            }
        return {
            "action": "swap_battery",
            "payload_kg": 84.0,
            "v_cruise_ms": None,
            "h_margin_m": None,
            "waypoints_xyz": None,
        }


def test_4_mujoco_dynamic_payload_and_live_perturbation() -> None:
    print("[4/7] Testing dynamic payload_kg change (62 kg -> 84 kg) & set_live_params mid-sortie...")
    env = ZhushanSlingEnv(
        backend="mujoco",
        airframe="T100S",
        max_laps=2,
        payload_kg=62.0,
        wind_ms=3.0,
        gust_amp_ms=0.5,
        control_hz=20.0,
    )
    pol = _DynamicPayloadAndParamsPolicy()
    perturbed = {"done": False}

    def _live_cb(frame: Dict[str, Any]) -> None:
        if not perturbed["done"] and frame["lap"] == 2 and frame["phase"] == "CLIMB_CRUISE_TO_A":
            env.set_live_params(wind_ms=5.5, gust_amp_ms=1.2, anti_swing=True)
            perturbed["done"] = True

    t0 = time.perf_counter()
    res = env.run_episode(pol, frame_cb=_live_cb, seed=101, frame_cb_hz=10.0)
    wall_s = time.perf_counter() - t0

    _assert_summary_schema(res, "mujoco")
    assert res["success"] is True and res["safety_passed"] is True
    assert res["n_laps_completed"] == 2
    assert pol.calls == 2
    assert perturbed["done"] is True, "Expected live set_live_params perturbation to fire on lap 2"
    q1 = res["laps"][0]["payload_kg"]
    q2 = res["laps"][1]["payload_kg"]
    e1 = res["laps"][0]["lap_energy_wh"]
    e2 = res["laps"][1]["lap_energy_wh"]
    t1 = res["laps"][0]["mean_loaded_tension_N"]
    t2 = res["laps"][1]["mean_loaded_tension_N"]
    assert abs(q1 - 62.0) < 1e-3, f"Expected lap 1 payload 62 kg, got {q1}"
    assert abs(q2 - 84.0) < 1e-3, f"Expected lap 2 payload 84 kg, got {q2}"
    assert abs(res["total_payload_kg"] - 146.0) < 1e-3
    assert t2 > t1 + 150.0, f"Expected higher steady cruise cable tension on heavier lap 2: {t1:.1f} N vs {t2:.1f} N"
    assert e2 > e1, f"Expected higher energy on heavier+windier lap 2: {e1:.1f} Wh vs {e2:.1f} Wh"

    env.close()
    print(
        f"  PASS: Lap1(62 kg) E={e1:.1f} Wh, T_cruise={t1:.1f} N -> Lap2(84 kg, wind=5.5 m/s) "
        f"E={e2:.1f} Wh, T_cruise={t2:.1f} N | wall={wall_s:.2f}s"
    )


def test_5_mujoco_low_soc_and_stop_event() -> None:
    print("[5/7] Testing MuJoCo LOW_SOC_FORCED_LAND violation & stop_event cancellation...")
    env = ZhushanSlingEnv(
        backend="mujoco",
        airframe="T100S",
        max_laps=2,
        start_soc_pct=11.0,
        wind_ms=3.0,
        control_hz=20.0,
    )
    res_low = env.run_episode(V5BaselinePolicy(), seed=7, frame_cb_hz=10.0)
    _assert_summary_schema(res_low, "mujoco")
    ev_types = [e["type"] for e in res_low["events"]]
    assert "LOW_SOC_FORCED_LAND" in ev_types, f"Expected LOW_SOC_FORCED_LAND, got {ev_types}"
    assert res_low["safety_passed"] is False
    assert res_low["n_violations"] >= 1

    # Test stop_event clean interruption
    env2 = ZhushanSlingEnv(backend="mujoco", airframe="T100S", max_laps=2, start_soc_pct=99.0)
    stop_ev = threading.Event()
    count = {"n": 0}

    def _stop_after_5(frame: Dict[str, Any]) -> None:
        count["n"] += 1
        if count["n"] >= 5:
            stop_ev.set()

    res_stop = env2.run_episode(V5BaselinePolicy(), frame_cb=_stop_after_5, stop_event=stop_ev, seed=7)
    _assert_summary_schema(res_stop, "mujoco")
    assert count["n"] == 5 and res_stop["total_flight_s"] < 5.0

    env.close()
    env2.close()
    print(f"  PASS: LOW_SOC_FORCED_LAND fired at t={res_low['total_flight_s']:.1f}s (SOC={res_low['end_soc_pct']:.2f}%); stop_event halted cleanly at {count['n']} frames.")


def test_6_step_control_override_safety_clip() -> None:
    print("[6/7] Testing Tier-3 step_control vel_cmd_xyz & acc_cmd_xyz clipping stability...")
    env = ZhushanSlingEnv(backend="mujoco", airframe="T100S", max_laps=1)

    class _OverridePolicy(BasePilotPolicy):
        def __init__(self) -> None:
            self.n = 0

        def step_control(self, rt_obs: Dict[str, Any]) -> Dict[str, Any] | None:
            self.n += 1
            if self.n <= 5:
                # Deliberately extreme vel command to verify safe airframe clipping
                return {"vel_cmd_xyz": [0.0, 0.0, 99.0]}
            if self.n <= 10:
                return {"acc_cmd_xyz": [0.0, 0.0, 50.0]}
            return None

    stop_ev = threading.Event()
    frames: List[Dict[str, Any]] = []

    def _cb(fr: Dict[str, Any]) -> None:
        frames.append(fr)
        if len(frames) >= 15:
            stop_ev.set()

    pol = _OverridePolicy()
    res = env.run_episode(pol, frame_cb=_cb, stop_event=stop_ev, seed=42, frame_cb_hz=20.0)
    _assert_summary_schema(res, "mujoco")
    assert pol.n >= 15
    assert res["safety_passed"] is True
    max_vz = max(abs(f["uav_vel"][2]) for f in frames)
    assert max_vz < 6.0, f"Expected clipped vertical velocity, got {max_vz:.2f} m/s"
    env.close()
    print(f"  PASS: step_control vel/acc overrides clipped safely (max |vz|={max_vz:.2f} m/s, 0 NaNs).")


def test_7_demo_quickstart_e2e() -> None:
    print("[7/7] Running demo_quickstart.py end-to-end...")
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(SIM_ROOT / "zhushan_env" / "demo_quickstart.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    wall_s = time.perf_counter() - t0
    assert proc.returncode == 0, f"demo_quickstart.py failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "MuJoCo 2-lap sortie | success=True" in proc.stdout, f"Unexpected demo output:\n{proc.stdout}"
    print(f"  PASS: demo_quickstart.py exited 0 in {wall_s:.2f}s!")


def main() -> None:
    t_all = time.perf_counter()
    test_1_gymnasium_check_env()
    test_2_reduced_speed_and_policies()
    test_3_mujoco_v5_baseline_2laps()
    test_4_mujoco_dynamic_payload_and_live_perturbation()
    test_5_mujoco_low_soc_and_stop_event()
    test_6_step_control_override_safety_clip()
    test_7_demo_quickstart_e2e()
    print(f"\nALL 7 TEST SUITES PASSED in {time.perf_counter() - t_all:.2f}s!")


if __name__ == "__main__":
    main()
