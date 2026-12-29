"""Collaborator Quickstart Demo for Zhushan UAV Bamboo-Sling Gymnasium SDK.

Run on gpu016-via115:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    /data/bamboo_mujoco_sim/.venv/bin/python /data/bamboo_mujoco_sim/zhushan_env/demo_quickstart.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict

SIM_ROOT = Path("/data/bamboo_mujoco_sim")
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))

import numpy as np

from zhushan_env import (
    BasePilotPolicy,
    Heuristic90DoDPolicy,
    V5BaselinePolicy,
    ZhushanSlingEnv,
)


class CustomAdaptivePayloadPolicy(BasePilotPolicy):
    """Example collaborator policy: tapers payload mass as battery SOC drops."""

    name = "CustomAdaptivePayloadPolicy"

    def plan_next_lap(self, lap_obs: Dict[str, Any]) -> Dict[str, Any]:
        soc = float(lap_obs["soc_pct"])
        lap_idx = int(lap_obs["lap_idx"])
        max_laps = int(lap_obs["max_laps"])
        if soc <= 24.0 or lap_idx >= max_laps:
            return {
                "action": "swap_battery",
                "payload_kg": float(lap_obs["payload_kg"]),
                "v_cruise_ms": None,
                "h_margin_m": None,
                "waypoints_xyz": None,
            }
        # Lighter payload when SOC is lower to preserve voltage headroom
        next_q = 78.0 if soc > 65.0 else 66.0
        return {
            "action": "continue",
            "payload_kg": next_q,
            "v_cruise_ms": 12.0,
            "h_margin_m": None,
            "waypoints_xyz": None,
        }


def main() -> None:
    print("=== 1. Reduced-Order Fast Rollout (V5BaselinePolicy vs Heuristic90DoDPolicy) ===")
    env_red = ZhushanSlingEnv(backend="reduced", airframe="T100S", max_laps=6, start_soc_pct=90.0, wind_ms=4.0)
    v5_pol = V5BaselinePolicy()
    h90_pol = Heuristic90DoDPolicy()

    t0 = time.perf_counter()
    res_v5 = env_red.run_episode(v5_pol, seed=42)
    t_v5_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    res_h90 = env_red.run_episode(h90_pol, seed=42)
    t_h90_ms = (time.perf_counter() - t0) * 1000.0

    res_custom = env_red.run_episode(CustomAdaptivePayloadPolicy(), seed=42)

    for label, res, dt_ms in (
        ("V5BaselinePolicy", res_v5, t_v5_ms),
        ("Heuristic90DoDPolicy", res_h90, t_h90_ms),
        ("CustomAdaptivePayload", res_custom, 0.0),
    ):
        print(
            f"  {label:22s} | laps={res['n_laps_completed']} | "
            f"SOC: {res['start_soc_pct']:.1f}%->{res['end_soc_pct']:.1f}% | "
            f"profit={res['cum_profit_yuan']:+6.2f} RMB | "
            f"cost={res['yuan_per_ton']:5.1f} RMB/t | "
            f"t/h={res['ton_per_hour']:.2f} | safe={res['safety_passed']} | "
            f"dt={dt_ms:.2f} ms"
        )

    print("\n=== 2. Standard Gymnasium RL Step Loop (backend='reduced') ===")
    obs, info = env_red.reset(seed=7)
    total_r = 0.0
    for step_i in range(4):
        action = np.array([1.0 if step_i < 3 else -1.0, 0.65, 0.50], dtype=np.float32)
        obs, reward, terminated, truncated, info = env_red.step(action)
        total_r += reward
        if terminated or truncated:
            break
    print(f"  Gym loop finished: steps={step_i + 1}, end_soc={info['soc_pct']:.1f}%, total_reward={total_r:+.2f} RMB")

    print("\n=== 3. Real 500 Hz MuJoCo 3D Multi-Lap Rollout (V5BaselinePolicy, max_laps=2) ===")
    env_mj = ZhushanSlingEnv(
        backend="mujoco",
        airframe="T100S",
        max_laps=2,
        wind_ms=4.0,
        gust_amp_ms=1.0,
        control_hz=20.0,
    )
    n_frames = 0

    def _on_frame(frame: Dict[str, Any]) -> None:
        nonlocal n_frames
        n_frames += 1

    t0 = time.perf_counter()
    res_mj = env_mj.run_episode(v5_pol, frame_cb=_on_frame, seed=42, frame_cb_hz=15.0)
    wall_s = time.perf_counter() - t0
    print(
        f"  MuJoCo 2-lap sortie | success={res_mj['success']} | safe={res_mj['safety_passed']} | "
        f"laps={res_mj['n_laps_completed']} | payload={res_mj['total_payload_kg']:.1f} kg | "
        f"flight={res_mj['total_flight_s']:.1f} s | energy={res_mj['total_energy_Wh']:.1f} Wh | "
        f"SOC={res_mj['start_soc_pct']:.1f}%->{res_mj['end_soc_pct']:.1f}% | "
        f"max_swing={res_mj['max_swing_deg']:.2f} deg | min_clr={res_mj['min_clearance_m']:.2f} m | "
        f"profit={res_mj['cum_profit_yuan']:+.2f} RMB | frames={n_frames} | wall={wall_s:.2f} s"
    )
    env_mj.close()
    env_red.close()


if __name__ == "__main__":
    main()
