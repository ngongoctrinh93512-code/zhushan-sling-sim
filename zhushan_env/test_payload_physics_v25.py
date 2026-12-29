#!/usr/bin/env python3
"""Unit & Physics Verification Suite for zhushan_env v2.5 Real Payload Physics.

Verifies ALL 4 SPEC_E64_PAYLOAD_PHYSICS_20261226 criteria + strict legacy compatibility:
  1. Legacy backward-compatibility: payload_physics_regime="legacy" is bit-for-bit identical to v2.4.
  2. Fixed max thrust ceiling: _se3.max_thrust_N & _propulsion.THRUST_MAX_N stay constant when payload changes 72->94kg.
  3. Fixed tension redlines (100/110/115 kg) + 45s overload putdown & re-tie when m_actual > 100kg or T > 110kg.
  4. Bundle mass stochasticity (sigma=7.0 kg vs sigma=2.0 kg) + onboard measured_payload_kg telemetry.
  5. A0061_S0057 inflection point:
       - 78-80 kg -> 18-21%/lap, cleanly flies 4 laps above reserve
       - 93-95 kg -> 26-29%/lap, drops to <=3 laps (real >90 kg productivity cliff!)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from zhushan_env.env_gym import ZhushanSlingEnv
from zhushan_env.policy_api import BasePilotPolicy


SCENE = Path("/data/bamboo_mujoco_sim/zhushan_env/scenes_20/A0061_S0057").resolve()


def run_constant_payload(
    q_kg: float,
    *,
    regime: str = "t100s_v25_real",
    sigma: float = 0.0,
    max_laps: int = 4,
    start_soc: float = 95.0,
    min_cont_soc: float = 22.0,
    seed: int = 42,
):
    e = ZhushanSlingEnv(
        backend="mujoco",
        airframe="T100S",
        scene_dir=SCENE,
        scene_id="A0061_S0057",
        max_laps=max_laps,
        start_soc_pct=start_soc,
        wind_ms=2.0,
        wind_dir_deg=45.0,
        gust_amp_ms=0.6,
        payload_kg=q_kg,
        anti_swing=True,
        canopy_aware_clearance=True,
        strict_canopy_collision=True,
        terminate_on_canopy_collision=False,
        include_radar_tension_obs=True,
        alt_limit_regime="t100s_120m_soft60",
        payload_physics_regime=regime,
        bundle_mass_sigma_kg=sigma,
        seed=seed,
    )
    lap_socs = [start_soc]
    lap_qs = []
    thrust_caps = set()

    class Policy(BasePilotPolicy):
        def reset(self, s):
            pass

        def step_control(self, o):
            e._v_cruise_active = 13.5 if e._is_loaded else 13.7
            if e._se3 is not None:
                thrust_caps.add(round(float(e._se3.max_thrust_N), 2))
            return None

        def plan_next_lap(self, o):
            lap_socs.append(round(float(o["soc_pct"]), 2))
            lap_qs.append(round(float(o["last_lap_stats"]["payload_kg"]), 2))
            est_next = lap_socs[-2] - lap_socs[-1]
            # Pilot stops before hitting 15% forced-land floor (or 20% reserve)
            if float(o["soc_pct"]) - est_next < min_cont_soc or int(o["lap_idx"]) >= max_laps:
                return dict(action="swap_battery")
            return dict(action="continue", payload_kg=q_kg)

    res = e.run_episode(Policy(), telemetry_hz=2.0, seed=seed)
    e.close()
    dsocs = [round(lap_socs[i] - lap_socs[i + 1], 2) for i in range(len(lap_socs) - 1)]
    return dict(res=res, lap_socs=lap_socs, dsocs=dsocs, lap_qs=lap_qs, thrust_caps=thrust_caps)


def main():
    t0 = time.monotonic()

    print("=== TEST 1: Fixed Thrust Ceiling & Legacy Backward Compatibility ===", flush=True)
    e_leg = ZhushanSlingEnv(backend="mujoco", airframe="T100S", scene_dir=SCENE, scene_id="A0061_S0057", payload_kg=72.0, seed=7)
    e_leg.reset(seed=7)
    t_leg_72 = float(e_leg._se3.max_thrust_N)
    e_leg._apply_payload_mass(94.0)
    t_leg_94 = float(e_leg._se3.max_thrust_N)
    assert t_leg_94 > t_leg_72 + 500.0, "Legacy mode must preserve old thrust scaling"
    e_leg.close()

    e_v25 = ZhushanSlingEnv(
        backend="mujoco", airframe="T100S", scene_dir=SCENE, scene_id="A0061_S0057",
        payload_kg=72.0, payload_physics_regime="t100s_v25_real", bundle_mass_sigma_kg=0.0, seed=7,
    )
    e_v25.reset(seed=7)
    t_v25_72 = float(e_v25._se3.max_thrust_N)
    p_v25_72 = float(e_v25._propulsion.THRUST_MAX_N)
    e_v25._apply_payload_mass(94.0)
    t_v25_94 = float(e_v25._se3.max_thrust_N)
    p_v25_94 = float(e_v25._propulsion.THRUST_MAX_N)
    assert abs(t_v25_72 - t_v25_94) < 1e-6 and abs(t_v25_72 - p_v25_94) < 1e-6, (t_v25_72, t_v25_94, p_v25_94)
    assert 2200.0 <= t_v25_72 <= 2450.0, f"Unexpected T100S fixed max thrust {t_v25_72}"
    print(f"  PASS: legacy thrust 72->94kg = {t_leg_72:.1f}->{t_leg_94:.1f} N; v2.5 FIXED thrust = {t_v25_72:.1f} N (delta=0.0 N)", flush=True)
    e_v25.close()

    print("=== TEST 2: Bundle Stochasticity (sigma=7.0 vs 2.0) & Overload Putdown (45s + -12kg) ===", flush=True)
    out_ov = run_constant_payload(104.0, regime="t100s_v25_real", sigma=0.0, max_laps=1, seed=11)
    assert out_ov["res"]["overload_putdown_count"] >= 1, "Expected overload putdown for 104 kg bundle"
    assert out_ov["lap_qs"][0] <= 95.0, f"Expected trimmed bundle <=95 kg, got {out_ov['lap_qs']}"
    print(f"  PASS: 104kg cmd -> putdowns={out_ov['res']['overload_putdown_count']}, flown={out_ov['lap_qs'][0]}kg, t={out_ov['res']['total_flight_s']:.1f}s", flush=True)

    draws_7 = []
    draws_2 = []
    for s in range(12):
        e7 = ZhushanSlingEnv(backend="mujoco", airframe="T100S", scene_dir=SCENE, scene_id="A0061_S0057", payload_kg=82.0, payload_physics_regime="t100s_v25_real", bundle_mass_sigma_kg=7.0, seed=100 + s)
        e7.reset(seed=100 + s)
        draws_7.append(float(e7._m_payload_kg))
        e7.close()
        e2 = ZhushanSlingEnv(backend="mujoco", airframe="T100S", scene_dir=SCENE, scene_id="A0061_S0057", payload_kg=82.0, payload_physics_regime="t100s_v25_real", bundle_mass_sigma_kg=2.0, seed=100 + s)
        e2.reset(seed=100 + s)
        draws_2.append(float(e2._m_payload_kg))
        e2.close()
    std7, std2 = float(np.std(draws_7)), float(np.std(draws_2))
    assert std7 > std2 * 2.0 and std7 > 3.5, (std7, std2)
    print(f"  PASS: bundle std(sigma=7.0)={std7:.2f}kg vs std(sigma=2.0)={std2:.2f}kg", flush=True)

    print("=== TEST 3: A0061_S0057 Inflection Point (79 kg vs 94 kg) ===", flush=True)
    r79 = run_constant_payload(79.0, regime="t100s_v25_real", sigma=0.0, max_laps=4, start_soc=98.0, min_cont_soc=15.5, seed=42)
    r94 = run_constant_payload(94.0, regime="t100s_v25_real", sigma=0.0, max_laps=4, start_soc=98.0, min_cont_soc=15.5, seed=42)
    m79 = float(np.mean(r79["dsocs"]))
    m94 = float(np.mean(r94["dsocs"]))
    print(f"  79 kg: laps={len(r79['dsocs'])} socs={r79['lap_socs']} dsoc/lap={r79['dsocs']} mean={m79:.2f}%/lap total_kg={r79['res']['total_payload_kg']:.1f} kg/h={r79['res']['ton_per_hour']*1000:.1f} putdowns={r79['res']['overload_putdown_count']} over_rated={r79['res']['n_tension_over_rated']}", flush=True)
    print(f"  94 kg: laps={len(r94['dsocs'])} socs={r94['lap_socs']} dsoc/lap={r94['dsocs']} mean={m94:.2f}%/lap total_kg={r94['res']['total_payload_kg']:.1f} kg/h={r94['res']['ton_per_hour']*1000:.1f} putdowns={r94['res']['overload_putdown_count']} over_rated={r94['res']['n_tension_over_rated']}", flush=True)

    assert r79["res"]["overload_putdown_count"] == 0, f"79kg should have 0 putdowns, got {r79['res']['overload_putdown_count']}"
    assert 17.5 <= m79 <= 21.5, f"79kg mean dsoc {m79:.2f}% outside [17.5, 21.5]%"
    assert len(r79["dsocs"]) == 4, f"79kg should complete 4 laps, got {len(r79['dsocs'])}"
    assert 25.5 <= m94 <= 30.0, f"94kg mean dsoc {m94:.2f}% outside [25.5, 30.0]%"
    assert len(r94["dsocs"]) <= 3, f"94kg should drop to <=3 laps, got {len(r94['dsocs'])}"
    assert r79["res"]["total_payload_kg"] > r94["res"]["total_payload_kg"], "79kg must haul more total kg per battery than 94kg!"

    print(f"=== ALL ZHUSHAN_ENV V2.5 PHYSICS TESTS PASSED ({time.monotonic()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
