#!/usr/bin/env python3
"""Hard acceptance unit tests for Swap-WAM v2.6 Lane 2 (No God-View Lookahead, E103/107/109/111 + v2.5,
Req #2 radar_jump_filter, Req #3 configurable alt_limit_regime)."""

from __future__ import annotations

import math
import time
import numpy as np
import zhushan_env as ze


class AheadMutatedTerrainProxy:
    """Wraps _FastTerrainQuery and mutates elevation, canopy, cop30, and radar offset strictly
    inside a region defined by predicate(x, y) — ZERO grid-stencil bleed outside the mutated zone!"""

    def __init__(self, base_tq, predicate, dz_ground: float = 30.0, dchm: float = 25.0):
        self._base = base_tq
        self._pred = predicate
        self._dz = float(dz_ground)
        self._dchm = float(dchm)
        self.pad_A = base_tq.pad_A
        self.pad_B = base_tq.pad_B
        self.has_canopy_height = getattr(base_tq, "has_canopy_height", False)
        self.has_empirical_radar_surface = getattr(base_tq, "has_empirical_radar_surface", False)
        self.mutated_queries = []

    def get_elevation(self, x: float, y: float) -> float:
        z = float(self._base.get_elevation(x, y))
        if self._pred(x, y):
            self.mutated_queries.append(("elev", float(x), float(y)))
            return z + self._dz
        return z

    def get_elevation_cop30(self, x: float, y: float) -> float:
        z = float(self._base.get_elevation_cop30(x, y)) if hasattr(self._base, "get_elevation_cop30") else float(self._base.get_elevation(x, y))
        if self._pred(x, y):
            self.mutated_queries.append(("cop30", float(x), float(y)))
            return z + self._dz
        return z

    def get_canopy_height(self, x: float, y: float) -> float:
        c = float(self._base.get_canopy_height(x, y)) if hasattr(self._base, "get_canopy_height") else 0.0
        if self._pred(x, y):
            self.mutated_queries.append(("chm", float(x), float(y)))
            return max(0.0, c + self._dchm)
        return c

    def get_radar_surface_offset(self, x: float, y: float) -> float:
        o = float(self._base.get_radar_surface_offset(x, y)) if hasattr(self._base, "get_radar_surface_offset") else 0.0
        if self._pred(x, y):
            self.mutated_queries.append(("radar_off", float(x), float(y)))
            return max(0.0, o + self._dchm)
        return o

    def get_radar_surface_weight(self, x: float, y: float) -> float:
        return float(self._base.get_radar_surface_weight(x, y)) if hasattr(self._base, "get_radar_surface_weight") else 0.0

    def get_terrain_slope_deg(self, x: float, y: float) -> float:
        s = float(self._base.get_terrain_slope_deg(x, y)) if hasattr(self._base, "get_terrain_slope_deg") else 0.0
        if self._pred(x, y):
            return min(75.0, s + 35.0)
        return s

    def __getattr__(self, name: str):
        return getattr(self._base, name)


def _compare_ctrl_cmd(c0: dict, c1: dict) -> float:
    d = 0.0
    for k in ("target_pos", "ref_pos", "p_cmd", "v_cmd", "a_cmd", "torque_Nm"):
        if k in c0 and k in c1:
            d = max(d, float(np.max(np.abs(np.asarray(c0[k]) - np.asarray(c1[k])))))
    if "thrust_N" in c0 and "thrust_N" in c1:
        d = max(d, abs(float(c0["thrust_N"]) - float(c1["thrust_N"])))
    if "extra_xy" in c0 and "extra_xy" in c1:
        d = max(d, max(abs(c0["extra_xy"][0] - c1["extra_xy"][0]), abs(c0["extra_xy"][1] - c1["extra_xy"][1])))
    return d


def test_1_zero_leakage_and_test_2_oracle_sensitivity() -> None:
    print("=== TEST 1 & 2: Hard Zero-Leakage (v2.6_onboard) & Sensitivity Proof (v2.6_oracle) ===", flush=True)
    for label, dz, dchm in [("spike_+30m_canopy_+25m", +30.0, +25.0), ("cliff_-20m_canopy_-10m", -20.0, -10.0)]:
        x_cut = 35.0
        e_clean = ze.make_v26_onboard_env(scene_id="A0061_S0057", max_laps=1, bundle_mass_sigma_kg=0.0, seed=17)
        e_mut = ze.make_v26_onboard_env(scene_id="A0061_S0057", max_laps=1, bundle_mass_sigma_kg=0.0, seed=17)
        o0, _ = e_clean.reset(seed=17)
        o1, _ = e_mut.reset(seed=17)
        assert np.array_equal(o0, o1), "Reset obs mismatch"

        proxy = AheadMutatedTerrainProxy(e_mut._terrain_query, lambda x, y: x >= x_cut, dz_ground=dz, dchm=dchm)
        e_mut._terrain_query = proxy

        max_obs_diff = 0.0
        max_cmd_diff = 0.0
        steps_in_cruise = 0
        reached_near_cut = False
        z_act = np.zeros(4, dtype=np.float32)

        for step_i in range(400):
            uav_x = float(e_clean._data.xpos[e_clean._uav_body_id][0])
            hook_x = float(e_clean._data.site_xpos[e_clean._hook_tip_id][0])
            if max(uav_x, hook_x) >= x_cut - 1.5:
                reached_near_cut = True
                break
            o0, r0, t0, tr0, info0 = e_clean.step(z_act)
            o1, r1, t1, tr1, info1 = e_mut.step(z_act)
            if e_clean._phase == "CRUISE_TO_B":
                steps_in_cruise += 1
            max_obs_diff = max(max_obs_diff, float(np.max(np.abs(o0 - o1))))
            max_cmd_diff = max(max_cmd_diff, _compare_ctrl_cmd(e_clean._last_ctrl_cmd, e_mut._last_ctrl_cmd))
            assert r0 == r1 and t0 == t1 and tr0 == tr1, f"Step {step_i} reward/term mismatch: {r0} vs {r1}"
            if t0 or tr0:
                break

        assert reached_near_cut and steps_in_cruise >= 40, f"Did not cruise up to x_cut={x_cut}: cruise_steps={steps_in_cruise}"
        assert max_obs_diff == 0.0, f"[{label}] ONBOARD OBS LEAKED! max_obs_diff={max_obs_diff}"
        assert max_cmd_diff == 0.0, f"[{label}] ONBOARD CTRL CMD LEAKED! max_cmd_diff={max_cmd_diff}"
        corridor_ahead_q = [q for q in proxy.mutated_queries if x_cut <= q[1] <= x_cut + 180.0]
        assert len(corridor_ahead_q) == 0, f"[{label}] Corridor ahead zone queried {len(corridor_ahead_q)} times: {corridor_ahead_q[:5]}"
        print(
            f"  PASS [v2.6_onboard {label}]: {steps_in_cruise} CRUISE_TO_B steps up to x={uav_x:.1f}m (<{x_cut}m), "
            f"max_obs_diff={max_obs_diff:.1e}, max_cmd_diff={max_cmd_diff:.1e}, corridor_ahead_queries=0 (100% bit-for-bit identical!)",
            flush=True,
        )
        e_clean.close()
        e_mut.close()

    # Also test loaded CLIMB_CRUISE_TO_A leg with +30 m spike ahead toward pad A!
    e_c = ze.make_v26_onboard_env(scene_id="A0061_S0057", max_laps=1, bundle_mass_sigma_kg=0.0, seed=17)
    e_m = ze.make_v26_onboard_env(scene_id="A0061_S0057", max_laps=1, bundle_mass_sigma_kg=0.0, seed=17)
    e_c.reset(seed=17)
    e_m.reset(seed=17)
    z_act = np.zeros(4, dtype=np.float32)
    for _ in range(2500):
        e_c.step(z_act)
        e_m.step(z_act)
        if e_c._phase == "CLIMB_CRUISE_TO_A":
            break
    assert e_c._phase == "CLIMB_CRUISE_TO_A", f"Failed to reach CLIMB_CRUISE_TO_A, at {e_c._phase}"
    start_x_loaded = float(e_c._data.xpos[e_c._uav_body_id][0])
    x_cut_loaded = start_x_loaded - 30.0
    proxy_loaded = AheadMutatedTerrainProxy(e_m._terrain_query, lambda x, y: x <= x_cut_loaded, dz_ground=+30.0, dchm=+25.0)
    e_m._terrain_query = proxy_loaded

    max_obs_diff_l = 0.0
    max_cmd_diff_l = 0.0
    loaded_steps = 0
    for _ in range(400):
        ux = float(e_c._data.xpos[e_c._uav_body_id][0])
        bx = float(e_c._data.xpos[e_c._bundle_body_id][0])
        if min(ux, bx) <= x_cut_loaded + 3.0:
            break
        o0, r0, t0, tr0, _ = e_c.step(z_act)
        o1, r1, t1, tr1, _ = e_m.step(z_act)
        loaded_steps += 1
        max_obs_diff_l = max(max_obs_diff_l, float(np.max(np.abs(o0 - o1))))
        max_cmd_diff_l = max(max_cmd_diff_l, _compare_ctrl_cmd(e_c._last_ctrl_cmd, e_m._last_ctrl_cmd))
        if t0 or tr0:
            break
    assert loaded_steps >= 20, f"Too few loaded steps before cut: {loaded_steps}"
    assert max_obs_diff_l == 0.0 and max_cmd_diff_l == 0.0 and len(proxy_loaded.mutated_queries) == 0, (
        max_obs_diff_l, max_cmd_diff_l, len(proxy_loaded.mutated_queries)
    )
    print(
        f"  PASS [v2.6_onboard LOADED CLIMB_CRUISE_TO_A]: {loaded_steps} loaded steps (x={start_x_loaded:.1f}->{ux:.1f}m, cut={x_cut_loaded:.1f}m), "
        f"max_obs_diff={max_obs_diff_l:.1e}, max_cmd_diff={max_cmd_diff_l:.1e}, ahead_queries=0",
        flush=True,
    )
    e_c.close()
    e_m.close()

    # TEST 2: Sensitivity proof — God-View Oracle (god_view_lookahead=True) MUST react to +30 m ahead spike!
    x_cut = 35.0
    eo_clean = ze.make_v26_oracle_env(scene_id="A0061_S0057", max_laps=1, bundle_mass_sigma_kg=0.0, seed=17)
    eo_mut = ze.make_v26_oracle_env(scene_id="A0061_S0057", max_laps=1, bundle_mass_sigma_kg=0.0, seed=17)
    eo_clean.reset(seed=17)
    eo_mut.reset(seed=17)
    proxy_o = AheadMutatedTerrainProxy(eo_mut._terrain_query, lambda x, y: x >= x_cut, dz_ground=+30.0, dchm=+25.0)
    eo_mut._terrain_query = proxy_o

    max_target_z_diff = 0.0
    max_obs_diff_o = 0.0
    for _ in range(120):
        ux = float(eo_clean._data.xpos[eo_clean._uav_body_id][0])
        if ux >= x_cut - 5.0:
            break
        o0, _, t0, tr0, _ = eo_clean.step(z_act)
        o1, _, t1, tr1, _ = eo_mut.step(z_act)
        max_obs_diff_o = max(max_obs_diff_o, float(np.max(np.abs(o0 - o1))))
        if "target_pos" in eo_clean._last_ctrl_cmd and "target_pos" in eo_mut._last_ctrl_cmd:
            max_target_z_diff = max(
                max_target_z_diff,
                abs(float(eo_clean._last_ctrl_cmd["target_pos"][2]) - float(eo_mut._last_ctrl_cmd["target_pos"][2])),
            )
        if t0 or tr0:
            break
    assert max_target_z_diff > 20.0, f"God-View Oracle did NOT react to +30m ahead spike! diff={max_target_z_diff}"
    assert len(proxy_o.mutated_queries) > 0, "God-View Oracle made 0 ahead queries?!"
    print(
        f"  PASS [v2.6_oracle sensitivity]: reacted to +30m ahead spike BEFORE reaching x={x_cut}m! "
        f"max_target_z_diff={max_target_z_diff:.2f}m, max_obs_diff={max_obs_diff_o:.2f}, ahead_queries={len(proxy_o.mutated_queries)}",
        flush=True,
    )
    eo_clean.close()
    eo_mut.close()


def test_3_e103_e107_req2_e111_behaviors() -> None:
    print("=== TEST 3: E103, E107/109 + Req #2 Radar Jump Filter, E111 Bundle Tip & Wait Guard ===", flush=True)
    env = ze.make_v26_onboard_env(scene_id="A0061_S0057", max_laps=1, bundle_mass_sigma_kg=0.0, seed=21)
    env.reset(seed=21)

    # 3A) E103 empty-hook swing > 5 m guard
    env._t_s = 0.0
    env._e103_margin_m = 0.0
    env._e103_next_t = 0.0
    vals = []
    for k in range(8):
        env._t_s = 0.1 * k
        m = env._update_e103_margin(np.array([8.0, 0.0, -9.0]), np.zeros(3), stage=1)
        vals.append(round(m, 4))
    assert abs(vals[0] - 0.3) < 1e-6 and abs(vals[5] - 1.8) < 1e-6 and abs(vals[7] - 1.8) < 1e-6, vals
    env._t_s = 0.8
    m_decay = env._update_e103_margin(np.array([1.0, 0.0, -12.0]), np.zeros(3), stage=1)
    assert abs(m_decay - 1.7) < 1e-6, m_decay
    print(f"  PASS [E103]: ramp={vals[:6]}, plateau={vals[6:]}, decay={m_decay:.2f}m", flush=True)

    # 3B) E107 loading-pad alignment + Req #2 radar_jump_filter
    class JumpTerrainStub:
        has_canopy_height = True
        has_empirical_radar_surface = True
        def __init__(self, pad_A, pad_B):
            self.pad_A = pad_A
            self.pad_B = pad_B
            self.offset_m = 0.0
        def get_elevation(self, x, y):
            return 50.0
        def get_elevation_cop30(self, x, y):
            return 50.0
        def get_canopy_height(self, x, y):
            return self.offset_m
        def get_radar_surface_offset(self, x, y):
            return self.offset_m
        def get_radar_surface_weight(self, x, y):
            return 1.0
        def get_terrain_slope_deg(self, x, y):
            return 10.0

    stub = JumpTerrainStub(env._pad_A_pos, env._pad_B_pos)
    stub.offset_m = 10.0
    env._terrain_query = stub
    env._is_loaded = True
    env.radar_jump_filter = False
    env.radar_pad_align = True
    env._onboard_radar_epoch = -1
    env._t_s = 1.0
    env._step_onboard_5hz_radar(np.array([env._pad_B_pos[0], env._pad_B_pos[1], 70.0]), is_init=True)
    agl_at_pad = float(env._onboard_radar_agl)
    assert abs(agl_at_pad - 20.0) < 0.05, f"E107 pad align failed at r=0: got {agl_at_pad}"
    env._onboard_radar_epoch = -1
    env._step_onboard_5hz_radar(np.array([env._pad_B_pos[0] - 12.0, env._pad_B_pos[1], 70.0]), is_init=True)
    agl_far = float(env._onboard_radar_agl)
    assert abs(agl_far - 10.0) < 0.05, f"E107 far field failed at r=12m: got {agl_far}"
    print(f"  PASS [E107 pad align]: r=0m -> {agl_at_pad:.2f}m (aligned to ground), r=12m -> {agl_far:.2f}m (surface echo)", flush=True)

    env.radar_pad_align = False
    env._is_loaded = False
    stub.offset_m = 2.0
    env.radar_jump_filter = True
    env._radar_z_hist.clear()
    env._onboard_radar_z = None
    env._radar_jump_events_suppressed = 0
    env._onboard_radar_epoch = -1
    env._t_s = 0.0
    env._step_onboard_5hz_radar(np.array([100.0, 0.0, 70.0]), is_init=True)
    agl_before = float(env._onboard_radar_agl)
    stub.offset_m = 15.0
    env._t_s = 0.20
    env._step_onboard_5hz_radar(np.array([102.0, 0.0, 70.0]), is_init=False)
    agl_spike_filt = float(env._onboard_radar_agl)
    assert env._radar_jump_events_suppressed >= 1, "Jump filter did not flag 13 m spike!"
    assert abs(agl_before - agl_spike_filt) <= 1.6, f"Filtered jump too large: {agl_before:.2f} -> {agl_spike_filt:.2f}"
    env.radar_jump_filter = False
    env._t_s = 0.40
    env._step_onboard_5hz_radar(np.array([104.0, 0.0, 70.0]), is_init=False)
    agl_spike_raw = float(env._onboard_radar_agl)
    assert abs(agl_before - agl_spike_raw) > 10.0, f"Unfiltered radar should reflect 13 m jump: {agl_before:.2f} -> {agl_spike_raw:.2f}"
    print(
        f"  PASS [Req #2 radar_jump_filter]: 18m->5m canopy spike: filtered={agl_spike_filt:.2f}m "
        f"(delta={abs(agl_before-agl_spike_filt):.2f}m, suppressed={env._radar_jump_events_suppressed}) vs raw={agl_spike_raw:.2f}m",
        flush=True,
    )

    # 3C) E111 4.5 m bamboo bundle tilted tip ground-contact geometry check
    env.close()
    env2 = ze.make_v26_onboard_env(scene_id="A0061_S0057", max_laps=1, bundle_mass_sigma_kg=0.0, seed=21)
    env2.reset(seed=21)
    pa = env2._pad_A_pos.copy()
    gnd_a = env2._ground_z(pa[0], pa[1])
    q_sl = slice(env2._bundle_qpos_adr, env2._bundle_qpos_adr + 7)
    env2._data.qpos[q_sl][:3] = np.array([pa[0], pa[1], gnd_a + 2.0])
    ang = math.radians(40.0)
    env2._data.qpos[q_sl][3:7] = np.array([math.cos(ang / 2.0), 0.0, math.sin(ang / 2.0), 0.0])
    import mujoco
    mujoco.mj_forward(env2._model, env2._data)
    tip_agl, max_tilt, _ = env2._compute_bundle_tip_clearance()
    assert 35.0 <= max_tilt <= 45.0, f"Expected ~40 deg bundle tilt, got {max_tilt:.2f}"
    assert tip_agl < 0.85, f"Expected tilted 4.5 m tip AGL < 0.85 m at center_agl=2.0 m, got {tip_agl:.3f} m"
    print(f"  PASS [E111 bundle tip]: center_agl=2.00m, tilt={max_tilt:.1f}deg -> tip_agl={tip_agl:.3f}m", flush=True)
    env2.close()


def test_4_alt_limit_regimes_and_antiswing_hook() -> None:
    print("=== TEST 4: Req #3 Configurable alt_limit_regime & Lane 1 anti_swing_mode Hook ===", flush=True)
    cfg_t100s = ze.resolve_alt_limit_config("empirical_v26_configurable", airframe="T100S", era="gen3_2026")
    cfg_t100 = ze.resolve_alt_limit_config("empirical_v26_configurable", airframe="T100", era="gen1_2025")
    cfg_t70 = ze.resolve_alt_limit_config("empirical_v26_configurable", airframe="T70", era="gen3_2026")
    cfg_custom = ze.resolve_alt_limit_config(
        "empirical_v26_configurable",
        airframe="T100S",
        era="gen3_2026",
        override_config={"alt_hard_cap_loaded_m": 95.0, "alt_hard_cap_unloaded_m": 135.0, "radar_switch_m": 56.5},
    )
    assert cfg_t100s["asymmetric_climb_cap_m"] is None and cfg_t100["asymmetric_climb_cap_m"] == 58.0
    assert cfg_t70["alt_hard_cap_loaded_m"] == 100.0 and cfg_t70["alt_hard_cap_unloaded_m"] == 120.0
    assert cfg_custom["alt_hard_cap_loaded_m"] == 95.0 and cfg_custom["radar_switch_m"] == 56.5

    env_c = ze.make_v26_onboard_env(
        scene_id="A0061_S0057",
        max_laps=1,
        anti_swing_mode="zv2_active",
        alt_limit_config={"alt_hard_cap_loaded_m": 95.0, "alt_hard_cap_unloaded_m": 135.0, "radar_switch_m": 56.5},
    )
    assert env_c.anti_swing_mode == "zv2_active"
    assert env_c.alt_hard_cap_loaded_m == 95.0 and env_c.alt_hard_cap_unloaded_m == 135.0
    assert abs(env_c.radar_mmwave_range_m - 56.5) < 1e-6
    env_c.close()

    env_lf = ze.ZhushanSlingEnv(backend="reduced", airframe="T100S", scene_id="A0061_S0057", alt_limit_regime="legacy_fixed")
    assert env_lf.alt_hard_cap_m == 120.0 and env_lf.rel_h_hard_cap_m == 500.0 and env_lf.radar_soft_start_m == 60.0
    env_lf.close()

    # Lane 4 canonical regimes from alt_limit_hypotheses.json
    env_g3 = ze.make_v26_onboard_env(scene_id="A0061_S0057", max_laps=1)
    assert env_g3.alt_limit_regime == "empirical_t100s_2026_gen3"
    assert env_g3.allow_passive_valley_crossing_agl is True and env_g3.passive_valley_agl_cap_m == 220.0
    assert env_g3.radar_soft_start_m == 58.8 and env_g3.rel_h_hard_cap_m == 500.0
    env_g3.close()
    for reg_name in ("legacy_t100_asym60", "regulatory_caac_120m_strict", "caac_agri_30m", "unconstrained_test"):
        e_r = ze.ZhushanSlingEnv(backend="reduced", airframe="T100S", scene_id="A0061_S0057", alt_limit_regime=reg_name)
        assert e_r.alt_limit_regime == reg_name
        e_r.close()
    print("  PASS [Req #3 + Lane 1 hook]: legacy_fixed, empirical_v26_configurable (T100S/T100/T70 + custom override), anti_swing_mode='zv2_active'", flush=True)


def test_5_end_to_end_v26_onboard_vs_oracle_rollout() -> None:
    print("=== TEST 5: End-to-End 1-Lap v2.6_onboard vs v2.6_oracle Rollout on A0061_S0057 ===", flush=True)
    for name, fn in [("v2.6_onboard", ze.make_v26_onboard_env), ("v2.6_oracle", ze.make_v26_oracle_env)]:
        env = fn(scene_id="A0061_S0057", max_laps=1, payload_kg=79.0, bundle_mass_sigma_kg=0.0, seed=42)
        summ = env.run_episode(ze.V5BaselinePolicy(), seed=42, telemetry_hz=2.0)
        env.close()
        assert summ["n_laps_completed"] == 1 and summ["success"] is True, f"{name} failed: {summ['failure_reason']}"
        assert summ["god_view_lookahead"] == (name == "v2.6_oracle")
        assert summ["e107_pad_blend_count"] > 0, f"{name} expected E107 pad blend active"
        print(
            f"  PASS [{name}]: laps={summ['n_laps_completed']} ok={summ['success']} safe={summ['safety_passed']} "
            f"kg={summ['total_payload_kg']:.1f} t={summ['total_flight_s']:.1f}s E={summ['total_energy_Wh']:.1f}Wh "
            f"dSOC={summ['start_soc_pct']-summ['end_soc_pct']:.2f}% min_clr={summ['min_clearance_m']:.2f}m "
            f"min_tip={summ['min_bundle_tip_agl_m']:.2f}m e103_trig={summ['e103_trigger_count']} "
            f"e107_blend={summ['e107_pad_blend_count']} jfilt_supp={summ['radar_jump_events_suppressed']} "
            f"e111_hold={summ['e111_hold_count']} e111_wait_hit={summ['e111_wait_tip_contact_count']}",
            flush=True,
        )


if __name__ == "__main__":
    t0 = time.monotonic()
    test_1_zero_leakage_and_test_2_oracle_sensitivity()
    test_3_e103_e107_req2_e111_behaviors()
    test_4_alt_limit_regimes_and_antiswing_hook()
    test_5_end_to_end_v26_onboard_vs_oracle_rollout()
    print(f"=== ALL V2.6 NO-GODVIEW ACCEPTANCE TESTS PASSED ({time.monotonic() - t0:.1f}s) ===", flush=True)
