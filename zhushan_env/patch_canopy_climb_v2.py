#!/usr/bin/env python3
from pathlib import Path

p = Path("/data/bamboo_mujoco_sim/zhushan_env/env_gym.py")
txt = p.read_text()
if "blend_r = 14.0 if self.canopy_aware_clearance" in txt:
    print("ALREADY_PATCHED")
else:
    old_to = (
        '            elif active_phase in ("TAKEOFF_A", "RECLIMB_A"):\n'
        '                target_z = max(float(self._pad_A_pos[2]), self._ground_z(self._pad_A_pos[0], self._pad_A_pos[1])) + h_out'
    )
    new_to = (
        old_to + "\n"
        "                if self.canopy_aware_clearance:\n"
        "                    _d_ab = self._pad_B_pos[:2] - self._pad_A_pos[:2]\n"
        "                    _n_ab = max(float(np.linalg.norm(_d_ab)), 1e-6)\n"
        "                    _dir_ab = _d_ab / _n_ab\n"
        "                    target_z = max(target_z, self._corridor_altitude(self._pad_A_pos[0], self._pad_A_pos[1], _dir_ab, h_out, self._pad_B_pos))"
    )
    assert old_to in txt, "old_to missing"
    txt = txt.replace(old_to, new_to, 1)

    old_cb = (
        "                blend = float(np.clip(1.0 - (rem_eff - 6.0) / 18.0, 0.0, 1.0)) if rem_eff < 24.0 else 0.0\n"
        "                z_target = (1.0 - blend) * z_corr + blend * z_hover_B\n"
        "                z_gap = max(0.0, z_target - float(uav_pos[2]))\n"
        "                climb_throttle = 1.0 / (1.0 + 0.08 * z_gap) if uav_agl < h_out + 2.0 else 1.0\n"
        "                v_xy_cb = v_cruise * spd_scale * max(0.35, climb_throttle)"
    )
    new_cb = (
        "                blend_r = 14.0 if self.canopy_aware_clearance else 24.0\n"
        "                blend = float(np.clip(1.0 - (rem_eff - 4.0) / max(blend_r - 4.0, 1.0), 0.0, 1.0)) if rem_eff < blend_r else 0.0\n"
        "                z_target = (1.0 - blend) * z_corr + blend * z_hover_B\n"
        "                z_gap = max(0.0, z_target - float(uav_pos[2]))\n"
        "                if self.canopy_aware_clearance and z_gap > 1.2:\n"
        "                    climb_throttle = 1.0 / (1.0 + 0.45 * z_gap)\n"
        "                    v_xy_cb = v_cruise * spd_scale * max(0.12, climb_throttle)\n"
        "                else:\n"
        "                    climb_throttle = 1.0 / (1.0 + 0.08 * z_gap) if uav_agl < h_out + 2.0 else 1.0\n"
        "                    v_xy_cb = v_cruise * spd_scale * max(0.35, climb_throttle)"
    )
    assert old_cb in txt, "old_cb missing"
    txt = txt.replace(old_cb, new_cb, 1)

    old_lo = (
        "                z_lift = max(\n"
        "                    bundle_ground_z + float(self._config.sling_length_m) + 6.5,\n"
        "                    uav_ground_z + h_in + 1.5,\n"
        "                )"
    )
    new_lo = (
        old_lo + "\n"
        "                if self.canopy_aware_clearance:\n"
        "                    _d_ba = self._pad_A_pos[:2] - self._ref_pos[:2]\n"
        "                    _n_ba = max(float(np.linalg.norm(_d_ba)), 1e-6)\n"
        "                    _dir_ba = _d_ba / _n_ba\n"
        "                    z_lift = max(z_lift, self._corridor_altitude(self._ref_pos[0], self._ref_pos[1], _dir_ba, h_in, self._pad_A_pos))"
    )
    assert old_lo in txt, "old_lo missing"
    txt = txt.replace(old_lo, new_lo, 1)

    old_lo_cond = "                if bundle_agl >= 5.0 and uav_agl >= h_in - 0.5:"
    new_lo_cond = "                if bundle_agl >= 5.0 and uav_agl >= h_in - 0.5 and (not self.canopy_aware_clearance or uav_pos[2] >= z_lift - 1.5):"
    assert old_lo_cond in txt, "old_lo_cond missing"
    txt = txt.replace(old_lo_cond, new_lo_cond, 1)

    old_ca = (
        "                z_uav_guard = self._ground_z(uav_pos[0], uav_pos[1]) + h_in\n"
        "                z_bundle_guard = bundle_ground_z + float(self._config.sling_length_m) + 6.5\n"
        "                wp_z_floor = self._extract_waypoint_z_floor(self._ref_pos[:2])\n"
        "                z_target = self._corridor_altitude(\n"
        "                    self._ref_pos[0],\n"
        "                    self._ref_pos[1],\n"
        "                    dir_xy,\n"
        "                    h_in,\n"
        "                    self._pad_A_pos,\n"
        "                    extra_guard=max(z_uav_guard, z_bundle_guard, wp_z_floor),\n"
        "                )\n"
        "                z_gap = max(0.0, z_target - float(uav_pos[2]))\n"
        "                climb_throttle = 1.0 / (1.0 + 0.08 * z_gap) if uav_agl < h_in + 2.0 else 1.0\n"
        "                v_xy_ca = v_cruise * spd_scale * max(0.35, climb_throttle)"
    )
    new_ca = (
        "                chm_u = self._effective_canopy_h(uav_pos[0], uav_pos[1]) if self.canopy_aware_clearance else 0.0\n"
        "                chm_b = self._effective_canopy_h(bundle_pos[0], bundle_pos[1]) if self.canopy_aware_clearance else 0.0\n"
        "                z_uav_guard = self._ground_z(uav_pos[0], uav_pos[1]) + h_in + chm_u\n"
        "                z_bundle_guard = bundle_ground_z + float(self._config.sling_length_m) + 6.5 + chm_b\n"
        "                wp_z_floor = self._extract_waypoint_z_floor(self._ref_pos[:2])\n"
        "                z_target = self._corridor_altitude(\n"
        "                    self._ref_pos[0],\n"
        "                    self._ref_pos[1],\n"
        "                    dir_xy,\n"
        "                    h_in,\n"
        "                    self._pad_A_pos,\n"
        "                    extra_guard=max(z_uav_guard, z_bundle_guard, wp_z_floor),\n"
        "                )\n"
        "                z_gap = max(0.0, z_target - float(uav_pos[2]))\n"
        "                if self.canopy_aware_clearance and z_gap > 1.2:\n"
        "                    climb_throttle = 1.0 / (1.0 + 0.45 * z_gap)\n"
        "                    v_xy_ca = v_cruise * spd_scale * max(0.12, climb_throttle)\n"
        "                else:\n"
        "                    climb_throttle = 1.0 / (1.0 + 0.08 * z_gap) if uav_agl < h_in + 2.0 else 1.0\n"
        "                    v_xy_ca = v_cruise * spd_scale * max(0.35, climb_throttle)"
    )
    assert old_ca in txt, "old_ca missing"
    txt = txt.replace(old_ca, new_ca, 1)
    p.write_text(txt)
    print("CANOPY_CLIMB_V2_PATCHED_OK")
