"""V5.0 Airframe Specifications, MJCF Patcher, and Nonlinear LiPo Propulsion Model."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import mujoco
import numpy as np

from contracts.schema import CONSTANTS, MJCF_NAMES, SimConfig
from src.physics.propulsion_battery import PropulsionBatteryModel
from src.physics.uav_builder import build_world_mjcf

WH_PER_PP_HIGH = 20.4
WH_PER_PP_LOW = 18.0
SOC_KNEE_PCT = 55.0
REF_NOMINAL_KWH = 2.1525

V5_AIRFRAMES: Dict[str, Dict[str, Any]] = {
    "T100S": {
        "empty_kg": 54.9,
        "cap_kg": 93.4,
        "nominal_kwh": 2.1525,
        "v_cruise": 12.5,
        "v_up": 4.0,
        "v_dn": 4.0,
        "p_hover_kw": 10.6,
        "scale_xyz": 1.02,
        "body_rgba": "0.16 0.20 0.24 1",
        "accent_rgba": "0.95 0.55 0.10 1",
        "rotor_rgba": "0.12 0.14 0.17 0.26",
        "k_eff": 1.00,
    },
    "T100": {
        "empty_kg": 64.9,
        "cap_kg": 83.4,
        "nominal_kwh": 2.1525,
        "v_cruise": 11.0,
        "v_up": 4.0,
        "v_dn": 4.0,
        "p_hover_kw": 12.4,
        "scale_xyz": 1.00,
        "body_rgba": "0.18 0.20 0.22 1",
        "accent_rgba": "0.15 0.68 0.92 1",
        "rotor_rgba": "0.12 0.14 0.17 0.26",
        "k_eff": 1.00,
    },
    "T70": {
        "empty_kg": 48.0,
        "cap_kg": 65.0,
        "nominal_kwh": 1.5400,
        "v_cruise": 10.0,
        "v_up": 3.8,
        "v_dn": 3.8,
        "p_hover_kw": 9.0,
        "scale_xyz": 0.86,
        "body_rgba": "0.22 0.24 0.26 1",
        "accent_rgba": "0.20 0.80 0.50 1",
        "rotor_rgba": "0.12 0.14 0.17 0.26",
        "k_eff": 1.00,
    },
    "Future120": {
        "empty_kg": 72.0,
        "cap_kg": 120.0,
        "nominal_kwh": 2.8000,
        "v_cruise": 13.0,
        "v_up": 4.0,
        "v_dn": 4.0,
        "p_hover_kw": 13.5,
        "scale_xyz": 1.18,
        "body_rgba": "0.12 0.16 0.22 1",
        "accent_rgba": "0.96 0.78 0.12 1",
        "rotor_rgba": "0.12 0.14 0.17 0.26",
        "k_eff": 1.00,
    },
}

# 281-log calibrated action profiles (aligned with v4/logstudy/v45/action_profile_defaults.json)
V5_ACTION_PROFILES: Dict[str, Dict[str, float]] = {
    "T100S": {
        "arming_s": 8.1,
        "v_cruise_max": 13.7,
        "v_up_max": 4.0,
        "v_dn_max": 4.0,
        "h_out_margin_m": 22.0,
        "h_in_margin_m": 26.5,
        "h_pick_margin_m": 12.5,
        "hook_first_s": 19.5,
        "hook_repeat_s": 16.5,
        "release_s": 8.8,
        "land_s": 12.0,
    },
    "T100": {
        "arming_s": 8.45,
        "v_cruise_max": 13.3,
        "v_up_max": 4.0,
        "v_dn_max": 4.0,
        "h_out_margin_m": 19.5,
        "h_in_margin_m": 23.0,
        "h_pick_margin_m": 10.0,
        "hook_first_s": 15.0,
        "hook_repeat_s": 13.0,
        "release_s": 7.8,
        "land_s": 11.0,
    },
    "T70": {
        "arming_s": 8.1,
        "v_cruise_max": 11.4,
        "v_up_max": 3.8,
        "v_dn_max": 3.8,
        "h_out_margin_m": 19.5,
        "h_in_margin_m": 23.0,
        "h_pick_margin_m": 10.0,
        "hook_first_s": 17.5,
        "hook_repeat_s": 14.5,
        "release_s": 8.2,
        "land_s": 11.0,
    },
    "Future120": {
        "arming_s": 8.1,
        "v_cruise_max": 14.0,
        "v_up_max": 4.0,
        "v_dn_max": 4.0,
        "h_out_margin_m": 23.0,
        "h_in_margin_m": 27.5,
        "h_pick_margin_m": 12.5,
        "hook_first_s": 19.5,
        "hook_repeat_s": 16.5,
        "release_s": 8.8,
        "land_s": 12.0,
    },
}


def get_airframe_spec(airframe_name: str) -> Dict[str, Any]:
    if airframe_name not in V5_AIRFRAMES:
        raise KeyError(f"Unknown V5 airframe {airframe_name!r}; expected one of {list(V5_AIRFRAMES)}")
    return dict(V5_AIRFRAMES[airframe_name])


def v5_wh_to_soc_drop(
    wh: float,
    soc_start_pct: float,
    nominal_kwh: float = REF_NOMINAL_KWH,
    wh_per_pp_high: float = WH_PER_PP_HIGH,
    wh_per_pp_low: float = WH_PER_PP_LOW,
    soc_knee: float = SOC_KNEE_PCT,
) -> float:
    """Exact piecewise-linear LiPo SOC drop (pp) from electrical energy Wh consumed."""
    wh_f = float(max(0.0, wh))
    if wh_f <= 0.0:
        return 0.0
    scale = float(nominal_kwh) / REF_NOMINAL_KWH
    wh_hi = float(wh_per_pp_high) * scale
    wh_lo = float(wh_per_pp_low) * scale
    soc0 = float(soc_start_pct)
    if soc0 > soc_knee:
        max_hi_wh = (soc0 - soc_knee) * wh_hi
        if wh_f <= max_hi_wh:
            return wh_f / wh_hi
        return (soc0 - soc_knee) + (wh_f - max_hi_wh) / wh_lo
    return wh_f / wh_lo


def v5_soc_drop_to_wh(
    pp: float,
    soc_start_pct: float,
    nominal_kwh: float = REF_NOMINAL_KWH,
    wh_per_pp_high: float = WH_PER_PP_HIGH,
    wh_per_pp_low: float = WH_PER_PP_LOW,
    soc_knee: float = SOC_KNEE_PCT,
) -> float:
    """Inverse piecewise-linear mapping from SOC drop (pp) to electrical energy (Wh)."""
    pp_f = float(max(0.0, pp))
    if pp_f <= 0.0:
        return 0.0
    scale = float(nominal_kwh) / REF_NOMINAL_KWH
    wh_hi = float(wh_per_pp_high) * scale
    wh_lo = float(wh_per_pp_low) * scale
    soc0 = float(soc_start_pct)
    soc1 = soc0 - pp_f
    hi_pp = max(0.0, soc0 - max(soc1, soc_knee))
    lo_pp = max(0.0, min(soc0, soc_knee) - soc1)
    return float(hi_pp * wh_hi + lo_pp * wh_lo)


class V5PropulsionBattery(PropulsionBatteryModel):
    """V5 airframe-calibrated coaxial propulsion + nonlinear LiPo SOC model.

    Extends PropulsionBatteryModel with:
      - Airframe-specific empty_kg, scale_xyz rotor disk area, and p_hover_kw alignment
      - Induced-momentum scaling (m_empty + q)^1.5 across T70, T100S, T100, Future120
      - Nonlinear LiPo SOC sag curve (20.4 / 18.0 Wh/pp @ knee=55%, scaled by nominal_kwh/2.1525)
    """

    BASE_A_EFF_M2: float = 4.15
    BASE_K_INDUCED: float = 1.21
    P_PROFILE_BASE_KW: float = 0.72
    P_AVIONICS_KW: float = 0.30

    def __init__(
        self,
        config: SimConfig,
        airframe_name: str = "T100S",
        start_soc_pct: float = 99.0,
        nominal_kwh: Optional[float] = None,
        initial_thrust_N: float = 0.0,
    ) -> None:
        super().__init__(config, initial_thrust_N=initial_thrust_N)
        self.airframe_name = str(airframe_name)
        self.spec = get_airframe_spec(self.airframe_name)
        self.empty_kg = float(self.spec["empty_kg"])
        self.cap_kg = float(self.spec["cap_kg"])
        self.scale_xyz = float(self.spec["scale_xyz"])
        self.p_hover_ref_kw = float(self.spec["p_hover_kw"])
        self.k_eff = float(self.spec.get("k_eff", 1.0))

        self.nominal_kwh = float(nominal_kwh if nominal_kwh is not None else self.spec["nominal_kwh"])
        self.nominal_energy_Wh = self.nominal_kwh * 1000.0
        self.usable_energy_Wh = self.nominal_energy_Wh * 0.90

        # Scale rotor disk area by airframe geometry squared & thrust headroom for Future120
        self.A_EFF_M2 = self.BASE_A_EFF_M2 * (self.scale_xyz ** 2)
        self.K_INDUCED = self.BASE_K_INDUCED * self.k_eff
        self.P_PROFILE_KW = self.P_PROFILE_BASE_KW * (self.scale_xyz ** 1.5)
        self.K_PARASITIC_EMPTY = 0.42e-3 * (self.scale_xyz ** 1.5)
        self.K_PARASITIC_LOADED = 0.56e-3 * (self.scale_xyz ** 1.5)

        max_m = self.empty_kg + self.cap_kg
        self.THRUST_MAX_N = max(3200.0, 2.8 * max_m * float(CONSTANTS["g"]))

        self.start_soc_pct = float(start_soc_pct)
        self.soc_pct = float(start_soc_pct)
        self.soc = self.soc_pct / 100.0

    def reset_battery(self, soc_pct: float = 99.0) -> None:
        """Reset battery energy counters and SOC (e.g. after a battery swap)."""
        self.energy_Wh = 0.0
        self.elapsed_s = 0.0
        self.mean_power_kW = 0.0
        self.laps_per_battery = 0.0
        self.start_soc_pct = float(soc_pct)
        self.soc_pct = float(soc_pct)
        self.soc = self.soc_pct / 100.0

    def step_actuators_and_power(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        thrust_cmd_N: float,
        torque_cmd_Nm: Sequence[float],
        dt: float,
        is_loaded: bool = False,
        is_arming: bool = False,
    ) -> Dict[str, Any]:
        """Advance motor dynamics, write MuJoCo ctrl, and integrate nonlinear LiPo SOC."""
        dt = float(max(dt, 1e-6))
        act_ids, uav_id = self._resolve_ids(model)

        t_cmd = float(np.clip(thrust_cmd_N, self.THRUST_MIN_N, self.THRUST_MAX_N))
        tau_cmd = np.clip(
            np.asarray(torque_cmd_Nm, dtype=np.float64)[:3],
            -self.TORQUE_LIMIT_NM,
            self.TORQUE_LIMIT_NM,
        )

        alpha = 1.0 - math.exp(-dt / self.TAU_MOTOR_S)
        self.thrust_N = float(
            np.clip(self.thrust_N + alpha * (t_cmd - self.thrust_N), self.THRUST_MIN_N, self.THRUST_MAX_N)
        )
        self.torque_Nm = np.clip(
            self.torque_Nm + alpha * (tau_cmd - self.torque_Nm),
            -self.TORQUE_LIMIT_NM,
            self.TORQUE_LIMIT_NM,
        )

        data.ctrl[act_ids[0]] = self.thrust_N
        data.ctrl[act_ids[1]] = float(self.torque_Nm[0])
        data.ctrl[act_ids[2]] = float(self.torque_Nm[1])
        data.ctrl[act_ids[3]] = float(self.torque_Nm[2])

        vel6 = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, uav_id, vel6, 0)
        vel_world = vel6[3:6]

        if is_arming:
            # Ground idle / arming avionics + low-RPM ESC spinup (~0.35 kW)
            self.power_kW = self.P_AVIONICS_KW + 0.05
        else:
            self.power_kW = self.compute_power_kW(self.thrust_N, vel_world, is_loaded=is_loaded)

        delta_wh = self.power_kW * 1000.0 * (dt / 3600.0)
        self.energy_Wh += delta_wh
        self.elapsed_s += dt

        dsoc_pp = v5_wh_to_soc_drop(delta_wh, self.soc_pct, nominal_kwh=self.nominal_kwh)
        self.soc_pct = float(max(0.0, self.soc_pct - dsoc_pp))
        self.soc = self.soc_pct / 100.0
        self.mean_power_kW = float((self.energy_Wh * 3.6) / max(self.elapsed_s, 1e-6))
        self.laps_per_battery = self.estimate_laps_per_battery()

        return {
            "thrust_N": self.thrust_N,
            "torque_Nm": self.torque_Nm.copy(),
            "power_kW": self.power_kW,
            "delta_energy_Wh": delta_wh,
            "energy_Wh": self.energy_Wh,
            "soc": self.soc,
            "soc_pct": self.soc_pct,
            "mean_power_kW": self.mean_power_kW,
            "laps_per_battery": self.laps_per_battery,
        }


def _scale_vec_str(vec_str: str, scale: float) -> str:
    parts = [float(x) * scale for x in vec_str.strip().split()]
    return " ".join(f"{v:.4f}" for v in parts)


def build_v5_world_mjcf(
    terrain_xml: Optional[Union[str, Path]],
    scene_meta: Dict[str, Any],
    airframe_name: str,
    cfg: SimConfig,
    out_xml: Union[str, Path],
    start_attached: bool = False,
    uav_spawn_pos: Optional[Sequence[float]] = None,
) -> str:
    """Build airframe-patched V5 world MJCF with mass, inertia, scale, colors, sling, and haze."""
    spec = get_airframe_spec(airframe_name)
    s = float(spec["scale_xyz"])
    empty_kg = float(spec["empty_kg"])
    cap_kg = float(spec["cap_kg"])

    # Ensure SimConfig reflects airframe mass for baseline world generation
    cfg_patched = SimConfig(**cfg.to_dict())
    cfg_patched.m_uav_kg = empty_kg

    out_path = Path(out_xml).resolve()
    terrain_arg = str(terrain_xml) if terrain_xml is not None else None
    build_world_mjcf(
        terrain_xml_path=terrain_arg,
        scene_meta=scene_meta,
        config=cfg_patched,
        out_xml_path=str(out_path),
        start_attached=start_attached,
        uav_spawn_pos=uav_spawn_pos,
    )

    tree = ET.parse(out_path)
    root = tree.getroot()

    # 1. Patch <visual> for atmospheric haze, skybox & shadow quality
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    map_el = visual.find("map")
    if map_el is None:
        map_el = ET.SubElement(visual, "map")
    map_el.set("fogstart", "220")
    map_el.set("fogend", "920")
    map_el.set("znear", "0.001")
    map_el.set("zfar", "50.0")
    rgba_el = visual.find("rgba")
    if rgba_el is None:
        rgba_el = ET.SubElement(visual, "rgba")
    rgba_el.set("haze", "0.74 0.82 0.90 1")
    qual_el = visual.find("quality")
    if qual_el is None:
        qual_el = ET.SubElement(visual, "quality")
    qual_el.set("shadowsize", "4096")

    # 2. Patch <asset> mesh scale & materials
    asset = root.find("asset")
    if asset is not None:
        for mesh_el in asset.findall("mesh"):
            if mesh_el.get("name") == "t100_airframe_mesh":
                mesh_el.set("scale", f"{s:.4f} {s:.4f} {s:.4f}")
        for tex_el in asset.findall("texture"):
            if tex_el.get("type") == "skybox":
                tex_el.set("rgb1", "0.46 0.66 0.88")
                tex_el.set("rgb2", "0.82 0.89 0.95")
        for mat_el in asset.findall("material"):
            mname = mat_el.get("name")
            if mname == "uav_carbon_mat":
                mat_el.set("rgba", str(spec["body_rgba"]))
                mat_el.set("specular", "0.40")
                mat_el.set("shininess", "0.45")
            elif mname == "rotor_disc_mat":
                mat_el.set("rgba", str(spec["rotor_rgba"]))
            elif mname == "sling_rope_mat":
                mat_el.set("rgba", "0.94 0.74 0.16 1.0")
                mat_el.set("roughness", "0.50")
            elif mname == "bamboo_culm_mat":
                mat_el.set("rgba", "0.52 0.60 0.25 1.0")
                mat_el.set("roughness", "0.60")
        ET.SubElement(
            asset,
            "material",
            {
                "name": "uav_accent_mat",
                "rgba": str(spec["accent_rgba"]),
                "specular": "0.55",
                "shininess": "0.6",
            },
        )
        ET.SubElement(
            asset,
            "material",
            {
                "name": "bundle_strap_mat",
                "rgba": "0.24 0.17 0.10 1.0",
                "roughness": "0.75",
            },
        )

    # 3. Patch UAV body inertia, geometry scale, accent stripes, and sling ball armature
    world = root.find("worldbody")
    if world is not None:
        uav_body = next((b for b in world.findall("body") if b.get("name") == MJCF_NAMES["uav_body"]), None)
        if uav_body is not None:
            # Adjust spawn Z slightly if scaled bigger than 1.0 so skids clear pad cleanly
            if uav_spawn_pos is None and not start_attached and s != 1.0:
                p_vals = [float(x) for x in uav_body.get("pos", "0 0 0").split()]
                if len(p_vals) == 3:
                    p_vals[2] += 0.44 * (s - 1.0)
                    uav_body.set("pos", " ".join(f"{v:.6f}" for v in p_vals))

            inertial = uav_body.find("inertial")
            if inertial is not None:
                inertial.set("mass", f"{empty_kg:.4f}")
                m_ratio = empty_kg / 64.9
                ixy = 16.5 * m_ratio * (s ** 2)
                iz = 29.0 * m_ratio * (s ** 2)
                inertial.set("diaginertia", f"{ixy:.4f} {ixy:.4f} {iz:.4f}")

            for site_el in uav_body.findall("site"):
                if site_el.get("name") == MJCF_NAMES["hook_top"]:
                    site_el.set("pos", _scale_vec_str(site_el.get("pos", "0 0 -0.35"), s))

            for geom_el in uav_body.findall("geom"):
                gname = geom_el.get("name", "")
                if gname in ("skid_left", "skid_right"):
                    geom_el.set("fromto", _scale_vec_str(geom_el.get("fromto", "0 0 0 0 0 0"), s))
                    geom_el.set("size", f"{0.022 * s:.4f}")
                elif gname.startswith("rotor_disc_"):
                    geom_el.set("pos", _scale_vec_str(geom_el.get("pos", "0 0 0"), s))
                    geom_el.set("size", f"{0.52 * s:.4f} {0.006 * s:.4f}")

            # Add airframe-specific accent stripes & upper battery housing
            ET.SubElement(
                uav_body,
                "geom",
                {
                    "name": "uav_battery_housing",
                    "type": "box",
                    "size": f"{0.20 * s:.4f} {0.16 * s:.4f} {0.09 * s:.4f}",
                    "pos": f"{-0.06 * s:.4f} 0 {0.14 * s:.4f}",
                    "material": "uav_carbon_mat",
                    "contype": "0",
                    "conaffinity": "0",
                },
            )
            ET.SubElement(
                uav_body,
                "geom",
                {
                    "name": "uav_accent_canopy_bar",
                    "type": "box",
                    "size": f"{0.24 * s:.4f} {0.045 * s:.4f} {0.025 * s:.4f}",
                    "pos": f"{0.18 * s:.4f} 0 {0.13 * s:.4f}",
                    "material": "uav_accent_mat",
                    "contype": "0",
                    "conaffinity": "0",
                },
            )
            for idx, (ax, ay) in enumerate(((0.42, 0.42), (0.42, -0.42), (-0.42, -0.42), (-0.42, 0.42))):
                ET.SubElement(
                    uav_body,
                    "geom",
                    {
                        "name": f"uav_accent_arm_{idx}",
                        "type": "capsule",
                        "fromto": f"{0.22 * ax * s:.4f} {0.22 * ay * s:.4f} {0.05 * s:.4f} {0.95 * ax * s:.4f} {0.95 * ay * s:.4f} {0.16 * s:.4f}",
                        "size": f"{0.026 * s:.4f}",
                        "material": "uav_accent_mat",
                        "contype": "0",
                        "conaffinity": "0",
                    },
                )

            # Scale initial attachment offset of sling_seg_0 cleanly to match hook_top
            seg0 = next(
                (b for b in uav_body.findall("body") if b.get("name") == f"{MJCF_NAMES['sling_prefix']}0"),
                None,
            )
            if seg0 is not None:
                seg0.set("pos", _scale_vec_str(seg0.get("pos", "0 0 -0.35"), s))

        # Add armature="0.004" to all sling ball joints (V4 continuous contact stability fix)
        for jnt in world.iter("joint"):
            if jnt.get("name", "").startswith(MJCF_NAMES["sling_joint_prefix"]):
                jnt.set("armature", "0.004")

        # Add realistic rope lashing straps around bamboo bundle
        bundle_body = next((b for b in world.findall("body") if b.get("name") == MJCF_NAMES["payload_body"]), None)
        if bundle_body is not None:
            for b_idx, bx in enumerate((-1.05, 0.0, 1.05)):
                ET.SubElement(
                    bundle_body,
                    "geom",
                    {
                        "name": f"bundle_lashing_{b_idx}",
                        "type": "cylinder",
                        "pos": f"{bx:.2f} 0 0",
                        "euler": "0 90 0",
                        "size": "0.268 0.045",
                        "material": "bundle_strap_mat",
                        "contype": "0",
                        "conaffinity": "0",
                    },
                )

    # 4. Scale act_fz thrust actuator range for Future120 (up to 192 kg total)
    fmax = max(3200.0, 2.8 * (empty_kg + cap_kg) * float(CONSTANTS["g"]))
    act_el = root.find("actuator")
    if act_el is not None:
        for gen in act_el.findall("general"):
            if gen.get("name") == "act_fz":
                gen.set("ctrlrange", f"0 {fmax:.1f}")

    ET.indent(root, space="  ")
    out_path.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True))
    return str(out_path)
