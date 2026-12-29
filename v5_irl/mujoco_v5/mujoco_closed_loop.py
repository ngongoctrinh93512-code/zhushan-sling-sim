"""V5.0 Multi-Lap Closed-Loop MuJoCo Simulation & 4-Airframe Physics Grid."""

from __future__ import annotations

import csv
import json
import math
import os
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import mujoco
import numpy as np
import pandas as pd

from contracts.schema import CONSTANTS, MJCF_NAMES, SimConfig
from src.control.antiswing import AntiSwingController
from src.control.mission_fsm import _PolylineTracker, _RayTerrainQuery
from src.control.se3_controller import SE3Controller, compute_safe_altitude, quat_wxyz_to_rotmat
from src.physics.aerodynamics_wind import WindField, apply_aerodynamics
from src.terrain.elevation import TerrainQuery
from src.terrain.fabdem_builder import build_scene_from_endpoints
from src.terrain.scene_io import generate_shaded_relief_texture, write_scene_bundle

from .airframes_v5 import (
    V5_ACTION_PROFILES,
    V5_AIRFRAMES,
    V5PropulsionBattery,
    build_v5_world_mjcf,
    get_airframe_spec,
    v5_wh_to_soc_drop,
)
from .scene_v5_builder import DEFAULT_V5_SCENE_DIR

V5_ROOT = Path("/data/bamboo_mujoco_sim/v5_irl")
DEFAULT_PARQUET_PATH = Path("/data/bamboo_mujoco_sim/inputs/zhushan_v2/02_竹山架次.parquet")
DEFAULT_GRID_CSV = V5_ROOT / "mujoco_physics_grid.csv"
DEFAULT_SCENES_CACHE = V5_ROOT / "scenes"

C_BAT_YUAN = 10.66
C_FUEL_YUAN = 8.00
C_SWAP_YUAN = C_BAT_YUAN + C_FUEL_YUAN  # 18.66 RMB
TAU_SWAP_S = 90.0


def _default_policy_fn(
    soc_pct: float,
    lap_idx: int,
    lap_stats: Dict[str, Any],
    max_laps: int = 6,
) -> Dict[str, Any]:
    """Realistic Rust-style fallback policy when caller supplies policy_fn=None."""
    v_swap = 30.8
    v_cont = 16.0 + 0.56 * soc_pct - 18.5 * math.log1p(math.exp(np.clip((28.0 - soc_pct) / 5.5, -20.0, 20.0)))
    p_cont = 1.0 / (1.0 + math.exp(-np.clip((v_cont - v_swap) / 2.4, -20.0, 20.0)))
    # Also ensure sufficient battery margin for one more lap (~lap_soc_drop_pp + 5% reserve)
    est_drop = float(lap_stats.get("lap_soc_drop_pp", 19.0))
    can_fly = (soc_pct - est_drop) >= 5.0 and soc_pct > 26.0 and lap_idx < max_laps
    action = "continue" if can_fly else "swap"
    return {
        "action": action,
        "v_cont": float(v_cont),
        "v_swap": float(v_swap),
        "p_cont": float(p_cont),
    }


def _estimate_lap_profit_yuan(
    payload_kg: float,
    lap_time_s: float,
    lap_energy_wh: float,
    piece_rate_yuan_t: float = 350.0,
    w_time_yuan_h: float = 45.0,
    c_elec_yuan_kwh: float = 1.0,
    c_crew_yuan_t: float = 15.0,
) -> float:
    tons = float(payload_kg) / 1000.0
    rev = piece_rate_yuan_t * tons
    cost_time = w_time_yuan_h * (lap_time_s / 3600.0)
    cost_elec = c_elec_yuan_kwh * (lap_energy_wh / 1000.0)
    cost_crew = c_crew_yuan_t * tons
    return float(rev - cost_time - cost_elec - cost_crew)


class _FastTerrainQuery:
    """Pure-Python scalar bilinear wrapper over TerrainQuery (~30x faster than np.broadcast_arrays)."""

    def __init__(self, tq: TerrainQuery) -> None:
        self._tq = tq
        self.z_grid = tq.z_grid
        self._dz_dx = tq._dz_dx
        self._dz_dy = tq._dz_dy
        self.x_min = float(tq.x_min)
        self.y_min = float(tq.y_min)
        self.dx = float(tq.dx)
        self.dy = float(tq.dy)
        self.nx_m1 = float(tq.nx - 1)
        self.ny_m1 = float(tq.ny - 1)
        self.nx_m2 = int(tq.nx - 2)
        self.ny_m2 = int(tq.ny - 2)
        self.pad_A = tq.pad_A
        self.pad_B = tq.pad_B
        self.has_canopy_height = bool(getattr(tq, "has_canopy_height", False))
        self.chm_grid = getattr(tq, "chm_grid", None)
        self.chm_dx = float(getattr(tq, "chm_dx", tq.dx))
        self.chm_dy = float(getattr(tq, "chm_dy", tq.dy))
        self.chm_nx_m1 = float(getattr(tq, "chm_nx", tq.nx) - 1)
        self.chm_ny_m1 = float(getattr(tq, "chm_ny", tq.ny) - 1)
        self.chm_nx_m2 = int(getattr(tq, "chm_nx", tq.nx) - 2)
        self.chm_ny_m2 = int(getattr(tq, "chm_ny", tq.ny) - 2)
        self.cop30_z_grid = getattr(tq, "cop30_z_grid", None)
        self.radar_offset_3m = getattr(tq, "radar_offset_3m", None)
        self.radar_weight_3m = getattr(tq, "radar_weight_3m", None)
        self.radar_offset_dx = float(getattr(tq, "radar_offset_dx", self.dx))
        self.radar_offset_dy = float(getattr(tq, "radar_offset_dy", self.dy))
        self.radar_weight_dx = float(getattr(tq, "radar_weight_dx", self.dx))
        self.radar_weight_dy = float(getattr(tq, "radar_weight_dy", self.dy))
        self._slope_deg_grid = getattr(tq, "_slope_deg_grid", None)

    def _sample(self, field: np.ndarray, x: float, y: float) -> float:
        fx = (x - self.x_min) / self.dx
        if fx < 0.0:
            fx = 0.0
        elif fx > self.nx_m1:
            fx = self.nx_m1
        fy = (y - self.y_min) / self.dy
        if fy < 0.0:
            fy = 0.0
        elif fy > self.ny_m1:
            fy = self.ny_m1
        ix = int(fx)
        if ix > self.nx_m2:
            ix = self.nx_m2
        iy = int(fy)
        if iy > self.ny_m2:
            iy = self.ny_m2
        tx = fx - ix
        ty = fy - iy
        omt_x = 1.0 - tx
        omt_y = 1.0 - ty
        return float(
            omt_x * omt_y * field[iy, ix]
            + tx * omt_y * field[iy, ix + 1]
            + omt_x * ty * field[iy + 1, ix]
            + tx * ty * field[iy + 1, ix + 1]
        )

    def get_elevation(self, x: float, y: float) -> float:
        return self._sample(self.z_grid, float(x), float(y))

    def get_canopy_height(self, x: float, y: float) -> float:
        if not self.has_canopy_height or self.chm_grid is None:
            return 0.0
        fx = (float(x) - self.x_min) / self.chm_dx
        if fx < 0.0:
            fx = 0.0
        elif fx > self.chm_nx_m1:
            fx = self.chm_nx_m1
        fy = (float(y) - self.y_min) / self.chm_dy
        if fy < 0.0:
            fy = 0.0
        elif fy > self.chm_ny_m1:
            fy = self.chm_ny_m1
        ix = int(fx)
        if ix > self.chm_nx_m2:
            ix = self.chm_nx_m2
        iy = int(fy)
        if iy > self.chm_ny_m2:
            iy = self.chm_ny_m2
        tx = fx - ix
        ty = fy - iy
        omt_x = 1.0 - tx
        omt_y = 1.0 - ty
        g = self.chm_grid
        return float(
            omt_x * omt_y * g[iy, ix]
            + tx * omt_y * g[iy, ix + 1]
            + omt_x * ty * g[iy + 1, ix]
            + tx * ty * g[iy + 1, ix + 1]
        )

    def get_canopy_top_elevation(self, x: float, y: float) -> float:
        return self.get_elevation(x, y) + self.get_canopy_height(x, y)

    def get_gradient(self, x: float, y: float) -> Tuple[float, float]:
        xf, yf = float(x), float(y)
        return self._sample(self._dz_dx, xf, yf), self._sample(self._dz_dy, xf, yf)

    def get_slope_deg(self, x: float, y: float) -> float:
        gx, gy = self.get_gradient(x, y)
        return math.degrees(math.atan(math.hypot(gx, gy)))

    @staticmethod
    def _sample_grid_scalar(
        field: np.ndarray, x: float, y: float, x_min: float, y_min: float, dx: float, dy: float
    ) -> float:
        ny, nx = field.shape
        fx = (x - x_min) / dx
        if fx < 0.0:
            fx = 0.0
        elif fx > float(nx - 1):
            fx = float(nx - 1)
        fy = (y - y_min) / dy
        if fy < 0.0:
            fy = 0.0
        elif fy > float(ny - 1):
            fy = float(ny - 1)
        ix = int(fx)
        if ix > nx - 2:
            ix = nx - 2
        iy = int(fy)
        if iy > ny - 2:
            iy = ny - 2
        tx = fx - ix
        ty = fy - iy
        omt_x = 1.0 - tx
        omt_y = 1.0 - ty
        return float(
            omt_x * omt_y * field[iy, ix]
            + tx * omt_y * field[iy, ix + 1]
            + omt_x * ty * field[iy + 1, ix]
            + tx * ty * field[iy + 1, ix + 1]
        )

    @property
    def has_cop30_ground(self) -> bool:
        return bool(getattr(self._tq, "has_cop30_ground", self.cop30_z_grid is not None))

    @property
    def has_empirical_radar_surface(self) -> bool:
        return bool(
            getattr(self._tq, "has_empirical_radar_surface", self.radar_offset_3m is not None)
        )

    @property
    def radar_surface_meta(self) -> Dict[str, Any]:
        return getattr(self._tq, "radar_surface_meta", {})

    def get_elevation_cop30(self, x: Any, y: Any) -> Any:
        if self.cop30_z_grid is not None:
            if np.ndim(x) == 0 and np.ndim(y) == 0:
                return self._sample(self.cop30_z_grid, float(x), float(y))
            return self._tq.get_elevation_cop30(x, y)
        if np.ndim(x) == 0 and np.ndim(y) == 0:
            return self.get_elevation(float(x), float(y))
        return self._tq.get_elevation_cop30(x, y)

    def get_radar_surface_offset(self, x: Any, y: Any) -> Any:
        if self.radar_offset_3m is not None:
            if np.ndim(x) == 0 and np.ndim(y) == 0:
                return self._sample_grid_scalar(
                    self.radar_offset_3m, float(x), float(y), self.x_min, self.y_min, self.radar_offset_dx, self.radar_offset_dy
                )
            return self._tq.get_radar_surface_offset(x, y)
        if np.ndim(x) == 0 and np.ndim(y) == 0:
            return 0.0
        return self._tq.get_radar_surface_offset(x, y)

    def get_radar_surface_weight(self, x: Any, y: Any) -> Any:
        if self.radar_weight_3m is not None:
            if np.ndim(x) == 0 and np.ndim(y) == 0:
                return self._sample_grid_scalar(
                    self.radar_weight_3m, float(x), float(y), self.x_min, self.y_min, self.radar_weight_dx, self.radar_weight_dy
                )
            return self._tq.get_radar_surface_weight(x, y)
        if np.ndim(x) == 0 and np.ndim(y) == 0:
            return 0.0
        return self._tq.get_radar_surface_weight(x, y)

    def get_radar_surface_elevation(self, x: Any, y: Any) -> Any:
        if np.ndim(x) == 0 and np.ndim(y) == 0:
            return self.get_elevation(float(x), float(y)) + float(self.get_radar_surface_offset(float(x), float(y)))
        return self._tq.get_radar_surface_elevation(x, y)

    def get_terrain_slope_deg(self, x: Any, y: Any) -> Any:
        if self._slope_deg_grid is not None and np.ndim(x) == 0 and np.ndim(y) == 0:
            return self._sample(self._slope_deg_grid, float(x), float(y))
        if np.ndim(x) == 0 and np.ndim(y) == 0 and self._slope_deg_grid is None:
            return self.get_slope_deg(float(x), float(y))
        return self._tq.get_terrain_slope_deg(x, y)


class V5MissionRunner:
    """Closed-loop 3D multi-lap MuJoCo mission runner calibrated to V5 airframes & 281 logs."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        scene_meta: Dict[str, Any],
        config: SimConfig,
        airframe_name: str,
        propulsion: V5PropulsionBattery,
        terrain_query: Optional[TerrainQuery] = None,
        wind_field: Optional[WindField] = None,
        action_profile: Optional[Dict[str, float]] = None,
    ) -> None:
        self.model = model
        self.data = data
        self.scene_meta = scene_meta
        self.config = config
        self.airframe_name = str(airframe_name)
        self.spec = get_airframe_spec(self.airframe_name)
        self.propulsion = propulsion
        self.wind_field = wind_field

        ap = dict(V5_ACTION_PROFILES[self.airframe_name])
        if action_profile:
            ap.update(action_profile)
        self.ap = ap

        mujoco.mj_forward(self.model, self.data)

        self.uav_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, MJCF_NAMES["uav_body"])
        self.hook_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, MJCF_NAMES["hook_body"])
        self.bundle_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, MJCF_NAMES["payload_body"])
        self.seg0_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{MJCF_NAMES['sling_prefix']}0")

        self.uav_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, MJCF_NAMES["uav_joint"])
        self.uav_qpos_adr = int(model.jnt_qposadr[self.uav_jnt_id])
        self.uav_dof_adr = int(model.jnt_dofadr[self.uav_jnt_id])

        self.bundle_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, MJCF_NAMES["payload_joint"])
        self.bundle_qpos_adr = int(model.jnt_qposadr[self.bundle_jnt_id])
        self.bundle_dof_adr = int(model.jnt_dofadr[self.bundle_jnt_id])

        self.pad_A_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, MJCF_NAMES["site_A"])
        self.pad_B_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, MJCF_NAMES["site_B"])
        self.hook_top_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, MJCF_NAMES["hook_top"])
        self.hook_tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, MJCF_NAMES["hook_site"])
        self.bundle_attach_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, MJCF_NAMES["payload_attach"])

        self.hook_weld_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, MJCF_NAMES["hook_weld"])
        self.ground_rest_weld_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "ground_rest_weld")
        self.terrain_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, MJCF_NAMES["terrain_geom"])

        if terrain_query is not None:
            self.terrain_query = _FastTerrainQuery(terrain_query) if isinstance(terrain_query, TerrainQuery) else terrain_query
        else:
            self.terrain_query = _RayTerrainQuery(self.model, self.data, self.terrain_geom_id)

        self.pad_A_pos = self.data.site_xpos[self.pad_A_id].copy() if self.pad_A_id >= 0 else np.zeros(3)
        self.pad_B_pos = (
            self.data.site_xpos[self.pad_B_id].copy()
            if self.pad_B_id >= 0
            else np.array([250.0, 0.0, 0.0])
        )

        self.m_unloaded_kg = (
            float(model.body_subtreemass[self.uav_body_id]) if self.uav_body_id >= 0 else float(config.m_uav_kg)
        )
        self.m_payload_kg = (
            float(model.body_mass[self.bundle_body_id]) if self.bundle_body_id >= 0 else float(config.m_payload_kg)
        )
        self.m_loaded_kg = self.m_unloaded_kg + self.m_payload_kg

        self.se3 = SE3Controller(config)
        max_tot = self.m_loaded_kg + 15.0
        self.se3.max_thrust_N = 2.8 * max_tot * float(CONSTANTS["g"])
        if self.uav_body_id >= 0:
            self.se3.set_inertia(model.body_inertia[self.uav_body_id])
        self.antiswing = AntiSwingController(config)

        self._obj_vel6 = np.zeros(6, dtype=np.float64)
        self._uav_spawn_qpos = self.data.qpos[self.uav_qpos_adr : self.uav_qpos_adr + 7].copy()

    def _get_uav_state(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        qpos = self.data.qpos[self.uav_qpos_adr : self.uav_qpos_adr + 7]
        qvel = self.data.qvel[self.uav_dof_adr : self.uav_dof_adr + 6]
        return qpos[:3].copy(), qpos[3:7].copy(), qvel[:3].copy(), qvel[3:6].copy()

    def _get_site_pos_vel(self, site_id: int, fallback_body_id: int) -> Tuple[np.ndarray, np.ndarray]:
        if site_id >= 0:
            pos = self.data.site_xpos[site_id].copy()
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, site_id, self._obj_vel6, 0)
            vel = self._obj_vel6[3:6].copy()
            return pos, vel
        pos = self.data.xpos[fallback_body_id].copy()
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, fallback_body_id, self._obj_vel6, 0)
        return pos, self._obj_vel6[3:6].copy()

    def _get_body_pos_vel(self, body_id: int) -> Tuple[np.ndarray, np.ndarray]:
        pos = self.data.xpos[body_id].copy()
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, body_id, self._obj_vel6, 0)
        return pos, self._obj_vel6[3:6].copy()

    def _ground_z(self, x: float, y: float) -> float:
        return float(self.terrain_query.get_elevation(float(x), float(y)))

    def _corridor_altitude(
        self,
        x: float,
        y: float,
        dir_xy: np.ndarray,
        clearance_m: float,
        target_pad: np.ndarray,
        extra_guard: float = 0.0,
    ) -> float:
        z_max = compute_safe_altitude(x, y, self.terrain_query, clearance_m)
        remaining = float(np.hypot(target_pad[0] - x, target_pad[1] - y))
        for look_m in (5.0, 10.0, 18.0, 28.0, 42.0, 58.0):
            lm = min(look_m, remaining)
            lx = x + lm * float(dir_xy[0])
            ly = y + lm * float(dir_xy[1])
            z_max = max(z_max, compute_safe_altitude(lx, ly, self.terrain_query, clearance_m))
        return max(z_max, float(extra_guard))

    def _stage_next_bundle(self) -> None:
        """Reset detached bamboo bundle cleanly back to Pad B for the next lap."""
        if self.hook_weld_id >= 0 and self.data.eq_active[self.hook_weld_id]:
            raise RuntimeError("Cannot restage cargo while hook_weld is active")
        q = slice(self.bundle_qpos_adr, self.bundle_qpos_adr + 7)
        v = slice(self.bundle_dof_adr, self.bundle_dof_adr + 6)
        self.data.qpos[q] = self.model.qpos0[q]
        self.data.qvel[v] = 0.0
        self.data.qacc_warmstart[v] = 0.0
        self.data.xfrc_applied[self.bundle_body_id] = 0.0
        if self.ground_rest_weld_id >= 0:
            self.data.eq_active[self.ground_rest_weld_id] = 1
        mujoco.mj_forward(self.model, self.data)

    def _compute_tension_N(self) -> float:
        mujoco.mj_rnePostConstraint(self.model, self.data)
        if self.seg0_body_id >= 0:
            return float(np.linalg.norm(self.data.cfrc_int[self.seg0_body_id, 3:6]))
        if self.hook_body_id >= 0:
            return float(np.linalg.norm(self.data.cfrc_int[self.hook_body_id, 3:6]))
        return 0.0

    @staticmethod
    def _advance_pos_vel(
        pos: np.ndarray,
        vel: np.ndarray,
        target_pos: np.ndarray,
        max_speed_xy: float,
        max_accel_xy: float,
        max_decel_xy: float,
        vz_min: float,
        vz_max: float,
        az_max: float,
        dt: float,
        rem_path_m: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        new_pos = pos.copy()
        new_vel = vel.copy()
        acc = np.zeros(3, dtype=np.float64)

        d_xy = target_pos[:2] - pos[:2]
        dist_xy = float(np.hypot(d_xy[0], d_xy[1]))
        stop_dist = dist_xy if rem_path_m is None else max(float(rem_path_m), 0.0)
        if dist_xy > 1e-4:
            u_xy = d_xy / dist_xy
            v_stop = math.sqrt(2.0 * max_decel_xy * stop_dist)
            v_des_mag = min(max_speed_xy, v_stop)
            if stop_dist < 0.3 and dist_xy < 0.3:
                v_des_mag = min(v_des_mag, 2.0 * dist_xy)
            v_des_xy = v_des_mag * u_xy
        else:
            v_des_xy = np.zeros(2, dtype=np.float64)

        dv_xy = v_des_xy - vel[:2]
        dv_norm = float(np.hypot(dv_xy[0], dv_xy[1]))
        max_dv = max_accel_xy * dt
        if dv_norm > max_dv and dv_norm > 1e-9:
            dv_xy *= max_dv / dv_norm
        new_vel[:2] = vel[:2] + dv_xy
        acc[:2] = dv_xy / max(dt, 1e-6)
        new_pos[:2] = pos[:2] + 0.5 * (vel[:2] + new_vel[:2]) * dt
        if dist_xy < 0.03 and float(np.hypot(new_vel[0], new_vel[1])) < 0.05:
            new_pos[:2] = target_pos[:2]
            new_vel[:2] = 0.0
            acc[:2] = 0.0

        dz = float(target_pos[2] - pos[2])
        vz_stop = math.copysign(math.sqrt(2.0 * az_max * abs(dz)), dz) if abs(dz) > 1e-4 else 0.0
        if abs(dz) < 0.25:
            vz_stop = float(np.clip(2.2 * dz, vz_min, vz_max))
        vz_des = float(np.clip(vz_stop, vz_min, vz_max))
        dv_z = float(np.clip(vz_des - vel[2], -az_max * dt, az_max * dt))
        new_vel[2] = vel[2] + dv_z
        acc[2] = dv_z / max(dt, 1e-6)
        new_pos[2] = pos[2] + 0.5 * (vel[2] + new_vel[2]) * dt
        return new_pos, new_vel, acc

    def run_sortie(
        self,
        policy_fn: Optional[Callable[[float, int, Dict[str, Any]], Dict[str, Any]]] = None,
        max_laps: int = 6,
        include_arming: bool = True,
        capture_cb: Optional[Callable[[mujoco.MjModel, mujoco.MjData, int, str, Dict[str, Any]], None]] = None,
        telemetry_hz: float = 2.0,
        max_sortie_time_s: float = 1200.0,
    ) -> Dict[str, Any]:
        """Run single or multi-lap closed-loop MuJoCo sortie with Bellman/threshold swap decisions."""
        dt = float(self.model.opt.timestep) if self.model.opt.timestep > 0 else float(self.config.dt)
        tel_period = 1.0 / max(float(telemetry_hz), 0.5)
        next_tel_t = 0.0

        if self.hook_weld_id >= 0:
            self.data.eq_active[self.hook_weld_id] = 0
        if self.ground_rest_weld_id >= 0:
            self.data.eq_active[self.ground_rest_weld_id] = 1
        mujoco.mj_forward(self.model, self.data)

        v_cruise = float(self.ap["v_cruise_max"])
        v_up = float(self.ap["v_up_max"])
        v_dn = float(self.ap["v_dn_max"])
        h_out = max(float(self.ap["h_out_margin_m"]), float(self.config.sling_length_m) + 5.0)
        h_in = max(float(self.ap["h_in_margin_m"]), float(self.config.sling_length_m) + 6.5)
        arming_target_s = float(self.ap["arming_s"]) if include_arming else 0.0
        hook_first_s = float(self.ap["hook_first_s"])
        hook_repeat_s = float(self.ap["hook_repeat_s"])
        release_s = float(self.ap["release_s"])

        uav_pos, uav_quat, uav_vel, uav_angvel = self._get_uav_state()
        ref_pos = uav_pos.copy()
        ref_vel = np.zeros(3, dtype=np.float64)
        ref_acc = np.zeros(3, dtype=np.float64)

        lap_idx = 1
        phase = "ARMING" if arming_target_s > 0.1 else "TAKEOFF_A"
        phase_t = 0.0
        is_loaded = False
        m_eff = self.m_unloaded_kg
        m_eff_release_start = self.m_loaded_kg

        hook_substage = "APPROACH_HOVER"
        hook_dwell_timer = 0.0
        uav_to_hook_dz = float(self.config.sling_length_m) + 0.35
        hook_bias_xy = np.zeros(2, dtype=np.float64)

        settle_substage = "WAIT_SETTLE"
        settle_calm_timer = 0.0
        release_dwell_timer = 0.0
        uav_to_bundle_dz = float(self.config.sling_length_m) + 0.55

        land_substage = "CLEAR_HOOK"
        land_calm_timer = 0.0
        hover_trim_xy = np.zeros(2, dtype=np.float64)

        bundle_init_pos, _ = self._get_body_pos_vel(self.bundle_body_id)
        poly_to_B = _PolylineTracker(None, self.pad_A_pos[:2], bundle_init_pos[:2])
        poly_to_A = _PolylineTracker(None, self.pad_B_pos[:2], self.pad_A_pos[:2])

        # Telemetry & per-lap stats
        telemetry: List[Dict[str, Any]] = []
        laps_summary: List[Dict[str, Any]] = []

        t = 0.0
        init_soc_pct = float(self.propulsion.soc_pct)
        lap_start_t = 0.0
        lap_start_wh = 0.0
        lap_start_soc = init_soc_pct
        lap_loaded_max_swing = 0.0
        lap_max_swing = 0.0
        lap_max_tension = 0.0
        lap_min_clr = float("inf")

        global_max_swing = 0.0
        global_loaded_max_swing = 0.0
        global_max_tension = 0.0
        global_min_clr = float("inf")

        cum_profit_yuan = 0.0
        init_dec = _default_policy_fn(self.propulsion.soc_pct, 1, {"lap_soc_drop_pp": 18.0}, max_laps)
        cur_v_cont = float(init_dec["v_cont"])
        cur_v_swap = float(init_dec["v_swap"])
        cur_p_cont = float(init_dec["p_cont"])
        next_bundle_needed = False

        success = False
        failure_reason = ""

        step_counter = 0
        while t <= float(max_sortie_time_s):
            if next_bundle_needed:
                self._stage_next_bundle()
                lap_idx += 1
                next_bundle_needed = False
                hover_trim_xy[:] = 0.0
                hook_bias_xy[:] = 0.0
                hook_substage = "APPROACH_HOVER"
                hook_dwell_timer = 0.0
                settle_substage = "WAIT_SETTLE"
                settle_calm_timer = 0.0
                release_dwell_timer = 0.0
                self.antiswing.reset()
                poly_to_B = _PolylineTracker(None, self.pad_A_pos[:2], self.pad_B_pos[:2])
                lap_start_t = t
                lap_start_wh = float(self.propulsion.energy_Wh)
                lap_start_soc = float(self.propulsion.soc_pct)
                lap_loaded_max_swing = 0.0
                lap_max_swing = 0.0
                lap_max_tension = 0.0
                lap_min_clr = float("inf")

            active_phase = phase
            uav_pos, uav_quat, uav_vel, uav_angvel = self._get_uav_state()
            hook_top_pos, hook_top_vel = self._get_site_pos_vel(self.hook_top_id, self.uav_body_id)
            hook_tip_pos, hook_tip_vel = self._get_site_pos_vel(self.hook_tip_id, self.hook_body_id)
            bundle_attach_pos, _ = self._get_site_pos_vel(self.bundle_attach_id, self.bundle_body_id)
            bundle_pos, bundle_vel = self._get_body_pos_vel(self.bundle_body_id)

            if not (np.all(np.isfinite(uav_pos)) and np.all(np.isfinite(bundle_pos))):
                failure_reason = "numerical_divergence"
                break

            uav_ground_z = self._ground_z(uav_pos[0], uav_pos[1])
            bundle_ground_z = self._ground_z(bundle_pos[0], bundle_pos[1])
            hook_ground_z = self._ground_z(hook_tip_pos[0], hook_tip_pos[1])

            uav_agl = float(uav_pos[2] - uav_ground_z)
            bundle_agl = float(bundle_pos[2] - bundle_ground_z)
            hook_agl = float(hook_tip_pos[2] - hook_ground_z)

            R_uav = quat_wxyz_to_rotmat(uav_quat)
            tilt_deg = float(np.degrees(np.arccos(np.clip(R_uav[2, 2], -1.0, 1.0))))
            if tilt_deg > 65.0:
                failure_reason = "attitude_flip"
                break

            if active_phase in ("CRUISE_TO_B", "CLIMB_CRUISE_TO_A") and uav_agl < 0.25:
                failure_reason = "uav_terrain_crash"
                break

            if active_phase == "CLIMB_CRUISE_TO_A":
                lap_min_clr = min(lap_min_clr, bundle_agl)
                global_min_clr = min(global_min_clr, bundle_agl)
                if bundle_agl < 0.20:
                    failure_reason = "bundle_terrain_collision"
                    break
            elif active_phase == "SETTLE_RELEASE_A" and settle_substage == "WAIT_SETTLE":
                lap_min_clr = min(lap_min_clr, bundle_agl)
                global_min_clr = min(global_min_clr, bundle_agl)

            load_pos, load_vel = (bundle_pos, bundle_vel) if is_loaded else (hook_tip_pos, hook_tip_vel)

            damping_weight = 1.0
            if active_phase == "SETTLE_RELEASE_A":
                if settle_substage == "DESCEND_RELEASE":
                    damping_weight = float(np.clip((bundle_agl - 0.5) / 1.0, 0.0, 1.0))
                elif settle_substage == "DWELL_RELEASE":
                    damping_weight = 0.0

            extra_acc_trim = np.zeros(2, dtype=np.float64)
            is_arming_step = False

            if active_phase == "ARMING":
                is_arming_step = True
                # Hold UAV planted upright on Pad A during real pre-takeoff arming idle
                self.data.qpos[self.uav_qpos_adr : self.uav_qpos_adr + 7] = self._uav_spawn_qpos
                self.data.qvel[self.uav_dof_adr : self.uav_dof_adr + 6] = 0.0
                ref_pos = self._uav_spawn_qpos[:3].copy()
                ref_vel[:] = 0.0
                ref_acc[:] = 0.0
                if phase_t >= arming_target_s:
                    phase = "TAKEOFF_A"
                    phase_t = 0.0

            elif active_phase in ("TAKEOFF_A", "RECLIMB_A"):
                target_z = max(float(self.pad_A_pos[2]), self._ground_z(self.pad_A_pos[0], self.pad_A_pos[1])) + h_out
                target_pos = np.array([self.pad_A_pos[0], self.pad_A_pos[1], target_z], dtype=np.float64)
                ref_pos, ref_vel, ref_acc = self._advance_pos_vel(
                    ref_pos, ref_vel, target_pos, 3.0, 2.0, 2.0, -v_dn, v_up, 3.0, dt
                )
                horiz_err = float(np.hypot(uav_pos[0] - target_pos[0], uav_pos[1] - target_pos[1]))
                if uav_pos[2] >= target_z - 0.6 and abs(uav_vel[2]) < 0.8 and horiz_err < 0.8:
                    phase = "CRUISE_TO_B"
                    phase_t = 0.0
                    poly_to_B.reset()

            elif active_phase == "CRUISE_TO_B":
                carrot_xy, dir_xy, rem_path_m, spd_scale = poly_to_B.query(ref_pos[:2], lookahead_m=11.0)
                end_B_xy = bundle_pos[:2].copy() if rem_path_m < 6.0 else poly_to_B.end_xy
                if rem_path_m < 6.0:
                    carrot_xy = end_B_xy
                    rem_eff = float(np.hypot(end_B_xy[0] - ref_pos[0], end_B_xy[1] - ref_pos[1]))
                else:
                    rem_eff = rem_path_m
                z_corr = self._corridor_altitude(ref_pos[0], ref_pos[1], dir_xy, h_out, self.pad_B_pos)
                z_hover_B = max(
                    float(bundle_pos[2]) + float(self.config.sling_length_m) + 3.0,
                    self._ground_z(ref_pos[0], ref_pos[1]) + float(self.config.sling_length_m) + 2.5,
                )
                blend = float(np.clip(1.0 - (rem_eff - 6.0) / 18.0, 0.0, 1.0)) if rem_eff < 24.0 else 0.0
                z_target = (1.0 - blend) * z_corr + blend * z_hover_B
                z_gap = max(0.0, z_target - float(uav_pos[2]))
                climb_throttle = 1.0 / (1.0 + 0.08 * z_gap) if uav_agl < h_out + 2.0 else 1.0
                v_xy_cb = v_cruise * spd_scale * max(0.35, climb_throttle)
                if z_gap > 6.0 and uav_agl < 18.0:
                    v_xy_cb = min(v_xy_cb, max(0.5, 0.4 * (uav_agl - 3.0)))
                target_pos = np.array([carrot_xy[0], carrot_xy[1], z_target], dtype=np.float64)
                ref_pos, ref_vel, ref_acc = self._advance_pos_vel(
                    ref_pos, ref_vel, target_pos, v_xy_cb, 2.6, 2.3, -v_dn, v_up, 4.0, dt, rem_path_m=rem_eff
                )
                uav_rem = float(np.hypot(uav_pos[0] - end_B_xy[0], uav_pos[1] - end_B_xy[1]))
                uav_hspd = float(np.hypot(uav_vel[0], uav_vel[1]))
                if rem_eff < 0.35 and uav_rem < 3.0 and uav_hspd < 1.5:
                    phase = "DESCEND_HOOK_B"
                    phase_t = 0.0
                    hook_substage = "APPROACH_HOVER"
                    hook_dwell_timer = 0.0
                    hover_trim_xy[:] = 0.0
                    hook_bias_xy[:] = 0.0
                    uav_to_hook_dz = float(self.config.sling_length_m) + 0.35

            elif active_phase == "DESCEND_HOOK_B":
                hook_sw = self.antiswing.compute_swing_state(hook_top_pos, hook_top_vel, hook_tip_pos, hook_tip_vel, dt)
                raw_hook_err_xy = bundle_attach_pos[:2] - hook_tip_pos[:2]
                hook_damp_xy = np.clip(
                    np.array([10.0 * hook_sw.theta_x - 1.8 * hook_sw.dtheta_x, 10.0 * hook_sw.theta_y - 1.8 * hook_sw.dtheta_y]),
                    -2.5,
                    2.5,
                )
                hook_bias_xy = np.clip(hook_bias_xy + 0.07 * np.clip(raw_hook_err_xy, -0.9, 0.9) * dt, -1.5, 1.5)
                extra_acc_trim = hook_damp_xy

                dwell_req = hook_first_s if lap_idx == 1 else hook_repeat_s
                if hook_substage == "APPROACH_HOVER":
                    z_app = max(
                        float(bundle_attach_pos[2]) + float(self.config.sling_length_m) + 2.0,
                        uav_ground_z + float(self.config.sling_length_m) + 1.5,
                    )
                    target_pos = np.array([bundle_attach_pos[0], bundle_attach_pos[1], z_app], dtype=np.float64)
                    ref_pos, ref_vel, ref_acc = self._advance_pos_vel(
                        ref_pos, ref_vel, target_pos, 2.5, 1.5, 1.5, -1.5, 2.0, 2.5, dt
                    )
                    h_err = float(np.hypot(uav_pos[0] - target_pos[0], uav_pos[1] - target_pos[1]))
                    if (h_err < 0.85 and hook_sw.swing_deg < 6.0 and float(np.linalg.norm(uav_vel)) < 0.7 and phase_t > 1.2) or phase_t > 3.5:
                        measured_dz = float(uav_pos[2] - hook_tip_pos[2])
                        uav_to_hook_dz = float(
                            np.clip(measured_dz, float(self.config.sling_length_m) - 0.5, float(self.config.sling_length_m) + 1.5)
                        )
                        hook_substage = "ALIGN_DWELL"
                else:
                    z_hook_target = max(
                        float(bundle_attach_pos[2]) + uav_to_hook_dz + 0.08,
                        float(bundle_pos[2]) + float(self.config.sling_length_m) + 0.20,
                    )
                    target_pos = np.array(
                        [bundle_attach_pos[0] + hook_bias_xy[0], bundle_attach_pos[1] + hook_bias_xy[1], z_hook_target],
                        dtype=np.float64,
                    )
                    ref_pos, ref_vel, ref_acc = self._advance_pos_vel(
                        ref_pos, ref_vel, target_pos, 1.5, 1.0, 1.2, -1.0, 1.2, 2.0, dt
                    )
                    tip_horiz = float(np.hypot(hook_tip_pos[0] - bundle_attach_pos[0], hook_tip_pos[1] - bundle_attach_pos[1]))
                    tip_dz = abs(float(hook_tip_pos[2] - bundle_attach_pos[2]))
                    uav_horiz_b = float(np.hypot(uav_pos[0] - bundle_attach_pos[0], uav_pos[1] - bundle_attach_pos[1]))
                    if (tip_horiz < 1.50 and tip_dz < 1.20 and float(np.linalg.norm(uav_vel)) < 1.2) or (
                        uav_horiz_b < 2.1 and phase_t > 8.0
                    ):
                        hook_dwell_timer += dt
                    elif tip_horiz > 2.8:
                        hook_dwell_timer = max(0.0, hook_dwell_timer - 0.25 * dt)

                    if hook_dwell_timer >= dwell_req:
                        if self.ground_rest_weld_id >= 0:
                            self.data.eq_active[self.ground_rest_weld_id] = 0
                        if self.hook_weld_id >= 0:
                            self.data.eq_active[self.hook_weld_id] = 1
                        is_loaded = True
                        phase = "LIFT_OFF_B"
                        phase_t = 0.0
                        hover_trim_xy[:] = 0.0
                        ref_pos[:2] = uav_pos[:2].copy()
                        ref_vel[:] = 0.0

            elif active_phase == "LIFT_OFF_B":
                ramp = min(1.0, phase_t / 0.8)
                m_eff = self.m_unloaded_kg + ramp * self.m_payload_kg
                z_lift = max(
                    bundle_ground_z + float(self.config.sling_length_m) + 6.5,
                    uav_ground_z + h_in + 1.5,
                )
                vz_cap = min(v_up, 1.0 + 1.8 * min(1.0, phase_t / 1.0))
                target_pos = np.array([ref_pos[0], ref_pos[1], z_lift], dtype=np.float64)
                ref_pos, ref_vel, ref_acc = self._advance_pos_vel(
                    ref_pos, ref_vel, target_pos, 1.0, 1.0, 1.0, -1.0, vz_cap, 2.5, dt
                )
                if bundle_agl >= 5.0 and uav_agl >= h_in - 0.5:
                    m_eff = self.m_loaded_kg
                    phase = "CLIMB_CRUISE_TO_A"
                    phase_t = 0.0
                    poly_to_A = _PolylineTracker(None, ref_pos[:2], self.pad_A_pos[:2])
                    self.antiswing.reset(ref_pos[:2])

            elif active_phase == "CLIMB_CRUISE_TO_A":
                m_eff = self.m_loaded_kg
                carrot_xy, dir_xy, rem_path_m, spd_scale = poly_to_A.query(ref_pos[:2], lookahead_m=11.0)
                end_A_xy = poly_to_A.end_xy
                if rem_path_m < 4.0:
                    carrot_xy = end_A_xy
                    rem_eff = float(np.hypot(end_A_xy[0] - ref_pos[0], end_A_xy[1] - ref_pos[1]))
                else:
                    rem_eff = rem_path_m

                z_uav_guard = self._ground_z(uav_pos[0], uav_pos[1]) + h_in
                z_bundle_guard = bundle_ground_z + float(self.config.sling_length_m) + 6.5
                z_target = self._corridor_altitude(
                    ref_pos[0], ref_pos[1], dir_xy, h_in, self.pad_A_pos, extra_guard=max(z_uav_guard, z_bundle_guard)
                )
                z_gap = max(0.0, z_target - float(uav_pos[2]))
                climb_throttle = 1.0 / (1.0 + 0.08 * z_gap) if uav_agl < h_in + 2.0 else 1.0
                v_xy_ca = v_cruise * spd_scale * max(0.35, climb_throttle)
                target_pos = np.array([carrot_xy[0], carrot_xy[1], z_target], dtype=np.float64)
                ref_pos, ref_vel, ref_acc = self._advance_pos_vel(
                    ref_pos, ref_vel, target_pos, v_xy_ca, 2.6, 2.3, -v_dn, v_up, 4.0, dt, rem_path_m=rem_eff
                )
                uav_rem = float(np.hypot(uav_pos[0] - end_A_xy[0], uav_pos[1] - end_A_xy[1]))
                if rem_eff < 0.35 and uav_rem < 5.5:
                    phase = "SETTLE_RELEASE_A"
                    phase_t = 0.0
                    settle_substage = "WAIT_SETTLE"
                    settle_calm_timer = 0.0
                    release_dwell_timer = 0.0
                    hover_trim_xy[:] = 0.0

            elif active_phase == "SETTLE_RELEASE_A":
                uav_err_xy = self.pad_A_pos[:2] - uav_pos[:2]
                if settle_substage in ("WAIT_SETTLE", "DESCEND_RELEASE"):
                    hover_trim_xy = np.clip(hover_trim_xy + 0.25 * uav_err_xy * dt, -1.5, 1.5)
                    extra_acc_trim = hover_trim_xy.copy()

                pad_A_gz = max(float(self.pad_A_pos[2]), self._ground_z(self.pad_A_pos[0], self.pad_A_pos[1]))
                if settle_substage == "WAIT_SETTLE":
                    m_eff = self.m_loaded_kg
                    z_hold = pad_A_gz + h_in
                    target_pos = np.array([self.pad_A_pos[0], self.pad_A_pos[1], z_hold], dtype=np.float64)
                    ref_pos, ref_vel, ref_acc = self._advance_pos_vel(
                        ref_pos, ref_vel, target_pos, 3.0, 1.5, 1.5, -2.5, 3.5, 3.0, dt
                    )
                    horiz_err = float(np.hypot(uav_pos[0] - self.pad_A_pos[0], uav_pos[1] - self.pad_A_pos[1]))
                    pre_swing = self.antiswing.compute_swing_state(hook_top_pos, hook_top_vel, load_pos, load_vel, dt)
                    eq_deg = float(np.degrees(np.hypot(self.antiswing._theta_aero_est[0], self.antiswing._theta_aero_est[1])))
                    dtheta_norm = float(np.hypot(pre_swing.dtheta_x, pre_swing.dtheta_y))
                    if horiz_err < 1.4 and dtheta_norm < 0.14 and abs(pre_swing.swing_deg - eq_deg) < 4.8:
                        settle_calm_timer += dt
                    else:
                        settle_calm_timer = 0.0
                    if settle_calm_timer >= 0.55 or phase_t >= 7.0:
                        uav_to_bundle_dz = float(
                            np.clip(
                                uav_pos[2] - bundle_pos[2],
                                float(self.config.sling_length_m) - 0.3,
                                float(self.config.sling_length_m) + 1.5,
                            )
                        )
                        settle_substage = "DESCEND_RELEASE"
                        phase_t = 0.0

                elif settle_substage == "DESCEND_RELEASE":
                    m_eff = self.m_loaded_kg
                    z_touch = pad_A_gz + uav_to_bundle_dz + 0.12
                    target_pos = np.array([self.pad_A_pos[0], self.pad_A_pos[1], z_touch], dtype=np.float64)
                    vz_rel = -0.8 if bundle_agl < 2.2 else -2.2
                    ref_pos, ref_vel, ref_acc = self._advance_pos_vel(
                        ref_pos, ref_vel, target_pos, 1.8, 1.2, 1.2, vz_rel, 1.2, 2.5, dt
                    )
                    if bundle_agl < 0.38 or phase_t >= 11.0:
                        settle_substage = "DWELL_RELEASE"
                        phase_t = 0.0
                        release_dwell_timer = 0.0
                        m_eff_release_start = self.m_loaded_kg

                else:  # DWELL_RELEASE
                    m_eff = self.m_unloaded_kg + (m_eff_release_start - self.m_unloaded_kg) * math.exp(-phase_t / 0.45)
                    z_slack = pad_A_gz + uav_to_bundle_dz + 0.12
                    target_pos = np.array([self.pad_A_pos[0], self.pad_A_pos[1], z_slack], dtype=np.float64)
                    ref_pos, ref_vel, ref_acc = self._advance_pos_vel(
                        ref_pos, ref_vel, target_pos, 1.2, 1.0, 1.0, -0.8, 0.8, 2.0, dt
                    )
                    release_dwell_timer += dt
                    if release_dwell_timer >= release_s:
                        if self.hook_weld_id >= 0:
                            self.data.eq_active[self.hook_weld_id] = 0
                        is_loaded = False
                        m_eff = self.m_unloaded_kg

                        # Summarize completed lap & query policy_fn!
                        lap_time_s = float(t - lap_start_t)
                        lap_wh = float(self.propulsion.energy_Wh - lap_start_wh)
                        lap_soc_drop = float(lap_start_soc - self.propulsion.soc_pct)
                        lap_mean_kw = float((lap_wh * 3.6) / max(lap_time_s, 1e-6))
                        lap_clr = float(lap_min_clr) if math.isfinite(lap_min_clr) else 0.0
                        lap_stats = {
                            "lap": int(lap_idx),
                            "airframe": self.airframe_name,
                            "lap_time_s": lap_time_s,
                            "lap_energy_wh": lap_wh,
                            "lap_soc_drop_pp": lap_soc_drop,
                            "mean_power_kw": lap_mean_kw,
                            "loaded_max_swing_deg": float(lap_loaded_max_swing),
                            "max_swing_deg": float(lap_max_swing),
                            "max_tension_N": float(lap_max_tension),
                            "min_clearance_m": lap_clr,
                            "payload_kg": float(self.m_payload_kg),
                            "d_m": float(self.scene_meta.get("distance_m", np.hypot(self.pad_B_pos[0] - self.pad_A_pos[0], self.pad_B_pos[1] - self.pad_A_pos[1]))),
                            "dh_m": float(self.scene_meta.get("dz_m", self.pad_B_pos[2] - self.pad_A_pos[2])),
                        }
                        if policy_fn is not None:
                            decision = policy_fn(float(self.propulsion.soc_pct), int(lap_idx), lap_stats)
                        else:
                            decision = _default_policy_fn(float(self.propulsion.soc_pct), int(lap_idx), lap_stats, max_laps)

                        cur_v_cont = float(decision.get("v_cont", cur_v_cont))
                        cur_v_swap = float(decision.get("v_swap", cur_v_swap))
                        cur_p_cont = float(decision.get("p_cont", cur_p_cont))
                        act_str = str(decision.get("action", "swap")).lower()
                        if lap_idx >= max_laps:
                            act_str = "swap"

                        lap_profit = float(
                            decision.get(
                                "lap_net_profit_yuan",
                                _estimate_lap_profit_yuan(self.m_payload_kg, lap_time_s, lap_wh),
                            )
                        )
                        cum_profit_yuan += lap_profit
                        lap_stats["action_after_lap"] = act_str
                        lap_stats["soc_end_pct"] = float(self.propulsion.soc_pct)
                        lap_stats["v_cont"] = cur_v_cont
                        lap_stats["v_swap"] = cur_v_swap
                        lap_stats["p_cont"] = cur_p_cont
                        lap_stats["lap_profit_yuan"] = lap_profit
                        lap_stats["cum_profit_yuan"] = float(cum_profit_yuan)
                        laps_summary.append(lap_stats)

                        if act_str == "continue":
                            next_bundle_needed = True
                            phase = "RECLIMB_A"
                        else:
                            phase = "LAND_A"
                        phase_t = 0.0
                        land_substage = "CLEAR_HOOK"
                        land_calm_timer = 0.0
                        hover_trim_xy[:] = 0.0

            elif active_phase == "LAND_A":
                m_eff = self.m_unloaded_kg
                uav_err_xy = self.pad_A_pos[:2] - uav_pos[:2]
                hover_trim_xy = np.clip(hover_trim_xy + 0.20 * uav_err_xy * dt, -1.5, 1.5)
                extra_acc_trim = hover_trim_xy.copy()

                pad_A_gz = max(float(self.pad_A_pos[2]), self._ground_z(self.pad_A_pos[0], self.pad_A_pos[1]))
                if land_substage == "CLEAR_HOOK":
                    z_clr = pad_A_gz + float(self.config.sling_length_m) + 1.0
                    target_pos = np.array([self.pad_A_pos[0], self.pad_A_pos[1], z_clr], dtype=np.float64)
                    ref_pos, ref_vel, ref_acc = self._advance_pos_vel(
                        ref_pos, ref_vel, target_pos, 1.8, 1.2, 1.2, -1.5, 2.0, 2.5, dt
                    )
                    if phase_t >= 0.8:
                        land_substage = "DESCEND_LAND"
                        phase_t = 0.0
                else:
                    target_pos = np.array([self.pad_A_pos[0], self.pad_A_pos[1], pad_A_gz + 0.45], dtype=np.float64)
                    vz_down = -1.3 if uav_agl < 3.5 else -min(v_dn, 3.6)
                    ref_pos, ref_vel, ref_acc = self._advance_pos_vel(
                        ref_pos, ref_vel, target_pos, 1.5, 1.0, 1.0, vz_down, 1.0, 2.8, dt
                    )
                    if uav_agl < 1.25 and abs(uav_vel[2]) < 0.35 and phase_t > 2.0:
                        land_calm_timer += dt
                    else:
                        land_calm_timer = 0.0
                    if land_calm_timer >= 0.45:
                        success = True
                        break

            # Run AntiSwing + SE(3) + Aero + Propulsion
            swing_state, p_cmd, v_cmd, a_cmd, extra_xy = self.antiswing.step(
                hook_top_pos, hook_top_vel, load_pos, load_vel, ref_pos, ref_vel, ref_acc, dt, is_loaded=is_loaded, damping_weight=damping_weight
            )
            if is_arming_step:
                thrust_N, torque_Nm = 0.0, np.zeros(3, dtype=np.float64)
            else:
                a_cmd_total = a_cmd + np.array([extra_acc_trim[0], extra_acc_trim[1], 0.0], dtype=np.float64)
                thrust_N, torque_Nm = self.se3.compute_control(
                    uav_pos, uav_quat, uav_vel, uav_angvel, p_cmd, v_cmd, a_cmd_total, yaw_des=0.0, m_eff_kg=m_eff, extra_acc_xy=extra_xy
                )

            if is_arming_step:
                self.data.xfrc_applied[:] = 0.0
            elif self.wind_field is not None and (step_counter % 5 == 0):
                self.data.xfrc_applied[:] = 0.0
                apply_aerodynamics(self.model, self.data, self.wind_field, self.terrain_query, t)
            step_counter += 1

            prop_res = self.propulsion.step_actuators_and_power(
                self.model, self.data, thrust_N, torque_Nm, dt, is_loaded=is_loaded, is_arming=is_arming_step
            )

            # Sub-step implicitly during slack-rope ground contact in SETTLE_RELEASE_A
            if not is_arming_step:
                if active_phase == "SETTLE_RELEASE_A":
                    last_int = self.model.opt.integrator
                    self.model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICIT
                    self.model.opt.timestep = dt / 4.0
                    try:
                        mujoco.mj_step(self.model, self.data, nstep=4)
                    finally:
                        self.model.opt.integrator = last_int
                        self.model.opt.timestep = dt
                else:
                    mujoco.mj_step(self.model, self.data)

            t += dt
            phase_t += dt

            load_airborne = (
                is_loaded and bundle_agl > 0.65 and active_phase in ("LIFT_OFF_B", "CLIMB_CRUISE_TO_A", "SETTLE_RELEASE_A")
            ) or (not is_loaded and hook_agl > 0.65 and active_phase in ("TAKEOFF_A", "RECLIMB_A", "CRUISE_TO_B"))
            if load_airborne:
                lap_max_swing = max(lap_max_swing, swing_state.swing_deg)
                global_max_swing = max(global_max_swing, swing_state.swing_deg)
                if is_loaded:
                    lap_loaded_max_swing = max(lap_loaded_max_swing, swing_state.swing_deg)
                    global_loaded_max_swing = max(global_loaded_max_swing, swing_state.swing_deg)

            if t + 1e-9 >= next_tel_t:
                tension_N = self._compute_tension_N()
                lap_max_tension = max(lap_max_tension, tension_N)
                global_max_tension = max(global_max_tension, tension_N)
                state_pt = {
                    "t_s": float(t),
                    "lap": int(lap_idx),
                    "phase": active_phase,
                    "uav_pos": [float(v) for v in uav_pos],
                    "bundle_pos": [float(v) for v in bundle_pos],
                    "hook_pos": [float(v) for v in hook_tip_pos],
                    "is_loaded": bool(is_loaded),
                    "swing_deg": float(swing_state.swing_deg),
                    "power_kw": float(prop_res["power_kW"]),
                    "energy_wh": float(prop_res["energy_Wh"]),
                    "soc_pct": float(prop_res["soc_pct"]),
                    "v_cont": float(cur_v_cont),
                    "v_swap": float(cur_v_swap),
                    "p_cont": float(cur_p_cont),
                    "cum_profit_yuan": float(cum_profit_yuan),
                }
                telemetry.append(state_pt)
                if capture_cb is not None:
                    capture_cb(self.model, self.data, int(lap_idx), active_phase, state_pt)
                next_tel_t += tel_period

        if not success and not failure_reason:
            failure_reason = "timeout"

        end_soc_pct = float(self.propulsion.soc_pct)
        total_energy_wh = float(self.propulsion.energy_Wh)
        total_flight_s = float(t)

        # Record 90 s battery swap upon landing when sortie succeeds
        swap_recorded = False
        if success and len(laps_summary) > 0:
            swap_recorded = True
            cum_profit_yuan -= C_SWAP_YUAN
            self.propulsion.reset_battery(soc_pct=99.0)
            swap_pt = {
                "t_s": float(t + TAU_SWAP_S),
                "lap": int(lap_idx),
                "phase": "SWAP_BATTERY",
                "uav_pos": [float(v) for v in uav_pos],
                "bundle_pos": [float(v) for v in bundle_pos],
                "hook_pos": [float(v) for v in hook_tip_pos],
                "is_loaded": False,
                "swing_deg": 0.0,
                "power_kw": 0.0,
                "energy_wh": total_energy_wh,
                "soc_pct": 99.0,
                "v_cont": float(cur_v_cont),
                "v_swap": float(cur_v_swap),
                "p_cont": float(cur_p_cont),
                "cum_profit_yuan": float(cum_profit_yuan),
            }
            telemetry.append(swap_pt)
            if capture_cb is not None:
                capture_cb(self.model, self.data, int(lap_idx), "SWAP_BATTERY", swap_pt)

        return {
            "success": bool(success),
            "failure_reason": failure_reason,
            "airframe": self.airframe_name,
            "scene_id": str(self.scene_meta.get("scene_id", "unknown")),
            "n_laps_completed": len(laps_summary),
            "cycle_time_s": total_flight_s,
            "total_flight_s": total_flight_s,
            "swap_s": float(TAU_SWAP_S if swap_recorded else 0.0),
            "total_energy_Wh": total_energy_wh,
            "mean_power_kW": float((total_energy_wh * 3.6) / max(total_flight_s, 1e-6)),
            "start_soc_pct": init_soc_pct,
            "end_soc_pct": end_soc_pct,
            "soc_drop_pp": float(init_soc_pct - end_soc_pct),
            "loaded_max_swing_deg": float(global_loaded_max_swing),
            "max_swing_deg": float(global_max_swing),
            "max_tension_N": float(global_max_tension),
            "min_clearance_m": float(global_min_clr) if math.isfinite(global_min_clr) else 0.0,
            "c_bat_yuan": float(C_BAT_YUAN if swap_recorded else 0.0),
            "c_fuel_yuan": float(C_FUEL_YUAN if swap_recorded else 0.0),
            "c_swap_yuan": float(C_SWAP_YUAN if swap_recorded else 0.0),
            "cum_profit_yuan": float(cum_profit_yuan),
            "laps": laps_summary,
            "telemetry": telemetry,
        }


def run_closed_loop_sortie(
    airframe_name: str,
    scene_dir: Union[str, Path] = DEFAULT_V5_SCENE_DIR,
    policy_fn: Optional[Callable[[float, int, Dict[str, Any]], Dict[str, Any]]] = None,
    wind_ms: float = 4.0,
    payload_kg: Optional[float] = None,
    capture_cb: Optional[Callable[[mujoco.MjModel, mujoco.MjData, int, str, Dict[str, Any]], None]] = None,
    max_laps: int = 6,
    start_soc_pct: float = 99.0,
    wind_dir_deg: float = 90.0,
    gust_amp_ms: float = 1.0,
    seed: int = 42,
    telemetry_hz: float = 2.0,
    include_arming: bool = True,
    action_profile_override: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Execute continuous multi-lap closed-loop MuJoCo sortie for any V5 airframe."""
    scene_dir = Path(scene_dir)
    meta_path = scene_dir / "scene_meta.json"
    with meta_path.open("r", encoding="utf-8") as f:
        scene_meta = json.load(f)
    terrain_xml = Path(scene_meta.get("terrain_xml_path", scene_dir / "terrain.xml"))
    if not terrain_xml.exists():
        terrain_xml = scene_dir / "terrain.xml"

    spec = get_airframe_spec(airframe_name)
    ap = dict(V5_ACTION_PROFILES[airframe_name])
    if action_profile_override:
        ap.update(action_profile_override)

    q_kg = float(payload_kg if payload_kg is not None else (72.0 if airframe_name == "T100S" else 67.0 if airframe_name == "T100" else 51.0 if airframe_name == "T70" else 100.0))

    cfg = SimConfig(
        m_uav_kg=float(spec["empty_kg"]),
        m_payload_kg=q_kg,
        control_mode="anti_swing",
        wind_speed_ms=float(wind_ms),
        wind_dir_deg=float(wind_dir_deg),
        gust_amp_ms=float(gust_amp_ms),
        cruise_speed_ms=float(ap["v_cruise_max"]),
        cruise_clearance_m=float(ap["h_in_margin_m"]),
        hook_dwell_s=float(ap["hook_first_s"]),
        release_dwell_s=float(ap["release_s"]),
        seed=int(seed),
    )

    tmp_xml = f"/tmp/v5_cl_{airframe_name}_{uuid.uuid4().hex[:8]}.xml"
    try:
        build_v5_world_mjcf(terrain_xml, scene_meta, airframe_name, cfg, tmp_xml, start_attached=False)
        m = mujoco.MjModel.from_xml_path(tmp_xml)
    finally:
        if os.path.exists(tmp_xml):
            os.remove(tmp_xml)

    d = mujoco.MjData(m)
    tq = TerrainQuery(meta_path)
    wf = WindField(wind_speed_ms=float(wind_ms), wind_dir_deg=float(wind_dir_deg), gust_amp_ms=float(gust_amp_ms), seed=int(seed))
    pb = V5PropulsionBattery(cfg, airframe_name=airframe_name, start_soc_pct=float(start_soc_pct))

    runner = V5MissionRunner(
        m,
        d,
        scene_meta,
        cfg,
        airframe_name=airframe_name,
        propulsion=pb,
        terrain_query=tq,
        wind_field=wf,
        action_profile=ap,
    )
    res = runner.run_sortie(
        policy_fn=policy_fn,
        max_laps=int(max_laps),
        include_arming=include_arming,
        capture_cb=capture_cb,
        telemetry_hz=telemetry_hz,
        max_sortie_time_s=max(320.0, 260.0 * int(max_laps)),
    )
    res["start_soc_pct"] = float(start_soc_pct)
    res["soc_drop_pp"] = float(start_soc_pct - res["end_soc_pct"])
    return res


def _build_synthetic_mountain_scene(
    d_m: float,
    dh_m: float,
    out_dir: Path,
    slope_deg_far: float = 24.0,
) -> Path:
    """Create a realistic parametric mountain slope hfield bundle for (d_m, dh_m)."""
    out_dir = Path(out_dir)
    if (out_dir / "scene_meta.json").exists() and (out_dir / "terrain.xml").exists():
        return out_dir

    pad_m = 180.0
    step_m = 5.0
    x_min = -math.ceil(pad_m / step_m) * step_m
    x_max = math.ceil((d_m + pad_m) / step_m) * step_m
    y_min = -math.ceil(pad_m / step_m) * step_m
    y_max = math.ceil(pad_m / step_m) * step_m
    nx = int(round((x_max - x_min) / step_m)) + 1
    ny = int(round((y_max - y_min) / step_m)) + 1
    dx = (x_max - x_min) / (nx - 1)
    dy = (y_max - y_min) / (ny - 1)

    xs = np.linspace(x_min, x_max, nx)
    ys = np.linspace(y_min, y_max, ny)
    xx, yy = np.meshgrid(xs, ys)

    # Smooth valley slope connecting Pad A (0,0) to Pad B (d_m,0) with realistic lateral valley walls
    s = np.clip(xx / max(d_m, 1.0), -0.35, 1.35)
    z_spine = dh_m * (3.0 * np.clip(xx / max(d_m, 1.0), 0.0, 1.0) ** 2 - 2.0 * np.clip(xx / max(d_m, 1.0), 0.0, 1.0) ** 3)
    # Linear continuation outside [0, d_m]
    slope_lin = dh_m / max(d_m, 1.0)
    z_spine = np.where(xx < 0.0, 0.3 * slope_lin * xx, z_spine)
    z_spine = np.where(xx > d_m, dh_m + 0.3 * slope_lin * (xx - d_m), z_spine)
    # Mild mid-ridge bump (+6m) + lateral hillside slope
    ridge = 6.0 * np.sin(math.pi * np.clip(xx / max(d_m, 1.0), 0.0, 1.0)) ** 2
    lat_hill = 0.0022 * (yy ** 2) * math.tan(math.radians(min(slope_deg_far, 35.0)))
    z_abs = 550.0 + z_spine + ridge + lat_hill

    z_mj = (z_abs - float(np.min(z_abs))).astype(np.float32)
    tex_img = generate_shaded_relief_texture(z_mj, dx, dy)
    write_scene_bundle(
        scene_id=f"syn_d{int(d_m)}_dh{int(dh_m)}",
        out_dir=out_dir,
        z_abs=z_abs,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        dx=dx,
        dy=dy,
        pad_A_xy=(0.0, 0.0),
        pad_B_xy=(float(d_m), 0.0),
        texture_img=tex_img,
        track_xy=[[0.0, 0.0], [float(d_m), 0.0]],
        vegetation_xml_lines=None,
    )
    return out_dir


def _sample_real_matched_16(parquet_path: Path = DEFAULT_PARQUET_PATH) -> pd.DataFrame:
    """Select 8 stratified T100S + 8 stratified T100 real Zhushan sorties inside FABDEM bounds."""
    import rasterio

    df = pd.read_parquet(parquet_path)
    fab_path = Path("/data/bamboo_econ_20261103/haotian_site/rasters/FABDEM_pingshan.tif")
    with rasterio.open(fab_path) as ds:
        b = ds.bounds
    in_fab = (
        df["base_lon"].between(b.left + 0.01, b.right - 0.01)
        & df["base_lat"].between(b.bottom + 0.01, b.top - 0.01)
        & df["far_lon"].between(b.left + 0.01, b.right - 0.01)
        & df["far_lat"].between(b.bottom + 0.01, b.top - 0.01)
    )
    sub = df[
        (df["sample_bamboo_main"] == True)
        & (df["battery_has_measurement"] == True)
        & (df["battery_start_pct"] > df["battery_end_pct"])
        & (df["battery_end_pct"] >= 0)
        & (df["battery_used_pct"] >= 15)
        & (df["platform_laps"] >= 3)
        & (df["flight_s"] > 0)
        & (df["range_m"].between(100, 460))
        & (df["payload_per_lap_kg"].between(45, 90))
        & (df["wind_ms"].notna())
        & in_fab
    ].copy()
    sub["obs_lap_s"] = sub["flight_s"] / sub["platform_laps"]
    sub["obs_lap_pp"] = sub["battery_used_pct"] / sub["platform_laps"]

    bins_def = [
        ("short_down", lambda d: (d["range_m"].between(100, 195)) & (d["dh_m"] < -5)),
        ("short_up", lambda d: (d["range_m"].between(100, 195)) & (d["dh_m"] >= 15)),
        ("med_down", lambda d: (d["range_m"].between(195, 315)) & (d["dh_m"] < -10)),
        ("med_flat", lambda d: (d["range_m"].between(195, 315)) & (d["dh_m"].between(-10, 35))),
        ("med_up1", lambda d: (d["range_m"].between(195, 275)) & (d["dh_m"] >= 35)),
        ("med_up2", lambda d: (d["range_m"].between(275, 330)) & (d["dh_m"] >= 35)),
        ("long_low", lambda d: (d["range_m"].between(330, 450)) & (d["dh_m"] < 35)),
        ("long_up", lambda d: (d["range_m"].between(330, 450)) & (d["dh_m"] >= 35)),
    ]
    rows: List[Dict[str, Any]] = []
    for mod in ("T100S", "T100"):
        d_mod = sub[sub["model"] == mod].copy()
        for bname, fn in bins_def:
            c = d_mod[fn(d_mod)].copy()
            if len(c) == 0:
                c = d_mod[d_mod["range_m"].between(300, 450) & (d_mod["dh_m"] < 55)].copy()
            med_d = float(c["range_m"].median())
            med_dh = float(c["dh_m"].median())
            med_ts = float(c["obs_lap_s"].median())
            med_pp = float(c["obs_lap_pp"].median())
            score = (
                ((c["range_m"] - med_d) / max(med_d, 50.0)) ** 2
                + ((c["dh_m"] - med_dh) / 40.0) ** 2
                + ((c["obs_lap_s"] - med_ts) / max(med_ts, 20.0)) ** 2
                + ((c["obs_lap_pp"] - med_pp) / max(med_pp, 3.0)) ** 2
            )
            r = c.loc[score.idxmin()]
            rows.append({
                "stratum": bname,
                "record_id": str(r["record_id"]),
                "airframe": mod,
                "d_m": float(r["range_m"]),
                "dh_m": float(r["dh_m"]),
                "slope_far_deg": float(r["slope_far"]),
                "elev_base_m": float(r["elev_base"]),
                "wind_ms": float(r["wind_ms"]),
                "payload_kg": float(r["payload_per_lap_kg"]),
                "base_lon": float(r["base_lon"]),
                "base_lat": float(r["base_lat"]),
                "far_lon": float(r["far_lon"]),
                "far_lat": float(r["far_lat"]),
                "obs_laps": int(r["platform_laps"]),
                "obs_lap_s": float(r["obs_lap_s"]),
                "obs_lap_pp": float(r["obs_lap_pp"]),
                "battery_start_pct": float(r["battery_start_pct"]),
            })
    return pd.DataFrame(rows)


def _worker_grid_job(job: Dict[str, Any]) -> Dict[str, Any]:
    """Run one single-lap MuJoCo simulation job cleanly inside a worker process."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    scene_dir = Path(job["scene_dir"])
    airframe = str(job["airframe"])
    ap = dict(V5_ACTION_PROFILES[airframe])
    # Single-lap expected-lap timing uses repeat hook dwell & battery mid-discharge reference SOC (~70%)
    ap_single = dict(ap)
    ap_single["hook_first_s"] = ap["hook_repeat_s"]

    res = run_closed_loop_sortie(
        airframe_name=airframe,
        scene_dir=scene_dir,
        policy_fn=None,
        wind_ms=float(job["wind_ms"]),
        payload_kg=float(job["payload_kg"]),
        capture_cb=None,
        max_laps=1,
        start_soc_pct=float(job.get("start_soc_pct", 70.0)),
        gust_amp_ms=0.5,
        seed=int(job.get("seed", 42)),
        telemetry_hz=2.0,
        include_arming=False,
        action_profile_override=ap_single,
    )
    return {
        "grid_type": job["grid_type"],
        "record_id": job.get("record_id", ""),
        "stratum": job.get("stratum", ""),
        "airframe": airframe,
        "d_m": float(job["d_m"]),
        "dh_m": float(job["dh_m"]),
        "slope_far_deg": float(job["slope_far_deg"]),
        "elev_base_m": float(job["elev_base_m"]),
        "wind_ms": float(job["wind_ms"]),
        "payload_kg": float(job["payload_kg"]),
        "cycle_time_s": float(res["cycle_time_s"]),
        "total_energy_Wh": float(res["total_energy_Wh"]),
        "soc_drop_pp": float(res["soc_drop_pp"]),
        "mean_power_kW": float(res["mean_power_kW"]),
        "loaded_max_swing_deg": float(res["loaded_max_swing_deg"]),
        "max_tension_N": float(res["max_tension_N"]),
        "min_clearance_m": float(res["min_clearance_m"]),
        "success": bool(res["success"]),
        "failure_reason": str(res["failure_reason"]),
        "obs_lap_s": float(job.get("obs_lap_s", np.nan)),
        "obs_lap_pp": float(job.get("obs_lap_pp", np.nan)),
    }


def run_mujoco_physics_grid(
    out_csv: Union[str, Path] = DEFAULT_GRID_CSV,
    max_workers: int = 16,
) -> pd.DataFrame:
    """Run parallel 52-run MuJoCo physics grid (36 synthetic 4-airframe + 16 real-matched Zhushan sorties)."""
    t0 = time.time()
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    syn_root = DEFAULT_SCENES_CACHE / "grid_syn"
    real_root = DEFAULT_SCENES_CACHE / "real_matched_16"
    syn_root.mkdir(parents=True, exist_ok=True)
    real_root.mkdir(parents=True, exist_ok=True)

    jobs: List[Dict[str, Any]] = []

    # 1. Synthetic 4-airframes grid: 4 airframes x 3 distances x 3 dh = 36 rows
    rep_payload = {"T100S": 72.0, "T100": 67.0, "T70": 51.0, "Future120": 100.0}
    for d_m in (150.0, 250.0, 350.0):
        for dh_m in (-60.0, 0.0, 60.0):
            sdir = _build_synthetic_mountain_scene(d_m, dh_m, syn_root / f"d{int(d_m)}_dh{int(dh_m)}")
            for af in ("T100S", "T100", "T70", "Future120"):
                jobs.append({
                    "grid_type": "synthetic_4airframes",
                    "record_id": f"SYN_{af}_d{int(d_m)}_dh{int(dh_m)}",
                    "stratum": f"d{int(d_m)}_dh{int(dh_m)}",
                    "scene_dir": str(sdir),
                    "airframe": af,
                    "d_m": d_m,
                    "dh_m": dh_m,
                    "slope_far_deg": 24.0,
                    "elev_base_m": 550.0,
                    "wind_ms": 3.0,
                    "payload_kg": rep_payload[af],
                    "start_soc_pct": 98.0,
                    "seed": 42,
                })

    # 2. Real matched 16 sorties: 8 T100S + 8 T100 with real FABDEM terrain
    df_real16 = _sample_real_matched_16()
    for idx, row in df_real16.iterrows():
        rid = str(row["record_id"])
        sdir = real_root / rid
        if not (sdir / "scene_meta.json").exists():
            build_scene_from_endpoints(
                float(row["base_lon"]),
                float(row["base_lat"]),
                float(row["far_lon"]),
                float(row["far_lat"]),
                scene_id=rid,
                out_dir=sdir,
                pad_m=180.0,
                grid_step_m=5.0,
            )
        jobs.append({
            "grid_type": "real_matched_16",
            "record_id": rid,
            "stratum": str(row["stratum"]),
            "scene_dir": str(sdir),
            "airframe": str(row["airframe"]),
            "d_m": float(row["d_m"]),
            "dh_m": float(row["dh_m"]),
            "slope_far_deg": float(row["slope_far_deg"]),
            "elev_base_m": float(row["elev_base_m"]),
            "wind_ms": float(row["wind_ms"]),
            "payload_kg": float(row["payload_kg"]),
            "start_soc_pct": float(row.get("eval_soc_pct", 70.0)),
            "obs_lap_s": float(row["obs_lap_s"]),
            "obs_lap_pp": float(row["obs_lap_pp"]),
            "seed": 100 + int(idx),
        })

    results: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=int(max_workers)) as ex:
        futs = [ex.submit(_worker_grid_job, j) for j in jobs]
        for fut in as_completed(futs):
            results.append(fut.result())

    df_out = pd.DataFrame(results)
    df_out = df_out.sort_values(["grid_type", "airframe", "d_m", "dh_m"]).reset_index(drop=True)
    df_out.to_csv(out_csv, index=False)
    print(f"[Grid] Wrote {len(df_out)} rows to {out_csv} in {time.time() - t0:.1f}s")
    return df_out
