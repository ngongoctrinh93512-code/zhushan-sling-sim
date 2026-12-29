"""Closed-loop 7-phase mission finite-state machine for slung bamboo transport."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple
import mujoco
import numpy as np

from contracts.schema import CONSTANTS, MJCF_NAMES, SimConfig, SimResult, TelemetryPoint
from .antiswing import AntiSwingController, SwingState
from .se3_controller import SE3Controller, compute_safe_altitude, quat_wxyz_to_rotmat


def _try_import_apply_aerodynamics():
    """Lazily resolve physics.apply_aerodynamics if Agent B's module is present."""
    for mod_name, attr in (
        ("src.physics", "apply_aerodynamics"),
        ("src.physics.aerodynamics", "apply_aerodynamics"),
    ):
        try:
            mod = __import__(mod_name, fromlist=[attr])
            fn = getattr(mod, attr, None)
            if callable(fn):
                return fn
        except Exception:
            continue
    return None


class _RayTerrainQuery:
    """Fallback terrain elevation & slope query (fast hfield lookup or MuJoCo raycasts)."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, terrain_geom_id: int) -> None:
        self.model = model
        self.data = data
        self.terrain_geom_id = int(terrain_geom_id)
        self._vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        self._gid = np.zeros(1, dtype=np.int32)
        self._normal = np.zeros(3, dtype=np.float64)
        self._hf_params = None
        if (
            self.terrain_geom_id >= 0
            and int(model.geom_type[self.terrain_geom_id]) == int(mujoco.mjtGeom.mjGEOM_HFIELD)
        ):
            quat = model.geom_quat[self.terrain_geom_id]
            if abs(float(quat[0])) > 0.9999:
                hfid = int(model.geom_dataid[self.terrain_geom_id])
                nrow = int(model.hfield_nrow[hfid])
                ncol = int(model.hfield_ncol[hfid])
                adr = int(model.hfield_adr[hfid])
                rx, ry, z_scale, _ = [float(v) for v in model.hfield_size[hfid]]
                cx, cy, cz = [float(v) for v in data.geom_xpos[self.terrain_geom_id]]
                grid = model.hfield_data[adr : adr + nrow * ncol].reshape(nrow, ncol) * z_scale + cz
                self._hf_params = (grid, nrow, ncol, cx - rx, cy - ry, (2.0 * rx) / max(ncol - 1, 1), (2.0 * ry) / max(nrow - 1, 1))

    def _raycast_terrain(self, x: float, y: float) -> Tuple[float, np.ndarray]:
        if self._hf_params is not None:
            grid, nrow, ncol, x0, y0, dx, dy = self._hf_params
            fx = float(np.clip((x - x0) / dx, 0.0, ncol - 1.0))
            fy = float(np.clip((y - y0) / dy, 0.0, nrow - 1.0))
            ix0 = min(int(fx), ncol - 2)
            iy0 = min(int(fy), nrow - 2)
            tx = fx - ix0
            ty = fy - iy0
            z00 = float(grid[iy0, ix0])
            z10 = float(grid[iy0, ix0 + 1])
            z01 = float(grid[iy0 + 1, ix0])
            z11 = float(grid[iy0 + 1, ix0 + 1])
            z = (1 - tx) * (1 - ty) * z00 + tx * (1 - ty) * z10 + (1 - tx) * ty * z01 + tx * ty * z11
            dzdx = ((1 - ty) * (z10 - z00) + ty * (z11 - z01)) / max(dx, 1e-6)
            dzdy = ((1 - tx) * (z01 - z00) + tx * (z11 - z10)) / max(dy, 1e-6)
            n = np.array([-dzdx, -dzdy, 1.0], dtype=np.float64)
            n /= float(np.linalg.norm(n))
            return z, n
        if self.terrain_geom_id < 0:
            return 0.0, np.array([0.0, 0.0, 1.0], dtype=np.float64)
        z_start = 5000.0
        for _ in range(12):
            pnt = np.array([float(x), float(y), z_start], dtype=np.float64)
            dist = float(
                mujoco.mj_ray(
                    self.model,
                    self.data,
                    pnt,
                    self._vec,
                    None,
                    True,
                    -1,
                    self._gid,
                    self._normal,
                )
            )
            if dist < 0.0:
                break
            z_hit = z_start - dist
            if int(self._gid[0]) == self.terrain_geom_id:
                return z_hit, self._normal.copy()
            # Step slightly past dynamic bodies (UAV / sling / bundle) along the vertical ray
            z_start = z_hit - 0.05
        return 0.0, np.array([0.0, 0.0, 1.0], dtype=np.float64)

    def get_elevation(self, x: float, y: float) -> float:
        z_hit, _ = self._raycast_terrain(x, y)
        return float(z_hit)

    def get_slope_deg(self, x: float, y: float) -> float:
        _, normal = self._raycast_terrain(x, y)
        nz = float(np.clip(normal[2], -1.0, 1.0))
        return float(np.degrees(np.arccos(abs(nz))))



class _PolylineTracker:
    """Arc-length parameterized 2D polyline pure-pursuit / carrot tracker."""

    def __init__(
        self,
        waypoints: Optional[List[Any]],
        start_xy: np.ndarray,
        end_xy: np.ndarray,
    ) -> None:
        s_xy = np.asarray(start_xy, dtype=np.float64).reshape(2)
        e_xy = np.asarray(end_xy, dtype=np.float64).reshape(2)
        raw: List[np.ndarray] = []
        if waypoints:
            for wp in waypoints:
                arr = np.asarray(wp, dtype=np.float64).ravel()
                if arr.size >= 2:
                    raw.append(arr[:2].copy())

        if not raw:
            pts = [s_xy.copy(), e_xy.copy()]
        else:
            pts: List[np.ndarray] = []
            if float(np.linalg.norm(raw[0] - s_xy)) > 1.0:
                pts.append(s_xy.copy())
            for wp in raw:
                if not pts or float(np.linalg.norm(wp - pts[-1])) > 0.1:
                    pts.append(wp)
            if float(np.linalg.norm(pts[-1] - e_xy)) > 2.0:
                pts.append(e_xy.copy())
            if len(pts) < 2:
                pts = [s_xy.copy(), e_xy.copy()]

        self.pts = np.vstack(pts)
        self.seg_vecs = np.diff(self.pts, axis=0)
        self.seg_lens = np.linalg.norm(self.seg_vecs, axis=1)
        # Filter zero-length degenerate segments if any remain
        valid = self.seg_lens > 1e-6
        if not np.all(valid):
            keep_pts = [self.pts[0]]
            for idx, ok in enumerate(valid):
                if ok:
                    keep_pts.append(self.pts[idx + 1])
            if len(keep_pts) < 2:
                keep_pts = [s_xy.copy(), e_xy.copy()]
            self.pts = np.vstack(keep_pts)
            self.seg_vecs = np.diff(self.pts, axis=0)
            self.seg_lens = np.linalg.norm(self.seg_vecs, axis=1)

        self.seg_units = self.seg_vecs / np.maximum(self.seg_lens[:, None], 1e-9)
        self.cum_s = np.concatenate(([0.0], np.cumsum(self.seg_lens)))
        self.total_len = float(self.cum_s[-1])
        self.end_xy = self.pts[-1].copy()
        self._seg_idx = 0
        self._s_progress = 0.0

    def reset(self) -> None:
        self._seg_idx = 0
        self._s_progress = 0.0

    def _eval_s(self, s_val: float) -> np.ndarray:
        s_clamped = float(np.clip(s_val, 0.0, self.total_len))
        if s_clamped >= self.total_len:
            return self.pts[-1].copy()
        idx = int(np.searchsorted(self.cum_s, s_clamped, side="right") - 1)
        idx = max(0, min(idx, len(self.seg_lens) - 1))
        ds = s_clamped - float(self.cum_s[idx])
        return self.pts[idx] + ds * self.seg_units[idx]

    def query(
        self,
        pos_xy: np.ndarray,
        lookahead_m: float = 10.0,
    ) -> Tuple[np.ndarray, np.ndarray, float, float]:
        """Return (carrot_xy, dir_xy, rem_path_m, corner_speed_scale)."""
        p = np.asarray(pos_xy, dtype=np.float64).reshape(2)
        n_segs = len(self.seg_lens)
        lo = max(0, self._seg_idx - 1)
        hi = min(n_segs, self._seg_idx + 3)

        best_dist2 = float("inf")
        best_seg = self._seg_idx
        best_s = self._s_progress

        for i in range(lo, hi):
            a = self.pts[i]
            v = self.seg_vecs[i]
            l2 = float(self.seg_lens[i] ** 2)
            t = float(np.clip(np.dot(p - a, v) / max(l2, 1e-9), 0.0, 1.0))
            proj = a + t * v
            d2 = float(np.sum((p - proj) ** 2))
            if d2 < best_dist2:
                best_dist2 = d2
                best_seg = i
                best_s = float(self.cum_s[i]) + t * float(self.seg_lens[i])

        # Fallback full search if far off local window
        if best_dist2 > 400.0:
            for i in range(n_segs):
                a = self.pts[i]
                v = self.seg_vecs[i]
                l2 = float(self.seg_lens[i] ** 2)
                t = float(np.clip(np.dot(p - a, v) / max(l2, 1e-9), 0.0, 1.0))
                proj = a + t * v
                d2 = float(np.sum((p - proj) ** 2))
                if d2 < best_dist2:
                    best_dist2 = d2
                    best_seg = i
                    best_s = float(self.cum_s[i]) + t * float(self.seg_lens[i])

        if best_s >= self._s_progress - 2.0:
            self._seg_idx = best_seg
            self._s_progress = max(self._s_progress, best_s)

        rem_path_m = max(0.0, self.total_len - self._s_progress)
        s_carrot = min(self.total_len, self._s_progress + float(lookahead_m))
        carrot_xy = self._eval_s(s_carrot)

        d_vec = carrot_xy - p
        d_norm = float(np.hypot(d_vec[0], d_vec[1]))
        if d_norm > 1e-6:
            dir_xy = d_vec / d_norm
        else:
            dir_xy = self.seg_units[min(self._seg_idx, n_segs - 1)].copy()

        # Soft corner slowdown only for sharp bends (> ~32 deg) within 16m
        speed_scale = 1.0
        for k in range(1, len(self.pts) - 1):
            vk_s = float(self.cum_s[k])
            if self._s_progress - 2.0 <= vk_s <= self._s_progress + 16.0:
                dot_turn = float(np.dot(self.seg_units[k - 1], self.seg_units[k]))
                if dot_turn < 0.92:
                    s_k = max(0.55, 0.55 + 0.45 * max(dot_turn, 0.0) / 0.92)
                    speed_scale = min(speed_scale, s_k)

        return carrot_xy, dir_xy, rem_path_m, speed_scale


class MissionRunner:
    """Executes the full closed-loop pickup, transport, release, and landing mission."""

    PHASES = (
        "TAKEOFF_A",
        "CRUISE_TO_B",
        "DESCEND_HOOK_B",
        "LIFT_OFF_B",
        "CLIMB_CRUISE_TO_A",
        "SETTLE_RELEASE_A",
        "LAND_A",
    )

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        scene_meta: Optional[Dict[str, Any]],
        config: SimConfig,
        terrain_query: Any = None,
        wind_field: Any = None,
        propulsion: Any = None,
        waypoints_to_B: Optional[List[Sequence[float]]] = None,
        waypoints_to_A: Optional[List[Sequence[float]]] = None,
    ) -> None:
        self.model = model
        self.data = data
        self.scene_meta = dict(scene_meta or {})
        self.config = config
        self.wind_field = wind_field
        self.propulsion = propulsion
        self._apply_aero_fn = _try_import_apply_aerodynamics()

        mujoco.mj_forward(self.model, self.data)

        # Resolve MJCF entity IDs from contract naming
        self.uav_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, MJCF_NAMES["uav_body"])
        self.hook_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, MJCF_NAMES["hook_body"])
        self.bundle_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, MJCF_NAMES["payload_body"])
        self.seg0_body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, f"{MJCF_NAMES['sling_prefix']}0"
        )
        self.sling_body_ids: List[int] = []
        for i in range(max(int(config.sling_segments), 16)):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{MJCF_NAMES['sling_prefix']}{i}")
            if bid < 0:
                break
            self.sling_body_ids.append(bid)

        self.uav_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, MJCF_NAMES["uav_joint"])
        self.uav_qpos_adr = int(model.jnt_qposadr[self.uav_jnt_id])
        self.uav_dof_adr = int(model.jnt_dofadr[self.uav_jnt_id])

        self.bundle_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, MJCF_NAMES["payload_joint"])
        self.bundle_qpos_adr = int(model.jnt_qposadr[self.bundle_jnt_id])
        self.bundle_dof_adr = int(model.jnt_dofadr[self.bundle_jnt_id])

        self.pad_A_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, MJCF_NAMES["site_A"])
        self.pad_B_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, MJCF_NAMES["site_B"])
        self.uav_center_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, MJCF_NAMES["uav_center"])
        self.hook_top_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, MJCF_NAMES["hook_top"])
        self.hook_tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, MJCF_NAMES["hook_site"])
        self.bundle_attach_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, MJCF_NAMES["payload_attach"])

        self.hook_weld_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, MJCF_NAMES["hook_weld"])
        self.ground_rest_weld_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "ground_rest_weld")
        self.terrain_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, MJCF_NAMES["terrain_geom"])

        self.actuator_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            for name in MJCF_NAMES["actuators"]
        ]

        # Terrain query fallback
        if terrain_query is not None:
            self.terrain_query = terrain_query
        else:
            self.terrain_query = _RayTerrainQuery(self.model, self.data, self.terrain_geom_id)

        # Pad coordinates and optional polyline waypoints
        self.pad_A_pos = self.data.site_xpos[self.pad_A_id].copy() if self.pad_A_id >= 0 else np.zeros(3)
        self.pad_B_pos = self.data.site_xpos[self.pad_B_id].copy() if self.pad_B_id >= 0 else np.array([250.0, 0.0, 0.0])
        self.waypoints_to_B = waypoints_to_B
        self.waypoints_to_A = waypoints_to_A

        # Effective masses from MjModel (includes sling subtree when unloaded)
        if self.uav_body_id >= 0:
            self.m_unloaded_kg = float(model.body_subtreemass[self.uav_body_id])
        else:
            self.m_unloaded_kg = float(config.m_uav_kg)
        if self.bundle_body_id >= 0:
            self.m_payload_kg = float(model.body_mass[self.bundle_body_id])
        else:
            self.m_payload_kg = float(config.m_payload_kg)
        self.m_loaded_kg = self.m_unloaded_kg + self.m_payload_kg

        # Controllers
        self.se3 = SE3Controller(config)
        if self.uav_body_id >= 0:
            self.se3.set_inertia(model.body_inertia[self.uav_body_id])
        self.antiswing = AntiSwingController(config)

        # Scratch velocity array for mj_objectVelocity
        self._obj_vel6 = np.zeros(6, dtype=np.float64)

    def _get_uav_state(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        qpos = self.data.qpos[self.uav_qpos_adr : self.uav_qpos_adr + 7]
        qvel = self.data.qvel[self.uav_dof_adr : self.uav_dof_adr + 6]
        return qpos[:3].copy(), qpos[3:7].copy(), qvel[:3].copy(), qvel[3:6].copy()

    def _get_site_pos_vel(self, site_id: int, fallback_body_id: int) -> Tuple[np.ndarray, np.ndarray]:
        if site_id >= 0:
            pos = self.data.site_xpos[site_id].copy()
            mujoco.mj_objectVelocity(
                self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, site_id, self._obj_vel6, 0
            )
            vel = self._obj_vel6[3:6].copy()
            return pos, vel
        pos = self.data.xpos[fallback_body_id].copy()
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, fallback_body_id, self._obj_vel6, 0
        )
        vel = self._obj_vel6[3:6].copy()
        return pos, vel

    def _get_body_pos_vel(self, body_id: int) -> Tuple[np.ndarray, np.ndarray]:
        pos = self.data.xpos[body_id].copy()
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, body_id, self._obj_vel6, 0
        )
        vel = self._obj_vel6[3:6].copy()
        return pos, vel

    def _ground_z(self, x: float, y: float) -> float:
        return float(self.terrain_query.get_elevation(float(x), float(y)))

    def _corridor_altitude(self, x: float, y: float, dir_xy: np.ndarray, extra_guard: float = 0.0) -> float:
        z_max = compute_safe_altitude(x, y, self.terrain_query, self.config.cruise_clearance_m)
        for look_m in (5.0, 10.0, 18.0, 28.0, 42.0, 58.0):
            lx = x + look_m * float(dir_xy[0])
            ly = y + look_m * float(dir_xy[1])
            z_max = max(z_max, compute_safe_altitude(lx, ly, self.terrain_query, self.config.cruise_clearance_m))
        return max(z_max, extra_guard)

    def _sample_fallback_wind(self, t: float) -> np.ndarray:
        if self.wind_field is not None:
            for attr in ("get_wind", "sample", "sample_wind"):
                if hasattr(self.wind_field, attr):
                    return np.asarray(getattr(self.wind_field, attr)(0.0, 0.0, 0.0, t), dtype=np.float64).reshape(3)
            if callable(self.wind_field):
                return np.asarray(self.wind_field(0.0, 0.0, 0.0, t), dtype=np.float64).reshape(3)

        w_spd = float(self.config.wind_speed_ms)
        g_amp = float(self.config.gust_amp_ms)
        if w_spd == 0.0 and g_amp == 0.0:
            return np.zeros(3, dtype=np.float64)
        dir_rad = float(np.deg2rad(self.config.wind_dir_deg))
        gust = g_amp * np.sin(2.0 * np.pi * 0.25 * t) if g_amp != 0.0 else 0.0
        mag = w_spd + gust
        return np.array([mag * np.cos(dir_rad), mag * np.sin(dir_rad), 0.0], dtype=np.float64)

    def _apply_aero(self, t: float) -> None:
        self.data.xfrc_applied[:] = 0.0
        if self.wind_field is not None:
            if self._apply_aero_fn is not None and hasattr(self.wind_field, "sample_wind"):
                self._apply_aero_fn(self.model, self.data, self.wind_field, self.terrain_query, t)
                return
            if hasattr(self.wind_field, "apply_aerodynamics"):
                self.wind_field.apply_aerodynamics(self.model, self.data, self.terrain_query, t)
                return
            if hasattr(self.wind_field, "apply"):
                self.wind_field.apply(self.model, self.data, self.terrain_query, t)
                return

        # Default quadratic aerodynamic drag model using config wind / fallback wind_field
        rho = float(CONSTANTS["rho_air"])
        wind_base = self._sample_fallback_wind(t)

        def _apply_drag(body_id: int, cda_vec: np.ndarray) -> None:
            if body_id < 0:
                return
            pos, vel = self._get_body_pos_vel(body_id)
            if self.wind_field is not None:
                for attr in ("get_wind", "sample", "sample_wind"):
                    if hasattr(self.wind_field, attr):
                        w = np.asarray(getattr(self.wind_field, attr)(pos[0], pos[1], pos[2], t), dtype=np.float64).reshape(3)
                        break
                else:
                    w = self.wind_field(pos[0], pos[1], pos[2], t) if callable(self.wind_field) else wind_base
                    w = np.asarray(w, dtype=np.float64).reshape(3)
            else:
                w = wind_base
            v_rel = w - vel
            speed = float(np.linalg.norm(v_rel))
            if speed > 1e-6:
                force = 0.5 * rho * cda_vec * speed * v_rel
                self.data.xfrc_applied[body_id, :3] = force

        _apply_drag(self.uav_body_id, np.array([0.85, 0.85, 1.4], dtype=np.float64))
        _apply_drag(self.bundle_body_id, np.array([0.75, 0.75, 0.65], dtype=np.float64))
        _apply_drag(self.hook_body_id, np.array([0.025, 0.025, 0.025], dtype=np.float64))
        for bid in self.sling_body_ids:
            _apply_drag(bid, np.array([0.015, 0.015, 0.005], dtype=np.float64))

    def _step_propulsion(
        self,
        thrust_cmd: float,
        torque_cmd: np.ndarray,
        uav_vel: np.ndarray,
        dt: float,
        is_loaded: bool,
    ) -> Tuple[float, float]:
        """Apply actuator controls and return (power_kW, delta_energy_Wh)."""
        if self.propulsion is not None and hasattr(self.propulsion, "step_actuators_and_power"):
            res = self.propulsion.step_actuators_and_power(
                self.model, self.data, float(thrust_cmd), torque_cmd, float(dt), bool(is_loaded)
            )
            if isinstance(res, dict):
                p_kw = float(res.get("power_kW", res.get("power_kw", 0.0)))
                d_wh = float(res.get("delta_energy_Wh", p_kw * (dt / 3.6)))
                return p_kw, d_wh
            if isinstance(res, (tuple, list)) and len(res) >= 1:
                p_kw = float(res[0])
                d_wh = float(res[1]) if len(res) >= 2 and float(res[1]) < 5.0 else p_kw * (dt / 3.6)
                return p_kw, d_wh
            if isinstance(res, (int, float)):
                p_kw = float(res)
                return p_kw, p_kw * (dt / 3.6)

        # Fallback: directly drive act_fz, act_tx, act_ty, act_tz
        cmds = [float(thrust_cmd), float(torque_cmd[0]), float(torque_cmd[1]), float(torque_cmd[2])]
        for idx, aid in enumerate(self.actuator_ids):
            if aid >= 0:
                val = cmds[idx]
                if self.model.actuator_ctrllimited[aid]:
                    lo, hi = self.model.actuator_ctrlrange[aid]
                    val = float(np.clip(val, lo, hi))
                self.data.ctrl[aid] = val

        # Momentum-theory + Glauert translational-lift fallback power model
        rho = float(CONSTANTS["rho_air"])
        a_disk = 7.45
        t_pos = max(float(thrust_cmd), 0.0)
        v_air = float(np.linalg.norm(uav_vel))
        v_h = np.sqrt(t_pos / (2.0 * rho * a_disk)) if t_pos > 1e-3 else 0.0
        v_i = (v_h * v_h) / max(np.hypot(v_air, v_h), 1e-3)
        p_ind_w = t_pos * v_i
        p_prof_w = 2800.0
        p_para_w = 0.5 * rho * 0.65 * (v_air**3)
        eta = 0.845
        p_kw = float((p_ind_w + p_prof_w + p_para_w) / (1000.0 * eta))
        d_wh = p_kw * (dt / 3.6)
        return p_kw, d_wh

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
        """Advance smooth rate- and acceleration-limited reference trajectory."""
        new_pos = pos.copy()
        new_vel = vel.copy()
        acc = np.zeros(3, dtype=np.float64)

        # Horizontal 2D pursuit with smooth stopping distance based on remaining path arc length
        d_xy = target_pos[:2] - pos[:2]
        dist_xy = float(np.hypot(d_xy[0], d_xy[1]))
        stop_dist = dist_xy if rem_path_m is None else max(float(rem_path_m), 0.0)
        if dist_xy > 1e-4:
            u_xy = d_xy / dist_xy
            v_stop = np.sqrt(2.0 * max_decel_xy * stop_dist)
            v_des_mag = min(max_speed_xy, v_stop)
            # Smooth linear snap inside final 0.3 m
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

        # Vertical 1D smooth ramp
        dz = float(target_pos[2] - pos[2])
        vz_stop = np.sign(dz) * np.sqrt(2.0 * az_max * abs(dz)) if abs(dz) > 1e-4 else 0.0
        if abs(dz) < 0.25:
            vz_stop = float(np.clip(2.2 * dz, vz_min, vz_max))
        vz_des = float(np.clip(vz_stop, vz_min, vz_max))
        dv_z = float(np.clip(vz_des - vel[2], -az_max * dt, az_max * dt))
        new_vel[2] = vel[2] + dv_z
        acc[2] = dv_z / max(dt, 1e-6)
        new_pos[2] = pos[2] + 0.5 * (vel[2] + new_vel[2]) * dt

        return new_pos, new_vel, acc

    def run(self) -> SimResult:
        """Execute full closed-loop mission simulation and return SimResult."""
        dt = float(self.model.opt.timestep) if self.model.opt.timestep > 0 else float(self.config.dt)
        telemetry_period = 1.0 / max(float(self.config.telemetry_hz), 1.0)
        next_tel_t = 0.0

        # Ensure hook_weld starts deactivated
        if self.hook_weld_id >= 0:
            self.data.eq_active[self.hook_weld_id] = 0
        if self.ground_rest_weld_id >= 0:
            self.data.eq_active[self.ground_rest_weld_id] = 1
        mujoco.mj_forward(self.model, self.data)

        uav_pos, uav_quat, uav_vel, uav_angvel = self._get_uav_state()
        ref_pos = uav_pos.copy()
        ref_vel = np.zeros(3, dtype=np.float64)
        ref_acc = np.zeros(3, dtype=np.float64)

        phase = "TAKEOFF_A"
        phase_t = 0.0
        is_loaded = False
        m_eff = self.m_unloaded_kg
        m_eff_release_start = self.m_loaded_kg

        # Sub-state helpers
        hook_substage = "APPROACH_HOVER"
        hook_dwell_timer = 0.0
        hook_time_s = 0.0
        uav_to_hook_dz = float(self.config.sling_length_m) + 0.35
        hook_bias_xy = np.zeros(2, dtype=np.float64)

        settle_substage = "WAIT_SETTLE"
        settle_calm_timer = 0.0
        release_dwell_timer = 0.0
        uav_to_bundle_dz = float(self.config.sling_length_m) + 0.55

        land_substage = "CLEAR_HOOK"
        land_calm_timer = 0.0

        # Wind-offset trim integrator during precision hover phases
        hover_trim_xy = np.zeros(2, dtype=np.float64)
        bundle_init_pos, _ = self._get_body_pos_vel(self.bundle_body_id)
        end_B_default = bundle_init_pos[:2] if self.waypoints_to_B is None else self.pad_B_pos[:2]
        poly_to_B = _PolylineTracker(self.waypoints_to_B, self.pad_A_pos[:2], end_B_default)
        poly_to_A = _PolylineTracker(self.waypoints_to_A, self.pad_B_pos[:2], self.pad_A_pos[:2])

        # Telemetry & summary accumulators
        telemetry: List[Dict[str, Any]] = []
        total_energy_Wh = 0.0
        max_swing_deg = 0.0
        loaded_max_swing_deg = 0.0
        swing_sq_sum = 0.0
        swing_count = 0
        max_tension_N = 0.0
        min_bundle_clearance_m = float("inf")
        collision_count = 0
        delivery_error_m = float("inf")

        success = False
        failure_reason = ""
        t = 0.0
        usable_wh = float(CONSTANTS["battery_usable_kwh"]) * 1000.0
        total_batt_wh = float(CONSTANTS["battery_kwh"]) * 1000.0

        while t <= float(self.config.max_time_s):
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

            # Check attitude flip (> 65 deg)
            R_uav = quat_wxyz_to_rotmat(uav_quat)
            tilt_deg = float(np.degrees(np.arccos(np.clip(R_uav[2, 2], -1.0, 1.0))))
            if tilt_deg > 65.0:
                failure_reason = "attitude_flip"
                break

            # Safety checks in cruise / airborne flight
            if phase in ("CRUISE_TO_B", "CLIMB_CRUISE_TO_A") and uav_agl < 0.25:
                failure_reason = "uav_terrain_crash"
                break

            if phase == "CLIMB_CRUISE_TO_A":
                min_bundle_clearance_m = min(min_bundle_clearance_m, bundle_agl)
                if bundle_agl < 0.20:
                    collision_count += 1
                    failure_reason = "bundle_terrain_collision"
                    break
            elif phase == "SETTLE_RELEASE_A" and settle_substage == "WAIT_SETTLE":
                min_bundle_clearance_m = min(min_bundle_clearance_m, bundle_agl)

            # Choose tracked suspended load for swing calculation
            if is_loaded:
                load_pos, load_vel = bundle_pos, bundle_vel
            else:
                load_pos, load_vel = hook_tip_pos, hook_tip_vel

            # Active damping fade-out near ground during touchdown
            damping_weight = 1.0
            if phase == "SETTLE_RELEASE_A":
                if settle_substage == "DESCEND_RELEASE":
                    damping_weight = float(np.clip((bundle_agl - 0.5) / 1.0, 0.0, 1.0))
                elif settle_substage == "DWELL_RELEASE":
                    damping_weight = 0.0

            # Compute FSM references and phase transitions
            extra_acc_trim = np.zeros(2, dtype=np.float64)

            if phase == "TAKEOFF_A":
                target_z = max(float(self.pad_A_pos[2]), self._ground_z(self.pad_A_pos[0], self.pad_A_pos[1])) + float(self.config.cruise_clearance_m)
                target_pos = np.array([self.pad_A_pos[0], self.pad_A_pos[1], target_z], dtype=np.float64)
                ref_pos, ref_vel, ref_acc = self._advance_pos_vel(
                    ref_pos, ref_vel, target_pos, 3.0, 2.0, 2.0, -2.5, 4.0, 3.0, dt
                )
                horiz_err = float(np.hypot(uav_pos[0] - target_pos[0], uav_pos[1] - target_pos[1]))
                if uav_pos[2] >= target_z - 0.6 and abs(uav_vel[2]) < 0.8 and horiz_err < 0.8:
                    phase = "CRUISE_TO_B"
                    phase_t = 0.0
                    poly_to_B.reset()

            elif phase == "CRUISE_TO_B":
                carrot_xy, dir_xy, rem_path_m, spd_scale = poly_to_B.query(ref_pos[:2], lookahead_m=11.0)
                end_B_xy = bundle_pos[:2].copy() if (self.waypoints_to_B is None or rem_path_m < 6.0) else poly_to_B.end_xy
                if rem_path_m < 6.0:
                    carrot_xy = end_B_xy
                    rem_eff = float(np.hypot(end_B_xy[0] - ref_pos[0], end_B_xy[1] - ref_pos[1]))
                else:
                    rem_eff = rem_path_m
                z_corr = self._corridor_altitude(ref_pos[0], ref_pos[1], dir_xy)
                z_hover_B = max(
                    float(bundle_pos[2]) + float(self.config.sling_length_m) + 3.0,
                    self._ground_z(ref_pos[0], ref_pos[1]) + float(self.config.sling_length_m) + 2.5,
                )
                blend = float(np.clip(1.0 - (rem_eff - 6.0) / 18.0, 0.0, 1.0)) if rem_eff < 24.0 else 0.0
                z_target = (1.0 - blend) * z_corr + blend * z_hover_B
                z_gap = max(0.0, z_target - float(uav_pos[2]))
                climb_throttle = 1.0 / (1.0 + 0.08 * z_gap) if uav_agl < float(self.config.cruise_clearance_m) + 2.0 else 1.0
                v_xy_cb = float(self.config.cruise_speed_ms) * spd_scale * max(0.35, climb_throttle)
                target_pos = np.array([carrot_xy[0], carrot_xy[1], z_target], dtype=np.float64)
                ref_pos, ref_vel, ref_acc = self._advance_pos_vel(
                    ref_pos,
                    ref_vel,
                    target_pos,
                    v_xy_cb,
                    2.8,
                    2.2,
                    -4.0,
                    7.5,
                    4.5,
                    dt,
                    rem_path_m=rem_eff,
                )
                uav_rem = float(np.hypot(uav_pos[0] - end_B_xy[0], uav_pos[1] - end_B_xy[1]))
                uav_hspd = float(np.hypot(uav_vel[0], uav_vel[1]))
                if rem_eff < 0.5 and uav_rem < 1.2 and uav_hspd < 1.0:
                    phase = "DESCEND_HOOK_B"
                    phase_t = 0.0
                    hook_substage = "APPROACH_HOVER"
                    hook_dwell_timer = 0.0
                    hover_trim_xy[:] = 0.0
                    hook_bias_xy[:] = 0.0

            elif phase == "DESCEND_HOOK_B":
                hook_time_s += dt
                raw_hook_err_xy = bundle_attach_pos[:2] - hook_tip_pos[:2]
                # Pole-placed hook swing stabilizer + slow DC wind-blowback integrator
                hook_sw = self.antiswing.compute_swing_state(
                    hook_top_pos, hook_top_vel, hook_tip_pos, hook_tip_vel, dt
                )
                hook_damp_xy = np.clip(
                    np.array([
                        3.0 * hook_sw.theta_x - 12.0 * hook_sw.dtheta_x,
                        3.0 * hook_sw.theta_y - 12.0 * hook_sw.dtheta_y,
                    ]),
                    -2.5,
                    2.5,
                )
                hook_bias_xy = np.clip(hook_bias_xy + 0.22 * raw_hook_err_xy * dt, -2.5, 2.5)
                extra_acc_trim = hook_damp_xy

                if hook_substage == "APPROACH_HOVER":
                    z_wait = float(bundle_pos[2]) + float(self.config.sling_length_m) + 2.2
                    target_pos = np.array(
                        [bundle_attach_pos[0] + hook_bias_xy[0], bundle_attach_pos[1] + hook_bias_xy[1], z_wait],
                        dtype=np.float64,
                    )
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
                    if (tip_horiz < 1.85 and tip_dz < 1.35 and float(np.linalg.norm(uav_vel)) < 1.2) or (uav_horiz_b < 2.2 and phase_t > 10.0):
                        hook_dwell_timer += dt
                    elif tip_horiz > 2.8:
                        hook_dwell_timer = max(0.0, hook_dwell_timer - 0.25 * dt)

                    if hook_dwell_timer >= float(self.config.hook_dwell_s):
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

            elif phase == "LIFT_OFF_B":
                # Smoothly ramp m_eff over 0.8s so lift-off avoids violent vertical shock
                ramp = min(1.0, phase_t / 0.8)
                m_eff = self.m_unloaded_kg + ramp * self.m_payload_kg
                z_lift = max(
                    bundle_ground_z + float(self.config.sling_length_m) + 6.5,
                    uav_ground_z + float(self.config.cruise_clearance_m) + 1.5,
                )
                vz_cap = 1.0 + 1.8 * min(1.0, phase_t / 1.0)
                target_pos = np.array([ref_pos[0], ref_pos[1], z_lift], dtype=np.float64)
                ref_pos, ref_vel, ref_acc = self._advance_pos_vel(
                    ref_pos, ref_vel, target_pos, 1.0, 1.0, 1.0, -1.0, vz_cap, 2.5, dt
                )
                if bundle_agl >= 5.0 and uav_agl >= float(self.config.cruise_clearance_m) - 0.5:
                    m_eff = self.m_loaded_kg
                    phase = "CLIMB_CRUISE_TO_A"
                    phase_t = 0.0
                    poly_to_A = _PolylineTracker(self.waypoints_to_A, ref_pos[:2], self.pad_A_pos[:2])
                    self.antiswing.reset(ref_pos[:2])

            elif phase == "CLIMB_CRUISE_TO_A":
                m_eff = self.m_loaded_kg
                carrot_xy, dir_xy, rem_path_m, spd_scale = poly_to_A.query(ref_pos[:2], lookahead_m=11.0)
                end_A_xy = poly_to_A.end_xy
                if rem_path_m < 4.0:
                    carrot_xy = end_A_xy
                    rem_eff = float(np.hypot(end_A_xy[0] - ref_pos[0], end_A_xy[1] - ref_pos[1]))
                else:
                    rem_eff = rem_path_m

                # Guard both UAV ahead corridor and current trailing bundle clearance
                z_uav_guard = self._ground_z(uav_pos[0], uav_pos[1]) + float(self.config.cruise_clearance_m)
                z_bundle_guard = bundle_ground_z + float(self.config.sling_length_m) + 6.2
                z_target = self._corridor_altitude(
                    ref_pos[0], ref_pos[1], dir_xy, extra_guard=max(z_uav_guard, z_bundle_guard)
                )
                z_gap = max(0.0, z_target - float(uav_pos[2]))
                climb_throttle = 1.0 / (1.0 + 0.08 * z_gap) if uav_agl < float(self.config.cruise_clearance_m) + 2.0 else 1.0
                v_xy_ca = float(self.config.cruise_speed_ms) * spd_scale * max(0.35, climb_throttle)
                target_pos = np.array([carrot_xy[0], carrot_xy[1], z_target], dtype=np.float64)
                ref_pos, ref_vel, ref_acc = self._advance_pos_vel(
                    ref_pos,
                    ref_vel,
                    target_pos,
                    v_xy_ca,
                    2.8,
                    2.4,
                    -4.0,
                    7.5,
                    5.0,
                    dt,
                    rem_path_m=rem_eff,
                )
                uav_rem = float(np.hypot(uav_pos[0] - end_A_xy[0], uav_pos[1] - end_A_xy[1]))
                if rem_eff < 0.35 and uav_rem < 6.0:
                    phase = "SETTLE_RELEASE_A"
                    phase_t = 0.0
                    settle_substage = "WAIT_SETTLE"
                    settle_calm_timer = 0.0
                    release_dwell_timer = 0.0
                    hover_trim_xy[:] = 0.0

            elif phase == "SETTLE_RELEASE_A":
                # Gentle hover trim to hold pad_A under steady crosswind
                uav_err_xy = self.pad_A_pos[:2] - uav_pos[:2]
                if settle_substage in ("WAIT_SETTLE", "DESCEND_RELEASE"):
                    hover_trim_xy = np.clip(hover_trim_xy + 0.25 * uav_err_xy * dt, -1.5, 1.5)
                    extra_acc_trim = hover_trim_xy.copy()

                pad_A_gz = max(float(self.pad_A_pos[2]), self._ground_z(self.pad_A_pos[0], self.pad_A_pos[1]))
                if settle_substage == "WAIT_SETTLE":
                    m_eff = self.m_loaded_kg
                    z_hold = pad_A_gz + float(self.config.cruise_clearance_m)
                    target_pos = np.array([self.pad_A_pos[0], self.pad_A_pos[1], z_hold], dtype=np.float64)
                    ref_pos, ref_vel, ref_acc = self._advance_pos_vel(
                        ref_pos, ref_vel, target_pos, 3.0, 1.5, 1.5, -2.5, 3.5, 3.0, dt
                    )
                    horiz_err = float(np.hypot(uav_pos[0] - self.pad_A_pos[0], uav_pos[1] - self.pad_A_pos[1]))
                    # Preliminary swing angle check (evaluated before step update)
                    pre_swing = self.antiswing.compute_swing_state(
                        hook_top_pos, hook_top_vel, load_pos, load_vel, dt
                    )
                    eq_deg = float(np.degrees(np.hypot(self.antiswing._theta_aero_est[0], self.antiswing._theta_aero_est[1])))
                    dtheta_norm = float(np.hypot(pre_swing.dtheta_x, pre_swing.dtheta_y))
                    if horiz_err < 1.4 and dtheta_norm < 0.12 and abs(pre_swing.swing_deg - eq_deg) < 4.5:
                        settle_calm_timer += dt
                    else:
                        settle_calm_timer = 0.0

                    if settle_calm_timer >= 0.60 or phase_t >= 10.0:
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
                    z_touch = pad_A_gz + uav_to_bundle_dz + 0.10
                    target_pos = np.array([self.pad_A_pos[0], self.pad_A_pos[1], z_touch], dtype=np.float64)
                    vz_down = -1.2 if bundle_agl > 2.0 else -0.45
                    ref_pos, ref_vel, ref_acc = self._advance_pos_vel(
                        ref_pos, ref_vel, target_pos, 1.5, 1.0, 1.2, vz_down, 1.0, 2.0, dt
                    )
                    if (bundle_agl < 0.75 and abs(bundle_vel[2]) < 0.45) or bundle_agl < 0.45:
                        settle_substage = "DWELL_RELEASE"
                        phase_t = 0.0
                        release_dwell_timer = 0.0
                        m_eff_release_start = m_eff
                        # Lock reference slightly slack so bundle rests solidly on pad_A
                        ref_pos[2] = min(float(ref_pos[2]), pad_A_gz + uav_to_bundle_dz + 0.08)
                        ref_vel[:] = 0.0

                else:  # DWELL_RELEASE
                    ramp_down = min(1.0, phase_t / 0.5)
                    m_eff = m_eff_release_start + ramp_down * (self.m_unloaded_kg - m_eff_release_start)
                    z_slack = pad_A_gz + uav_to_bundle_dz + 0.08
                    target_pos = np.array([self.pad_A_pos[0], self.pad_A_pos[1], z_slack], dtype=np.float64)
                    ref_pos, ref_vel, ref_acc = self._advance_pos_vel(
                        ref_pos, ref_vel, target_pos, 1.0, 1.0, 1.0, -0.5, 0.5, 1.5, dt
                    )
                    release_dwell_timer += dt
                    if release_dwell_timer >= float(self.config.release_dwell_s):
                        delivery_error_m = float(
                            np.hypot(bundle_pos[0] - self.pad_A_pos[0], bundle_pos[1] - self.pad_A_pos[1])
                        )
                        if self.hook_weld_id >= 0:
                            self.data.eq_active[self.hook_weld_id] = 0
                        is_loaded = False
                        m_eff = self.m_unloaded_kg
                        phase = "LAND_A"
                        phase_t = 0.0
                        land_substage = "CLEAR_HOOK"
                        land_calm_timer = 0.0

            elif phase == "LAND_A":
                m_eff = self.m_unloaded_kg
                pad_A_gz = max(float(self.pad_A_pos[2]), self._ground_z(self.pad_A_pos[0], self.pad_A_pos[1]))
                if land_substage == "CLEAR_HOOK":
                    z_clear = pad_A_gz + float(self.config.sling_length_m) + 2.5
                    target_pos = np.array([self.pad_A_pos[0], self.pad_A_pos[1], z_clear], dtype=np.float64)
                    ref_pos, ref_vel, ref_acc = self._advance_pos_vel(
                        ref_pos, ref_vel, target_pos, 1.5, 1.0, 1.0, -1.0, 2.0, 2.5, dt
                    )
                    if hook_tip_pos[2] > bundle_pos[2] + 1.4 or phase_t > 2.0:
                        land_substage = "DESCEND_PAD"
                        phase_t = 0.0
                else:
                    # Shift slightly beside released bundle (0.0 or small offset) and land cleanly on pad_A
                    z_land = pad_A_gz + 0.30
                    target_pos = np.array([self.pad_A_pos[0], self.pad_A_pos[1], z_land], dtype=np.float64)
                    vz_down = -1.8 if uav_agl > 3.0 else -0.65
                    ref_pos, ref_vel, ref_acc = self._advance_pos_vel(
                        ref_pos, ref_vel, target_pos, 1.5, 1.0, 1.0, vz_down, 1.0, 2.5, dt
                    )
                    if uav_agl < 1.25 and abs(uav_vel[2]) < 0.35 and phase_t > 2.0:
                        land_calm_timer += dt
                    else:
                        land_calm_timer = 0.0
                    if land_calm_timer >= 0.45:
                        success = True
                        break

            # Run AntiSwing controller (ZVD shaping + active damping when loaded)
            swing_state, p_cmd, v_cmd, a_cmd, extra_xy = self.antiswing.step(
                hook_top_pos,
                hook_top_vel,
                load_pos,
                load_vel,
                ref_pos,
                ref_vel,
                ref_acc,
                dt,
                is_loaded=is_loaded,
                damping_weight=damping_weight,
            )

            # Combine anti-swing acceleration with optional hover trim feedforward
            a_cmd_total = a_cmd + np.array([extra_acc_trim[0], extra_acc_trim[1], 0.0], dtype=np.float64)

            # Geometric SE(3) control
            thrust_N, torque_Nm = self.se3.compute_control(
                uav_pos,
                uav_quat,
                uav_vel,
                uav_angvel,
                p_cmd,
                v_cmd,
                a_cmd_total,
                yaw_des=0.0,
                m_eff_kg=m_eff,
                extra_acc_xy=extra_xy,
            )

            # Apply aerodynamic forces & step propulsion/actuators
            self._apply_aero(t)
            power_kW, delta_wh = self._step_propulsion(thrust_N, torque_Nm, uav_vel, dt, is_loaded)
            total_energy_Wh += delta_wh

            # Step MuJoCo physics
            mujoco.mj_step(self.model, self.data)
            t += dt
            phase_t += dt

            # Track airborne swing statistics
            load_airborne = (
                (is_loaded and bundle_agl > 0.65 and phase in ("LIFT_OFF_B", "CLIMB_CRUISE_TO_A", "SETTLE_RELEASE_A"))
                or (not is_loaded and hook_agl > 0.65 and phase in ("TAKEOFF_A", "CRUISE_TO_B"))
            )
            if load_airborne:
                max_swing_deg = max(max_swing_deg, swing_state.swing_deg)
                swing_sq_sum += swing_state.swing_deg ** 2
                swing_count += 1
                if is_loaded:
                    loaded_max_swing_deg = max(loaded_max_swing_deg, swing_state.swing_deg)

            # Sample telemetry & constraint tension at telemetry_hz
            if t + 1e-9 >= next_tel_t:
                tension_N = self._compute_tension_N()
                max_tension_N = max(max_tension_N, tension_N)
                min_clr = min(uav_agl, bundle_agl) if is_loaded else min(uav_agl, hook_agl)
                soc = max(0.0, 1.0 - total_energy_Wh / total_batt_wh)
                tp = TelemetryPoint(
                    t=float(t),
                    phase=phase,
                    uav_pos=[float(v) for v in uav_pos],
                    uav_quat=[float(v) for v in uav_quat],
                    uav_vel=[float(v) for v in uav_vel],
                    bundle_pos=[float(v) for v in bundle_pos],
                    swing_deg=float(swing_state.swing_deg),
                    tension_N=float(tension_N),
                    thrust_N=float(thrust_N),
                    power_kW=float(power_kW),
                    energy_Wh=float(total_energy_Wh),
                    soc=float(soc),
                    min_clearance_m=float(min_clr),
                    collision_flag=bool(phase == "CLIMB_CRUISE_TO_A" and bundle_agl < 0.20),
                )
                telemetry.append(asdict(tp))
                next_tel_t += telemetry_period

        if not success and not failure_reason:
            failure_reason = "timeout"

        if not np.isfinite(delivery_error_m):
            bundle_pos, _ = self._get_body_pos_vel(self.bundle_body_id)
            delivery_error_m = float(np.hypot(bundle_pos[0] - self.pad_A_pos[0], bundle_pos[1] - self.pad_A_pos[1]))

        if not np.isfinite(min_bundle_clearance_m):
            min_bundle_clearance_m = 0.0

        rms_swing_deg = float(np.sqrt(swing_sq_sum / swing_count)) if swing_count > 0 else 0.0
        cycle_time_s = float(t)
        flight_time_s = max(0.0, cycle_time_s - hook_time_s)
        mean_power_kW = float(total_energy_Wh / (cycle_time_s / 3.6)) if cycle_time_s > 0.0 else 0.0
        laps_per_battery = float(usable_wh / total_energy_Wh) if total_energy_Wh > 0.0 else 0.0

        return SimResult(
            scene_id=str(self.scene_meta.get("scene_id", "unknown")),
            success=bool(success),
            failure_reason=failure_reason,
            control_mode=str(self.config.control_mode),
            cycle_time_s=cycle_time_s,
            flight_time_s=flight_time_s,
            hook_time_s=float(hook_time_s),
            max_swing_deg=float(max_swing_deg),
            rms_swing_deg=rms_swing_deg,
            loaded_max_swing_deg=float(loaded_max_swing_deg),
            max_tension_N=float(max_tension_N),
            mean_power_kW=mean_power_kW,
            total_energy_Wh=float(total_energy_Wh),
            laps_per_battery=laps_per_battery,
            min_bundle_clearance_m=float(min_bundle_clearance_m),
            collision_count=int(collision_count),
            delivery_error_m=float(delivery_error_m),
            telemetry=telemetry,
        )
