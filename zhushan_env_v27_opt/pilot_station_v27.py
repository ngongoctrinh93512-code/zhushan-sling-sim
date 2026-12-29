"""zhushan_env_v27.pilot_station_v27: First-class A + B + P (Pilot/RC Standing Position)
3-Point Recommender and Real-Time O4 Radio / Visual LOS Link Layer.

Motivated by 2026-12-29 Dikou Gangxi field confirmation ("人站在山上，不在起吊点"):
every sling-load simulation and field plan must explicitly recommend WHERE the pilot/RC
should stand (P) alongside Pad A and Pad B, evaluating full-corridor 3D trajectory LOS
against 1m CHM + DEM, site openness, and road/trail reachability.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import map_coordinates

from zhushan_env.universal_region_builder import (
    ROAD_HIST_DIR,
    _local_to_lonlat,
    _make_local_transforms,
)


class PilotStationRecommenderV27:
    """Full-scene A + B + P 3-Point Pilot Standing Position Recommender & Live O4 Link Tracker."""

    def __init__(
        self,
        scene_dir: Path,
        pilot_h_m: float = 2.0,
        drone_agl_m: float = 12.0,
        endpoint_clear_m: float = 5.0,
        los_margin_m: float = 2.0,
        max_open_chm_m: float = 3.0,
        road_hist_dir: Optional[Path] = None,
    ) -> None:
        self.scene_dir = Path(scene_dir)
        self.meta = json.loads((self.scene_dir / "scene_meta.json").read_text(encoding="utf-8"))
        self.z_grid = np.load(self.scene_dir / "z_grid.npy").astype(np.float64)
        c1_p = self.scene_dir / "chm_grid_1m.npy"
        c5_p = self.scene_dir / "chm_grid.npy"
        self.chm_dense = np.load(c1_p).astype(np.float64) if c1_p.is_file() else (
            np.load(c5_p).astype(np.float64) if c5_p.is_file() else np.zeros_like(self.z_grid)
        )
        self.chm_res_m = 1.0 if c1_p.is_file() else float(self.meta.get("dx", 5.0))
        self.z0 = float(self.meta.get("z_origin", 0.0))
        self.x_min, self.x_max = float(self.meta["x_min"]), float(self.meta["x_max"])
        self.y_min, self.y_max = float(self.meta["y_min"]), float(self.meta["y_max"])
        self.dx, self.dy = float(self.meta["dx"]), float(self.meta["dy"])

        # Radar empirical offset blend (same exact definition as v2.6 online!)
        ro_p = self.scene_dir / "radar_offset_3m.npy"
        rw_p = self.scene_dir / "radar_weight_3m.npy"
        self._radar_off = np.load(ro_p).astype(np.float64) if ro_p.is_file() else None
        self._radar_w = np.load(rw_p).astype(np.float64) if rw_p.is_file() else None

        lon_a_0, lat_a_0 = float(self.meta["lon_lat_A"][0]), float(self.meta["lon_lat_A"][1])
        az_deg = float(self.meta.get("azimuth_deg", 0.0))
        self._wgs_to_enu, self._enu_to_wgs, self._ux, self._uy = _make_local_transforms(lon_a_0, lat_a_0, az_deg)

        rh_dir = road_hist_dir or ROAD_HIST_DIR
        sid = str(self.meta.get("site_id", ""))
        self._d_road_grid = None
        npz_p = rh_dir / f"{sid}.npz"
        if npz_p.is_file():
            try:
                self._d_road_grid = np.load(npz_p)["d_any_grid"].astype(np.float64)
            except Exception:
                self._d_road_grid = None

        self.pilot_h_m = float(pilot_h_m)
        self.drone_agl_m = float(drone_agl_m)
        self.endpoint_clear_m = float(endpoint_clear_m)
        self.los_margin_m = float(los_margin_m)
        self.max_open_chm_m = float(max_open_chm_m)

    def _samp(self, arr: np.ndarray, xq: np.ndarray, yq: np.ndarray) -> np.ndarray:
        ny, nx = arr.shape
        rc = np.clip((yq - self.y_min) / ((self.y_max - self.y_min) / max(1, ny - 1)), 0.0, ny - 1.0)
        cc = np.clip((xq - self.x_min) / ((self.x_max - self.x_min) / max(1, nx - 1)), 0.0, nx - 1.0)
        return map_coordinates(arr, [rc, cc], order=1, mode="nearest")

    def _samp_top(self, xq: np.ndarray, yq: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        zg = self._samp(self.z_grid, xq, yq)
        cg = np.clip(self._samp(self.chm_dense, xq, yq), 0.0, 45.0)
        if self._radar_off is not None and self._radar_w is not None:
            ro = self._samp(self._radar_off, xq, yq)
            rw = self._samp(self._radar_w, xq, yq)
            eff_c = np.where(rw >= 0.2, np.maximum(cg * (1.0 - rw) + np.maximum(0.0, ro) * rw, 0.0), cg)
        else:
            eff_c = cg
        return zg, eff_c, zg + eff_c

    def ray_clearance(
        self,
        x1: float, y1: float, z1: float,
        x2: float, y2: float, z2: float,
        step_m: float = 1.0,
    ) -> Tuple[float, float]:
        """Exact dense 1m-CHM ray clearance (bare_min_m, canopy_min_m) with 5m endpoint clearing."""
        seg_len = math.hypot(x2 - x1, y2 - y1)
        if seg_len < 15.0:
            return 99.0, 99.0
        n_s = max(25, int(math.ceil(seg_len / max(0.5, step_m))) + 1)
        ts = np.linspace(0.0, 1.0, n_s)
        ds = ts * seg_len
        m = (ds >= self.endpoint_clear_m) & ((seg_len - ds) >= self.endpoint_clear_m)
        if not np.any(m):
            return 99.0, 99.0
        xs = x1 + ts[m] * (x2 - x1)
        ys = y1 + ts[m] * (y2 - y1)
        rs = z1 + ts[m] * (z2 - z1)
        zg, _, top = self._samp_top(xs, ys)
        return float(np.min(rs - zg)), float(np.min(rs - top))

    def recommend(
        self,
        pad_a_xy: Sequence[float],
        pad_b_xy: Sequence[float],
        cruise_agl_m: float = 22.0,
        top_k: int = 3,
    ) -> Dict[str, Any]:
        """Search ENTIRE scene for optimal Pilot/RC Standing Positions P (A+B+P 3-point plan).

        Evaluates:
          - Baseline Pad A standing (is standing at A already clear or blocked?)
          - All open ground spots (chm < 3m) across the FULL scene (near A, behind A, flanks, mid-ridge, near B!)
          - Full 5-waypoint 3D corridor visibility (A+drone_agl, 25%, 50%, 75% cruise, B+drone_agl)
          - Strictly separates Tier-1 (all-corridor canopy >= +2.0m) vs Tier-2 (best highpoint with honest mast/clearing note)
        """
        ax, ay = float(pad_a_xy[0]), float(pad_a_xy[1])
        bx, by = float(pad_b_xy[0]), float(pad_b_xy[1])
        dist_ab = math.hypot(bx - ax, by - ay)

        # Build 5 representative 3D drone waypoints along the corridor (A hover, 25/50/75% cruise, B hover)
        fracs = [0.0, 0.25, 0.50, 0.75, 1.0]
        w_xs = np.array([ax + f * (bx - ax) for f in fracs])
        w_ys = np.array([ay + f * (by - ay) for f in fracs])
        w_zg, w_cg, w_top = self._samp_top(w_xs, w_ys)
        w_zs = np.array([
            w_zg[0] + self.drone_agl_m,
            max(w_top[1] + 6.0, w_zg[1] + cruise_agl_m),
            max(w_top[2] + 6.0, w_zg[2] + cruise_agl_m),
            max(w_top[3] + 6.0, w_zg[3] + cruise_agl_m),
            w_zg[4] + self.drone_agl_m,
        ])

        # 1) Evaluate standing at Pad A baseline
        a_bare, a_can = self.ray_clearance(ax, ay, w_zg[0] + self.pilot_h_m, bx, by, w_zs[4], step_m=1.0)
        stand_at_a_ok = (a_bare >= self.los_margin_m) and (a_can >= self.los_margin_m)

        # 2) Full-scene grid scan (stride ~15m, ZERO artificial 0.72*d cutoff so hilltops behind A or near B are found!)
        ny, nx = self.z_grid.shape
        stride = max(1, int(round(15.0 / self.dx)))
        gy, gx = np.meshgrid(np.arange(3, ny - 3, stride), np.arange(3, nx - 3, stride), indexing="ij")
        cx = self.x_min + gx.ravel() * self.dx
        cy = self.y_min + gy.ravel() * self.dy
        cz, cchm, _ = self._samp_top(cx, cy)
        open_m = cchm < self.max_open_chm_m
        cx, cy, cz, cchm = cx[open_m], cy[open_m], cz[open_m], cchm[open_m]
        drd = self._samp(self._d_road_grid, cx, cy) if self._d_road_grid is not None else np.full_like(cx, 50.0)

        # Stage 1 fast coarse screen (10m step to A and B endpoints); keep fallback for extreme deep gorges!
        screened = []
        fallback_all = []
        for x0, y0, z0, ch0, rd0 in zip(cx, cy, cz, cchm, drd):
            zp = float(z0) + self.pilot_h_m
            ba, ca = self.ray_clearance(float(x0), float(y0), zp, ax, ay, float(w_zs[0]), step_m=12.0)
            bb, cb = self.ray_clearance(float(x0), float(y0), zp, bx, by, float(w_zs[4]), step_m=12.0)
            min_b = min(ba, bb)
            min_c = min(ca, cb)
            dA = math.hypot(float(x0) - ax, float(y0) - ay)
            dB = math.hypot(float(x0) - bx, float(y0) - by)
            sc = min(min_c, 18.0) * 3.2 + min(min_b, 20.0) * 1.5 - min(float(rd0), 200.0) * 0.18 - min(dA, dB) * 0.025
            if min_b >= -2.0 and min_c >= -6.0:
                screened.append((sc, float(x0), float(y0)))
            fallback_all.append((sc, float(x0), float(y0)))

        if not screened:
            screened = fallback_all
        screened.sort(key=lambda t: t[0], reverse=True)

        # Stage 2 dense 1.0m verification across ALL 5 corridor waypoints on Top-80 candidates (+ 5m local refinement on Top-10!)
        verify_pts: List[Tuple[float, float]] = [(t[1], t[2]) for t in screened[:80]]
        for _, vx0, vy0 in screened[:10]:
            for ox in (-5.0, 0.0, 5.0):
                for oy in (-5.0, 0.0, 5.0):
                    if ox == 0.0 and oy == 0.0:
                        continue
                    nxp, nyp = vx0 + ox, vy0 + oy
                    if self.x_min + 6 <= nxp <= self.x_max - 6 and self.y_min + 6 <= nyp <= self.y_max - 6:
                        verify_pts.append((nxp, nyp))

        verified: List[Dict[str, Any]] = []
        seen = set()
        for x0, y0 in verify_pts:
            k = (round(x0, 1), round(y0, 1))
            if k in seen:
                continue
            seen.add(k)
            z_arr, ch_arr, _ = self._samp_top(np.array([x0]), np.array([y0]))
            z0_l, ch0 = float(z_arr[0]), float(ch_arr[0])
            if ch0 >= self.max_open_chm_m:
                continue
            zp = z0_l + self.pilot_h_m
            b_clrs, c_clrs = [], []
            for wi in range(5):
                rb, rc = self.ray_clearance(x0, y0, zp, float(w_xs[wi]), float(w_ys[wi]), float(w_zs[wi]), step_m=1.0)
                b_clrs.append(rb)
                c_clrs.append(rc)

            min_bare_all = min(b_clrs)
            min_can_all = min(c_clrs)
            vis_can_cnt = sum(1 for c in c_clrs if c >= self.los_margin_m)
            vis_bare_cnt = sum(1 for b in b_clrs if b >= self.los_margin_m)
            dA = math.hypot(x0 - ax, y0 - ay)
            dB = math.hypot(x0 - bx, y0 - by)
            rd0 = float(self._samp(self._d_road_grid, np.array([x0]), np.array([y0]))[0]) if self._d_road_grid is not None else None

            tier = 1 if (min_bare_all >= self.los_margin_m and min_can_all >= self.los_margin_m) else 2
            score = (
                (100.0 if tier == 1 else 0.0)
                + vis_can_cnt * 12.0
                + min(min_can_all, 18.0) * 3.0
                + min(min_bare_all, 20.0) * 1.2
                - (min(rd0, 200.0) * 0.22 if rd0 is not None else 0.0)
                - min(dA, dB) * 0.025
                - ch0 * 2.0
            )
            lon_p, lat_p = _local_to_lonlat(self._enu_to_wgs, self._ux, self._uy, np.array([x0]), np.array([y0]))
            # Spatial role label relative to A and B
            if dA <= 80.0:
                zone_lbl = "起降坪A附近"
            elif dB <= 160.0:
                zone_lbl = "山上装货点B附近"
            elif x0 < ax - 20.0:
                zone_lbl = "A点后方上坡高点"
            elif abs(y0) > 60.0:
                zone_lbl = "航线侧翼山坡高点"
            else:
                zone_lbl = "走廊中间山脊高点"

            verified.append({
                "tier": tier,
                "qualified_strict": bool(tier == 1),
                "zone_label": zone_lbl,
                "score": round(score, 2),
                "x": round(x0, 1),
                "y": round(y0, 1),
                "lon": round(float(lon_p[0]), 6),
                "lat": round(float(lat_p[0]), 6),
                "elev_m": round(self.z0 + z0_l, 1),
                "chm_m": round(ch0, 1),
                "d_road_m": round(rd0, 1) if rd0 is not None and rd0 < 990 else None,
                "dist_to_a_m": round(dA, 1),
                "dist_to_b_m": round(dB, 1),
                "clr_to_a_canopy_m": round(c_clrs[0], 1),
                "clr_to_mid_canopy_m": round(min(c_clrs[1:4]), 1),
                "clr_to_b_canopy_m": round(c_clrs[4], 1),
                "min_corridor_bare_m": round(min_bare_all, 1),
                "min_corridor_canopy_m": round(min_can_all, 1),
                "corridor_visible_frac": round(vis_can_cnt / 5.0, 2),
                "extra_mast_needed_m": round(max(0.0, self.los_margin_m - min_can_all), 1),
                "note": (
                    f"严格全走廊 5/5 通视达标（全林冠最小净空 {min_can_all:+.1f}m，裸地 {min_bare_all:+.1f}m），适合人直接站此遥控"
                    if tier == 1
                    else f"次优候选高点（全走廊 {vis_can_cnt}/5 通视，最小林冠净空 {min_can_all:+.1f}m，裸地 {min_bare_all:+.1f}m），需现场清障或加高约 {max(0.0, self.los_margin_m - min_can_all):.1f}m 杆/中继"
                ),
            })

        verified.sort(key=lambda r: r["score"], reverse=True)
        # Spatial NMS (>= 45m apart) to present diverse Top-K mountain standing choices
        top_stations: List[Dict[str, Any]] = []
        for cand in verified:
            if all(math.hypot(cand["x"] - s["x"], cand["y"] - s["y"]) >= 45.0 for s in top_stations):
                top_stations.append(cand)
                if len(top_stations) >= top_k:
                    break

        best_p = top_stations[0] if top_stations else None
        return {
            "site_id": str(self.meta.get("site_id", "")),
            "dist_ab_m": round(dist_ab, 1),
            "stand_at_a": {
                "ok": bool(stand_at_a_ok),
                "a_to_b_bare_m": round(a_bare, 1),
                "a_to_b_canopy_m": round(a_can, 1),
                "verdict": "可直接站在起降点 A 遥控" if stand_at_a_ok else "起降点 A 被山体/林冠遮挡，强烈建议飞手移至山上高点 P 遥控",
            },
            "pilot_must_leave_a": not stand_at_a_ok,
            "n_tier1_qualified": sum(1 for r in top_stations if r["qualified_strict"]),
            "recommended_pilot_station": best_p,
            "top_pilot_stations": top_stations,
        }

    def evaluate_live_link(self, pilot_xy: Sequence[float], uav_pos_xyz: Sequence[float]) -> Dict[str, Any]:
        """Real-time O4 Radio / Visual LOS check from chosen Pilot Standing Position P to live UAV 3D pose."""
        px, py = float(pilot_xy[0]), float(pilot_xy[1])
        ux, uy, uz = float(uav_pos_xyz[0]), float(uav_pos_xyz[1]), float(uav_pos_xyz[2])
        zp_g, _, _ = self._samp_top(np.array([px]), np.array([py]))
        zp = float(zp_g[0]) + self.pilot_h_m
        bare_m, can_m = self.ray_clearance(px, py, zp, ux, uy, uz, step_m=2.0)
        dist_3d = math.sqrt((ux - px) ** 2 + (uy - py) ** 2 + (uz - zp) ** 2)
        # First Fresnel zone radius at 2.4 GHz (lambda = 0.125 m) at midpoint
        fresnel_r1_m = 0.5 * math.sqrt(0.125 * max(1.0, dist_3d))
        link_ok = can_m >= 0.0
        # Simple conservative O4 signal bar proxy (0..5) grounded in diffraction clearance
        if can_m >= fresnel_r1_m:
            bars = 5
        elif can_m >= 0.0:
            bars = 4
        elif bare_m >= 0.0 and can_m >= -8.0:
            bars = 3  # foliage attenuation
        elif bare_m >= -5.0:
            bars = 2  # knife-edge ridge diffraction risk
        elif bare_m >= -15.0:
            bars = 1  # severe occlusion warning
        else:
            bars = 0  # link dropout risk
        return {
            "dist_3d_m": round(dist_3d, 1),
            "bare_clr_m": round(bare_m, 1),
            "canopy_clr_m": round(can_m, 1),
            "fresnel_r1_m": round(fresnel_r1_m, 2),
            "los_clear": bool(link_ok),
            "o4_bars_est": int(bars),
        }
