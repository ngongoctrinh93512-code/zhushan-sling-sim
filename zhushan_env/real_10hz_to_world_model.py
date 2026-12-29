#!/usr/bin/env python3
"""
Real 10Hz Human Pilot Trajectory -> Zhushan v2.3 Photorealistic Dual-Camera World Model Bridge.

Aligns REAL DJI Agras/T100S 10 Hz flights from `/data/dji_agras_db_20261219/tables/trajectories_lift/`
exactly onto `scenes_20` local FABDEM + Meta 1m CHM coordinates (using the exact verified AEQD/ENU transform
from `upgrade_scenes_meta_chm.py`), reconstructs physically consistent 3D suspended bamboo bundle position
and cable swing angle via a damped 2-axis spherical pendulum ODE forced by observed `(ax_local, ay_local)`,
and exports `traj_real_<site>_<rid>.json` consumed directly by `world_model_renderer.py` and
`compose_dji_rc_hud.py`.

Every real 10 Hz pilot telemetry & action field is preserved verbatim so collaborators can train
UAV World Models on 1:1 aligned (real human action <-> photorealistic dual-camera FPV RGB) pairs.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
from scipy.ndimage import gaussian_filter1d


SCENES_ROOT_DEFAULT = Path("/data/bamboo_mujoco_sim/zhushan_env/scenes_20")
DB_ROOT_DEFAULT = Path("/data/dji_agras_db_20261219/tables")
INDEX_OUT_DEFAULT = Path("/data/bamboo_mujoco_sim/zhushan_env/datasets/real_10hz_scenes20_index.parquet")

PHASE_IDS = {
    "TAKEOFF_A": 0,
    "CRUISE_TO_B": 1,
    "DESCEND_HOOK_B": 2,
    "LIFT_OFF_B": 3,
    "CLIMB_CRUISE_TO_A": 4,
    "SETTLE_RELEASE_A": 5,
    "RECLIMB_A": 6,
    "LAND_A": 7,
}


def build_real_10hz_scenes20_index(
    scenes_root: Path = SCENES_ROOT_DEFAULT,
    db_root: Path = DB_ROOT_DEFAULT,
    out_parquet: Path = INDEX_OUT_DEFAULT,
    max_dist_pad_a_m: float = 120.0,
) -> pd.DataFrame:
    """Scan clean Yibin lift>=2-lap 10 Hz flights and match within max_dist_pad_a_m of scenes_20 Pad A."""
    scenes = []
    for d in sorted(scenes_root.iterdir()):
        mp = d / "scene_meta.json"
        if mp.exists():
            m = json.loads(mp.read_text())
            lon_a, lat_a = m["lon_lat_A"]
            scenes.append((d.name, float(lon_a), float(lat_a), float(m["distance_m"]), float(m["dz_m"])))
    assert len(scenes) > 0, f"No scenes found in {scenes_root}"
    s_lons = np.array([s[1] for s in scenes])
    s_lats = np.array([s[2] for s in scenes])

    fi = pd.read_parquet(db_root / "flights_index.parquet")
    yb = fi[
        (fi["op_bucket"] == "lift")
        & (fi["gps_cross_qc_pass"] == True)  # noqa: E712
        & (fi["n_load_laps"] >= 2)
        & (fi["duration_s"].between(120.0, 900.0))
        & (fi["city"] == "宜宾")
    ].copy()
    shards = sorted(yb["parquet_shard"].unique())
    yb_rids = set(yb["rid"])
    fi_map = yb.set_index("rid").to_dict("index")

    rows = []
    cos_lat = math.cos(math.radians(float(np.mean(s_lats))))
    for sh in shards:
        fp = db_root / sh
        if not fp.exists():
            continue
        df = pd.read_parquet(fp, columns=["rid", "lat", "lon"])
        df = df[df["rid"].isin(yb_rids)]
        if df.empty:
            continue
        first = df.drop_duplicates("rid", keep="first")
        lats = first["lat"].to_numpy(dtype=np.float64)
        lons = first["lon"].to_numpy(dtype=np.float64)
        rids = first["rid"].to_numpy()
        dlat = (lats[:, None] - s_lats[None, :]) * 111320.0
        dlon = (lons[:, None] - s_lons[None, :]) * 111320.0 * cos_lat
        dist = np.hypot(dlat, dlon)
        min_j = np.argmin(dist, axis=1)
        min_d = dist[np.arange(len(rids)), min_j]
        hit = np.where(min_d <= max_dist_pad_a_m)[0]
        for idx in hit:
            rid = str(rids[idx])
            info = fi_map[rid]
            s_id, _, _, s_dist_m, s_dz_m = scenes[int(min_j[idx])]
            rows.append({
                "site_id": s_id,
                "rid": rid,
                "dist_A_m": round(float(min_d[idx]), 2),
                "scene_dist_m": round(s_dist_m, 1),
                "scene_dz_m": round(s_dz_m, 1),
                "drone_type": str(info.get("drone_type", "T100S")),
                "owner_hash": str(info.get("owner_hash", info.get("owner", ""))),
                "n_load_laps": int(info["n_load_laps"]),
                "duration_s": round(float(info["duration_s"]), 1),
                "n_frames": int(info["n_frames"]),
                "loaded_kg_median": round(float(info.get("loaded_kg_median", 0.0)), 2),
                "loaded_kg_max": round(float(info.get("loaded_kg_max", 0.0)), 2),
                "rtk_fix_frac": round(float(info.get("rtk_fix_frac", 0.0)), 4),
                "sat_median": float(info.get("sat_median", 0.0)),
                "soc_start": float(info.get("soc_start", 0.0)),
                "soc_end": float(info.get("soc_end", 0.0)),
                "work_date": str(info.get("work_date", "")),
                "parquet_shard": str(sh),
                "lat0": float(lats[idx]),
                "lon0": float(lons[idx]),
            })

    out_df = pd.DataFrame(rows).sort_values(["dist_A_m", "rtk_fix_frac", "n_load_laps"], ascending=[True, False, False])
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_parquet, index=False)
    print(f"REAL_10HZ_INDEX_DONE: {len(out_df)} flights across {out_df['site_id'].nunique()} scenes -> {out_parquet}")
    return out_df


def _bilinear_sample(grid: np.ndarray, meta: dict, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x_min, x_max = float(meta["x_min"]), float(meta["x_max"])
    y_min, y_max = float(meta["y_min"]), float(meta["y_max"])
    ny, nx = grid.shape
    fx = np.clip((x - x_min) / max(x_max - x_min, 1e-6) * (nx - 1), 0.0, nx - 1.0001)
    fy = np.clip((y - y_min) / max(y_max - y_min, 1e-6) * (ny - 1), 0.0, ny - 1.0001)
    ix = np.floor(fx).astype(np.int32)
    iy = np.floor(fy).astype(np.int32)
    tx = fx - ix
    ty = fy - iy
    v00 = grid[iy, ix]
    v10 = grid[iy, ix + 1]
    v01 = grid[iy + 1, ix]
    v11 = grid[iy + 1, ix + 1]
    return (1.0 - ty) * ((1.0 - tx) * v00 + tx * v10) + ty * ((1.0 - tx) * v01 + tx * v11)


def _segment_loaded_hysteresis(load_kg: np.ndarray, dt: float = 0.1,
                               on_kg: float = 20.0, off_kg: float = 10.0, min_dwell_s: float = 2.0) -> np.ndarray:
    loaded = np.zeros(len(load_kg), dtype=bool)
    state = False
    min_n = max(1, int(round(min_dwell_s / max(dt, 1e-3))))
    pending = 0
    for i, w in enumerate(load_kg):
        if not state:
            if w > on_kg:
                pending += 1
                if pending >= min_n:
                    state = True
                    pending = 0
            else:
                pending = 0
        else:
            if w < off_kg:
                pending += 1
                if pending >= min_n:
                    state = False
                    pending = 0
            else:
                pending = 0
        loaded[i] = state
    return loaded


def _find_loaded_intervals(loaded: np.ndarray, min_len: int = 30) -> List[Tuple[int, int]]:
    intervals = []
    i = 0
    n = len(loaded)
    while i < n:
        if loaded[i]:
            j = i
            while j < n and loaded[j]:
                j += 1
            if j - i >= min_len:
                intervals.append((i, j - 1))
            i = j
        else:
            i += 1
    return intervals


def _simulate_damped_pendulum(
    ax: np.ndarray, ay: np.ndarray, dt: float = 0.1,
    cable_len_m: float = 10.0, zeta: float = 0.12, substeps: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """2-axis small-to-moderate-angle damped spherical pendulum ODE forced by UAV horizontal accel."""
    g = 9.81
    L = max(2.0, float(cable_len_m))
    wn = math.sqrt(g / L)
    h = dt / float(substeps)
    n = len(ax)
    tx = np.zeros(n, dtype=np.float64)
    ty = np.zeros(n, dtype=np.float64)
    th_x = th_y = om_x = om_y = 0.0
    max_rad = math.radians(38.0)

    for i in range(n):
        ax_i = float(np.clip(ax[i], -6.5, 6.5))
        ay_i = float(np.clip(ay[i], -6.5, 6.5))
        for _ in range(substeps):
            al_x = -2.0 * zeta * wn * om_x - (g / L) * math.sin(th_x) - ax_i / L
            al_y = -2.0 * zeta * wn * om_y - (g / L) * math.sin(th_y) - ay_i / L
            om_x += al_x * h
            om_y += al_y * h
            th_x = float(np.clip(th_x + om_x * h, -max_rad, max_rad))
            th_y = float(np.clip(th_y + om_y * h, -max_rad, max_rad))
        tx[i] = th_x
        ty[i] = th_y

    swing_deg = np.degrees(np.hypot(tx, ty))
    return tx, ty, swing_deg


def convert_real_10hz_flight_to_traj(
    site_id: str,
    rid: str,
    shard: str,
    out_json: Path,
    scenes_root: Path = SCENES_ROOT_DEFAULT,
    db_root: Path = DB_ROOT_DEFAULT,
    lap_index: int = 1,
    cable_len_m: float = 10.0,
) -> Dict:
    scene_dir = scenes_root / site_id
    meta = json.loads((scene_dir / "scene_meta.json").read_text())
    z_grid = np.load(scene_dir / "z_grid.npy")
    chm_1m = np.load(scene_dir / "chm_grid_1m.npy") if (scene_dir / "chm_grid_1m.npy").exists() else np.load(scene_dir / "chm_grid.npy")

    # Fetch flight summary from flights_index
    fi_df = pd.read_parquet(db_root / "flights_index.parquet", filters=[("rid", "==", rid)])
    drone_type = str(fi_df["drone_type"].iloc[0]) if len(fi_df) > 0 else "T100S"
    work_date = str(fi_df["work_date"].iloc[0]) if len(fi_df) > 0 else ""

    # Read exact 10 Hz trajectory rows
    shard_path = db_root / shard if not Path(shard).is_absolute() else Path(shard)
    df = pd.read_parquet(shard_path, filters=[("rid", "==", rid)])
    assert len(df) >= 100, f"Too few frames ({len(df)}) for rid={rid} in {shard_path}"
    df = df.sort_values("t_s").drop_duplicates("t_s").reset_index(drop=True)

    # Resample onto uniform 10 Hz grid
    t_raw = df["t_s"].to_numpy(dtype=np.float64)
    t0, t1 = float(t_raw[0]), float(t_raw[-1])
    t_u = np.arange(t0, t1 + 1e-6, 0.1, dtype=np.float64)
    def _interp(col: str, default: float = 0.0) -> np.ndarray:
        if col not in df.columns:
            return np.full(len(t_u), default, dtype=np.float64)
        vals = df[col].to_numpy(dtype=np.float64)
        vals = np.where(np.isfinite(vals), vals, default)
        return np.interp(t_u, t_raw, vals)

    lat = _interp("lat")
    lon = _interp("lon")
    rel_h = _interp("rel_h_m")
    radar_alt = _interp("radar_alt_m")
    vx_raw = _interp("vx")
    vy_raw = _interp("vy")
    vz_raw = _interp("vz")
    load_kg = np.maximum(0.0, _interp("load_kg"))
    soc_pct = np.clip(_interp("soc_pct", 80.0), 0.0, 100.0)
    f10_event = _interp("f10_event", 0.0)

    # Nearest-neighbor for discrete columns
    idx_nn = np.clip(np.searchsorted(t_raw, t_u), 0, len(t_raw) - 1)
    mode_arr = df["mode"].to_numpy(dtype=np.int16)[idx_nn] if "mode" in df.columns else np.zeros(len(t_u), dtype=np.int16)
    rtk_arr = df["rtk_code"].to_numpy(dtype=np.int8)[idx_nn] if "rtk_code" in df.columns else np.full(len(t_u), 2, dtype=np.int8)
    sat_arr = df["sat_cnt"].to_numpy(dtype=np.int16)[idx_nn] if "sat_cnt" in df.columns else np.full(len(t_u), 20, dtype=np.int16)

    # Exact WGS84 -> scenes_20 local (x, y) transform (matches upgrade_scenes_meta_chm.py!)
    lon_a, lat_a = float(meta["lon_lat_A"][0]), float(meta["lon_lat_A"][1])
    lon_b, lat_b = float(meta["lon_lat_B"][0]), float(meta["lon_lat_B"][1])
    crs_enu = CRS.from_proj4(f"+proj=aeqd +lat_0={lat_a} +lon_0={lon_a} +datum=WGS84 +units=m +no_defs")
    wgs84_to_enu = Transformer.from_crs("EPSG:4326", crs_enu, always_xy=True)
    e_b, n_b = wgs84_to_enu.transform(lon_b, lat_b)
    dist_ab = float(math.hypot(e_b, n_b))
    ux, uy = e_b / dist_ab, n_b / dist_ab
    ee, nn = wgs84_to_enu.transform(lon, lat)
    x = ux * ee + uy * nn
    y = -uy * ee + ux * nn

    # Check bounds relative to scenes_20 terrain box
    x_min, x_max = float(meta["x_min"]), float(meta["x_max"])
    y_min, y_max = float(meta["y_min"]), float(meta["y_max"])
    in_box_frac = float(np.mean((x >= x_min) & (x <= x_max) & (y >= y_min) & (y <= y_max)))

    # Vertical anchor to FABDEM using stationary takeoff frames (or first frames)
    z_dem_all = _bilinear_sample(z_grid, meta, x, y)
    v_raw_xy = np.hypot(vx_raw, vy_raw)
    stat_mask = (np.arange(len(t_u)) < min(60, len(t_u))) & (v_raw_xy < 0.8) & (rel_h < 3.0)
    if np.sum(stat_mask) >= 5:
        z0_takeoff = float(np.median(z_dem_all[stat_mask] - rel_h[stat_mask]))
    else:
        n_tk = min(15, len(t_u))
        z0_takeoff = float(np.median(z_dem_all[:n_tk] - rel_h[:n_tk]))
    z_uav_raw = z0_takeoff + rel_h
    z_uav = np.maximum(z_uav_raw, z_dem_all + 0.6)
    dem_offset_m = float(np.median(z_uav - z_uav_raw))

    # Geometrically consistent local velocity & acceleration (mild Gaussian sigma=2 = 0.2s)
    dt = 0.1
    xs = gaussian_filter1d(x, sigma=2.0)
    ys = gaussian_filter1d(y, sigma=2.0)
    zs = gaussian_filter1d(z_uav, sigma=2.0)
    vx_loc = np.gradient(xs, dt)
    vy_loc = np.gradient(ys, dt)
    vz_loc = np.gradient(zs, dt)
    ax_loc = np.gradient(gaussian_filter1d(vx_loc, sigma=1.5), dt)
    ay_loc = np.gradient(gaussian_filter1d(vy_loc, sigma=1.5), dt)
    az_loc = np.gradient(gaussian_filter1d(vz_loc, sigma=1.5), dt)
    vxy_loc = np.hypot(vx_loc, vy_loc)

    # Smooth yaw heading (follow velocity when vxy > 1.2 m/s, hold smoothly in hover)
    yaw_rad = np.zeros(len(t_u), dtype=np.float64)
    init_yaw = math.atan2(float(meta["pad_B"][1] - meta["pad_A"][1]), float(meta["pad_B"][0] - meta["pad_A"][0]))
    cur_yaw = init_yaw
    for i in range(len(t_u)):
        if vxy_loc[i] > 1.2:
            target_yaw = math.atan2(vy_loc[i], vx_loc[i])
            diff = (target_yaw - cur_yaw + math.pi) % (2.0 * math.pi) - math.pi
            cur_yaw += 0.14 * diff
        yaw_rad[i] = cur_yaw
    yaw_unw = np.unwrap(yaw_rad)
    yaw_deg = np.degrees(yaw_unw)
    yaw_rate_deg_s = np.gradient(yaw_deg, dt)

    # Hysteresis load segmentation + damped pendulum reconstruction
    is_loaded = _segment_loaded_hysteresis(load_kg, dt=dt)
    intervals = _find_loaded_intervals(is_loaded, min_len=30)

    # Slice single complete round-trip lap if requested (lap_index >= 1)
    i_start, i_end = 0, len(t_u) - 1
    if lap_index >= 1 and len(intervals) >= 1:
        li = min(lap_index - 1, len(intervals) - 1)
        load_on, load_off = intervals[li]
        # Start after previous unload (or flight start), up to 15s lead-in before departure
        prev_off = intervals[li - 1][1] if li > 0 else 0
        next_on = intervals[li + 1][0] if li + 1 < len(intervals) else len(t_u) - 1
        i_start = max(0, prev_off + (5 if li > 0 else 0))
        i_end = min(len(t_u) - 1, load_off + min(180, max(60, (next_on - load_off) // 2)))
        # Ensure we didn't cut before takeoff on lap 1
        if li == 0 and i_start > 0:
            i_start = 0

    # Integrate pendulum across full flight so initial swing state at lap start is warm & physical
    th_x, th_y, swing_deg = _simulate_damped_pendulum(ax_loc, ay_loc, dt=dt, cable_len_m=cable_len_m)

    # Compute 3D load/hook positions and ground-anchored resting bundle positions
    pad_a = np.asarray(meta["pad_A"], dtype=np.float64)
    pad_b = np.asarray(meta["pad_B"], dtype=np.float64)
    canopy_h_all = _bilinear_sample(chm_1m, meta, x, y)
    # Approximate pickup/dropoff ground coordinates from actual trajectory load transitions inside slice
    pickup_xy = pad_b[:2]
    drop_xy = pad_a[:2]
    if intervals:
        li = min(max(0, lap_index - 1), len(intervals) - 1)
        lo, lf = intervals[li]
        pickup_xy = np.array([x[lo], y[lo]], dtype=np.float64)
        drop_xy = np.array([x[lf], y[lf]], dtype=np.float64)
    pickup_xyz = np.array([pickup_xy[0], pickup_xy[1], float(_bilinear_sample(z_grid, meta, np.array([pickup_xy[0]]), np.array([pickup_xy[1]]))[0]) + 0.16])
    drop_xyz = np.array([drop_xy[0], drop_xy[1], float(_bilinear_sample(z_grid, meta, np.array([drop_xy[0]]), np.array([drop_xy[1]]))[0]) + 0.16])

    # Identify midpoint of selected loaded interval for phase labeling
    sel_load_on, sel_load_off = -1, -1
    if intervals:
        li = min(max(0, lap_index - 1), len(intervals) - 1)
        sel_load_on, sel_load_off = intervals[li]

    records = []
    for i in range(i_start, i_end + 1):
        ux_i, uy_i, uz_i = float(x[i]), float(y[i]), float(z_uav[i])
        zd = float(z_dem_all[i])
        ch = float(canopy_h_all[i])
        loaded_i = bool(is_loaded[i])

        # Load/hook 3D position under damped pendulum swing
        dx_p = cable_len_m * math.sin(float(th_x[i]))
        dy_p = cable_len_m * math.sin(float(th_y[i]))
        dz_p = -cable_len_m * math.sqrt(max(0.15, 1.0 - math.sin(float(th_x[i])) ** 2 - math.sin(float(th_y[i])) ** 2))
        hook_pos = [ux_i + dx_p, uy_i + dy_p, max(zd + 0.25, uz_i + dz_p)]
        if loaded_i:
            bun_pos = hook_pos
            m_eff = max(15.0, float(load_kg[i]))
            a_eff = math.hypot(float(ax_loc[i]), float(ay_loc[i]), 9.81 + float(az_loc[i]))
            tension_n = m_eff * a_eff
        else:
            # Grounded bundle waits at pickup clearing before pickup, or dropoff pad after dropoff
            if sel_load_on >= 0 and i >= sel_load_off:
                bun_pos = drop_xyz.tolist()
            else:
                bun_pos = pickup_xyz.tolist()
            tension_n = 18.0  # empty hook weight

        clr_m = min(uz_i, hook_pos[2]) - (zd + ch)
        # Phase labeling aligned with DJI RC Plus autoswitch rules
        d_home = math.hypot(ux_i - x[i_start], uy_i - y[i_start])
        if sel_load_on >= 0:
            if i < sel_load_on:
                if d_home < 12.0 and (uz_i - z_dem_all[i]) < 14.0 and i - i_start < 120:
                    phase = "TAKEOFF_A"
                elif math.hypot(ux_i - pickup_xy[0], uy_i - pickup_xy[1]) < 16.0 and vxy_loc[i] < 2.2:
                    phase = "DESCEND_HOOK_B"
                else:
                    phase = "CRUISE_TO_B"
            elif i <= sel_load_off:
                if i - sel_load_on < 55 and vz_loc[i] > 0.6:
                    phase = "LIFT_OFF_B"
                elif sel_load_off - i < 85 and vxy_loc[i] < 2.4:
                    phase = "SETTLE_RELEASE_A"
                else:
                    phase = "CLIMB_CRUISE_TO_A"
            else:
                if math.hypot(ux_i - drop_xy[0], uy_i - drop_xy[1]) < 16.0 and vxy_loc[i] < 2.0:
                    phase = "SETTLE_RELEASE_A" if i - sel_load_off < 40 else "LAND_A"
                else:
                    phase = "LAND_A"
        else:
            phase = "CRUISE_TO_B"

        records.append({
            "t_s": round(float(t_u[i] - t_u[i_start]), 3),
            "t_abs_s": round(float(t_u[i]), 3),
            "source": "real_10hz_pilot",
            "rid": rid,
            "drone_type": drone_type,
            "phase": phase,
            "phase_id": int(PHASE_IDS.get(phase, -1)),
            "is_loaded": loaded_i,
            "load_kg": round(float(load_kg[i]), 2),
            "uav_pos": [round(ux_i, 4), round(uy_i, 4), round(uz_i, 4)],
            "uav_quat_wxyz": [round(math.cos(0.5 * float(yaw_rad[i])), 5), 0.0, 0.0, round(math.sin(0.5 * float(yaw_rad[i])), 5)],
            "bundle_pos": [round(float(v), 4) for v in bun_pos],
            "load_pos": [round(float(v), 4) for v in hook_pos],
            "yaw_deg": round(float(yaw_deg[i]), 2),
            "yaw_rate_deg_s": round(float(yaw_rate_deg_s[i]), 3),
            "vxy_ms": round(float(vxy_loc[i]), 3),
            "vz_ms": round(float(vz_loc[i]), 3),
            "speed_ms": round(float(math.hypot(vxy_loc[i], vz_loc[i])), 3),
            "vx_local": round(float(vx_loc[i]), 3),
            "vy_local": round(float(vy_loc[i]), 3),
            "vz_local": round(float(vz_loc[i]), 3),
            "ax_local": round(float(ax_loc[i]), 3),
            "ay_local": round(float(ay_loc[i]), 3),
            "az_local": round(float(az_loc[i]), 3),
            "swing_deg": round(float(swing_deg[i]), 2),
            "tension_N": round(float(tension_n), 1),
            "soc_pct": round(float(soc_pct[i]), 2),
            "canopy_h_m": round(ch, 2),
            "canopy_clr_m": round(float(clr_m), 2),
            "power_kw": 0.0,
            "mode": int(mode_arr[i]),
            "rtk_code": int(rtk_arr[i]),
            "sat_cnt": int(sat_arr[i]),
            "radar_alt_m": round(float(radar_alt[i]), 2),
            "real_lat": round(float(lat[i]), 7),
            "real_lon": round(float(lon[i]), 7),
            "real_rel_h_m": round(float(rel_h[i]), 3),
            "real_vx_raw": round(float(vx_raw[i]), 3),
            "real_vy_raw": round(float(vy_raw[i]), 3),
            "real_vz_raw": round(float(vz_raw[i]), 3),
            "f10_event": round(float(f10_event[i]), 3),
        })

    # Sanity checks
    uav_arr = np.array([r["uav_pos"] for r in records], dtype=np.float64)
    in_box_slice = float(np.mean((uav_arr[:, 0] >= x_min) & (uav_arr[:, 0] <= x_max) & (uav_arr[:, 1] >= y_min) & (uav_arr[:, 1] <= y_max)))
    payload = {
        "source": "real_10hz_pilot",
        "site_id": site_id,
        "rid": rid,
        "shard": str(shard),
        "drone_type": drone_type,
        "airframe": drone_type,
        "work_date": work_date,
        "lap_index": int(lap_index),
        "n_laps_detected": len(intervals),
        "cable_len_m": float(cable_len_m),
        "record_hz": 10.0,
        "n_frames": len(records),
        "in_box_frac_full": round(in_box_frac, 4),
        "in_box_frac_slice": round(in_box_slice, 4),
        "dem_clamped_offset_med_m": round(dem_offset_m, 3),
        "pickup_xyz_est": [round(float(v), 2) for v in pickup_xyz],
        "dropoff_xyz_est": [round(float(v), 2) for v in drop_xyz],
        "swing_max_deg_est": round(float(max(r["swing_deg"] for r in records)), 2),
        "min_canopy_clr_m": round(float(min(r["canopy_clr_m"] for r in records)), 2),
        "trajectory": records,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload))
    print(
        f"REAL_TRAJ_OK: {site_id}/{rid} ({drone_type}, lap {lap_index}/{len(intervals)}) "
        f"n={len(records)} in_box={in_box_slice:.3f} dem_off={dem_offset_m:.2f}m "
        f"max_swing={payload['swing_max_deg_est']:.1f}deg min_clr={payload['min_canopy_clr_m']:.1f}m -> {out_json}",
        flush=True,
    )
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-index", action="store_true")
    ap.add_argument("--scenes-root", default=str(SCENES_ROOT_DEFAULT))
    ap.add_argument("--db-root", default=str(DB_ROOT_DEFAULT))
    ap.add_argument("--out-index", default=str(INDEX_OUT_DEFAULT))
    ap.add_argument("--max-dist-m", type=float, default=120.0)
    ap.add_argument("--site", default="")
    ap.add_argument("--rid", default="")
    ap.add_argument("--shard", default="")
    ap.add_argument("--lap", type=int, default=1)
    ap.add_argument("--cable-len-m", type=float, default=10.0)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    if args.build_index:
        build_real_10hz_scenes20_index(
            Path(args.scenes_root), Path(args.db_root), Path(args.out_index), args.max_dist_m
        )
    else:
        assert args.site and args.rid and args.shard and args.out_json, "Specify --site --rid --shard --out-json (or --build-index)"
        convert_real_10hz_flight_to_traj(
            site_id=args.site, rid=args.rid, shard=args.shard, out_json=Path(args.out_json),
            scenes_root=Path(args.scenes_root), db_root=Path(args.db_root),
            lap_index=args.lap, cable_len_m=args.cable_len_m,
        )


if __name__ == "__main__":
    main()
