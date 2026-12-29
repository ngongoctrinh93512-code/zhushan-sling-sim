"""20-Site Real Zhushan FABDEM Scene Library & Dynamic Pad A Placement.

Builds 20 diverse, real Zhushan bamboo-hauling MuJoCo V5 scenes stratified across
all 4 slope bins (<15°, 15-25°, 25-35°, >35°), horizontal ranges (100-650 m), and
both uphill (dh_m < 0) and downhill (dh_m > 0) haul directions using real FABDEM
elevation, real Sentinel-2 imagery, real 10m bamboo cover, and V5 Pad/Canopy assets.

Also provides `build_dynamic_pad_scene(site_id, pad_a_xy, pad_b_xy=None, out_dir=None)`
for dynamic Pad A siting policies (e.g., `select_start_pad`), plus manifest loaders
`load_site_manifest()` and `get_site_spec(site_id)`.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import rasterio
from pyproj import CRS, Transformer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from contracts.schema import MJCF_NAMES
from src.terrain.fabdem_builder import (
    DEFAULT_FABDEM_PATH,
    DEFAULT_S2_PATH,
    _sample_raster_window_bilinear,
    _sample_s2_or_fallback_texture,
)
from src.terrain.scene_io import (
    bilinear_sample_grid,
    compute_slope_stats,
    grid_gradient_at,
    normal_to_quat_str,
    write_hfield_files,
)
from v5_irl.mujoco_v5.scene_v5_builder import (
    _build_natural_bamboo_clusters_xml,
    _build_pad_a_xml,
    _build_pad_b_xml,
    _select_spatial_bamboo_clumps,
)

ZHUSHAN_ENV_DIR = REPO_ROOT / "zhushan_env"
SCENES_20_DIR = ZHUSHAN_ENV_DIR / "scenes_20"
MANIFEST_PATH = SCENES_20_DIR / "manifest_20sites.json"
PARQUET_PATH = REPO_ROOT / "inputs" / "zhushan_v2" / "02_竹山架次.parquet"
DEFAULT_BAMBOO_MASK_PATH = Path("/data/bamboo_econ_20261103/inputs/bamboo/bamboo_pingshan_10m.tif")

SLOPE_BINS: List[Tuple[str, float, float]] = [
    ("<15°", 0.0, 15.0),
    ("15-25°", 15.0, 25.0),
    ("25-35°", 25.0, 35.0),
    (">35°", 35.0, 90.0),
]


def _slope_bin_label(slope_deg: float) -> str:
    for lbl, lo, hi in SLOPE_BINS:
        if lo <= slope_deg < hi:
            return lbl
    return ">35°"


def select_20_diverse_sites(
    parquet_path: Union[str, Path] = PARQUET_PATH,
    fabdem_path: Union[str, Path] = DEFAULT_FABDEM_PATH,
    min_sorties: int = 25,
    min_bat_sorties: int = 15,
) -> List[Dict[str, Any]]:
    """Select 20 diverse real Zhushan bamboo sites stratified across slope, range, and dh_m."""
    df = pd.read_parquet(parquet_path)
    sub = df[df["sample_bamboo_main"] == True].copy()

    with rasterio.open(fabdem_path) as fab:
        b = fab.bounds
        margin_deg = 0.008  # ~800m safety margin for patch + 220m padding
        in_fab = (
            (sub["base_lon"] >= b.left + margin_deg)
            & (sub["base_lon"] <= b.right - margin_deg)
            & (sub["base_lat"] >= b.bottom + margin_deg)
            & (sub["base_lat"] <= b.top - margin_deg)
            & (sub["far_lon"] >= b.left + margin_deg)
            & (sub["far_lon"] <= b.right - margin_deg)
            & (sub["far_lat"] >= b.bottom + margin_deg)
            & (sub["far_lat"] <= b.top - margin_deg)
        )
        sub_f = sub[in_fab].copy()

        sub_f["bat_ok"] = (
            (sub_f["battery_has_measurement"] == True)
            & sub_f["battery_end_pct"].between(1.0, 98.0)
            & sub_f["battery_start_pct"].between(20.0, 100.0)
            & (sub_f["battery_start_pct"] > sub_f["battery_end_pct"])
        )
        sub_f["pay_ok"] = sub_f["payload_per_lap_kg"].between(15.0, 135.0)
        sub_f["lap_ok"] = sub_f["platform_laps"] >= 1

        candidates: List[Dict[str, Any]] = []
        for sid, g in sub_f.groupby("site_id"):
            n_all = int(len(g))
            if n_all < min_sorties:
                continue
            gb = g[g["bat_ok"]]
            gp = g[g["pay_ok"]]
            gl = g[g["lap_ok"]]
            if len(gb) < min_bat_sorties or len(gp) < 15 or len(gl) < 15:
                continue

            med_range = float(g["range_m"].median())
            if not (100.0 <= med_range <= 650.0):
                continue
            med_slope_far = float(g["slope_far"].median())
            med_slope_base = float(g["slope_base"].median())
            med_dh = float(g["dh_m"].median())

            # Pick actual observed representative sortie closest to site median corridor
            score = (
                ((g["range_m"] - med_range) / max(med_range, 50.0)) ** 2
                + ((g["dh_m"] - med_dh) / 40.0) ** 2
                + ((g["base_lon"] - g["base_lon"].median()) / 0.0005) ** 2
                + ((g["base_lat"] - g["base_lat"].median()) / 0.0005) ** 2
            )
            rep = g.loc[score.idxmin()]
            lonA = float(rep["base_lon"])
            latA = float(rep["base_lat"])
            lonB = float(rep["far_lon"])
            latB = float(rep["far_lat"])

            zA = float(next(fab.sample([(lonA, latA)]))[0])
            zB = float(next(fab.sample([(lonB, latB)]))[0])
            if not (math.isfinite(zA) and math.isfinite(zB)):
                continue
            dem_dh = zB - zA
            if abs(med_dh) > 15.0 and (dem_dh * med_dh < 0.0):
                continue

            crs_enu = CRS.from_proj4(
                f"+proj=aeqd +lat_0={latA} +lon_0={lonA} +datum=WGS84 +units=m +no_defs"
            )
            tr = Transformer.from_crs("EPSG:4326", crs_enu, always_xy=True)
            eB, nB = tr.transform(lonB, latB)
            d_ab = float(math.hypot(eB, nB))
            if not (100.0 <= d_ab <= 650.0):
                continue

            county_mode = g["county_name"].dropna().mode()
            county_name = str(county_mode.iloc[0]) if len(county_mode) else ""

            candidates.append({
                "site_id": str(sid),
                "slope_bin": _slope_bin_label(med_slope_far),
                "slope_far_deg": round(med_slope_far, 3),
                "slope_base_deg": round(med_slope_base, 3),
                "d_m_est": round(d_ab, 3),
                "dem_dh_est": round(dem_dh, 3),
                "emp_med_dh_m": round(med_dh, 3),
                "emp_med_range_m": round(med_range, 3),
                "emp_n_sorties": n_all,
                "emp_n_battery_sorties": int(len(gb)),
                "emp_mean_laps": round(float(gl["platform_laps"].mean()), 4),
                "emp_med_payload_kg": round(float(gp["payload_per_lap_kg"].median()), 3),
                "emp_med_total_payload_kg": round(float(g["payload_kg"].median()), 3),
                "emp_mean_end_soc": round(float(gb["battery_end_pct"].mean()), 3),
                "emp_mean_start_soc": round(float(gb["battery_start_pct"].mean()), 3),
                "emp_mean_flight_s": round(float(g["flight_s"].median()), 2),
                "county_name": county_name,
                "base_lon": lonA,
                "base_lat": latA,
                "far_lon": lonB,
                "far_lat": latB,
            })

    cand_df = pd.DataFrame(candidates)
    if len(cand_df) < 20:
        raise RuntimeError(f"Not enough eligible Zhushan sites ({len(cand_df)} < 20)")

    # Target slots per slope bin: 5 sites per bin, covering uphill (dh<0) + downhill (dh>0)
    # and diverse range targets across [115m .. 630m].
    bin_plan: Dict[str, List[Tuple[str, float]]] = {
        "<15°": [
            ("uphill", 170.0),
            ("uphill", 280.0),
            ("downhill", 180.0),
            ("downhill", 340.0),
            ("downhill", 450.0),
        ],
        "15-25°": [
            ("uphill", 190.0),
            ("uphill", 350.0),
            ("downhill", 160.0),
            ("downhill", 420.0),
            ("downhill", 590.0),
        ],
        "25-35°": [
            ("uphill", 160.0),
            ("uphill", 310.0),
            ("downhill", 170.0),
            ("downhill", 360.0),
            ("downhill", 540.0),
        ],
        ">35°": [
            ("uphill", 120.0),
            ("downhill", 155.0),
            ("downhill", 270.0),
            ("downhill", 410.0),
            ("downhill", 580.0),
        ],
    }

    selected: List[Dict[str, Any]] = []
    used_ids: set[str] = set()
    used_coords: List[Tuple[float, float]] = []

    for lbl, _, _ in SLOPE_BINS:
        sub_bin = cand_df[cand_df["slope_bin"] == lbl].copy()
        for direction, target_d in bin_plan[lbl]:
            pool = sub_bin[~sub_bin["site_id"].isin(used_ids)].copy()
            if direction == "uphill":
                dir_pool = pool[pool["dem_dh_est"] < -10.0]
            else:
                dir_pool = pool[pool["dem_dh_est"] > 10.0]
            if len(dir_pool) == 0:
                dir_pool = pool

            best_row = None
            best_score = -1e18
            for _, row in dir_pool.iterrows():
                d_pen = abs(float(row["d_m_est"]) - target_d) / 140.0
                n_bonus = 0.45 * math.log1p(float(row["emp_n_sorties"]))
                min_sep = 1.0
                for clon, clat in used_coords:
                    sep = math.hypot(float(row["base_lon"]) - clon, float(row["base_lat"]) - clat)
                    if sep < min_sep:
                        min_sep = sep
                sep_pen = 1.5 if min_sep < 0.005 else 0.0
                dh_bonus = 0.15 * min(abs(float(row["dem_dh_est"])) / 80.0, 2.0)
                sc = n_bonus + dh_bonus - d_pen - sep_pen
                if sc > best_score:
                    best_score = sc
                    best_row = row

            assert best_row is not None
            rec = best_row.to_dict()
            rec["haul_direction"] = "downhill" if float(rec["dem_dh_est"]) >= 0.0 else "uphill"
            selected.append(rec)
            used_ids.add(str(rec["site_id"]))
            used_coords.append((float(rec["base_lon"]), float(rec["base_lat"])))

    return selected


def _sample_bamboo_plants_for_patch(
    bamboo_mask_path: Optional[Path],
    enu_to_wgs84: Transformer,
    ux: float,
    uy: float,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    seed: int = 20261215,
    max_candidates: int = 1800,
) -> np.ndarray:
    """Sample real 10m bamboo cover pixels onto local (x, y, h_m, r_m) plant array."""
    rng = np.random.default_rng(seed)
    step = 14.0
    xs = np.arange(x_min + 8.0, x_max - 8.0, step, dtype=np.float64)
    ys = np.arange(y_min + 8.0, y_max - 8.0, step, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys)
    jx = np.clip(xx + rng.uniform(-4.5, 4.5, size=xx.shape), x_min + 7.0, x_max - 7.0)
    jy = np.clip(yy + rng.uniform(-4.5, 4.5, size=yy.shape), y_min + 7.0, y_max - 7.0)

    keep_mask = np.ones(jx.shape, dtype=bool)
    if bamboo_mask_path is not None and Path(bamboo_mask_path).exists():
        ee = ux * jx - uy * jy
        nn = uy * jx + ux * jy
        lons, lats = enu_to_wgs84.transform(ee, nn)
        with rasterio.open(bamboo_mask_path) as bds:
            sampled, in_dom = _sample_raster_window_bilinear(
                bds, lons, lats, bands=(1,), fill_nodata_with_mean=False, order=0
            )
            b_mask = in_dom & (sampled[0] >= 0.5) & (sampled[0] < 200.0)
            if int(np.sum(b_mask)) >= 80:
                keep_mask = b_mask

    px = jx[keep_mask].ravel()
    py = jy[keep_mask].ravel()
    if len(px) > max_candidates:
        idx = rng.choice(len(px), size=max_candidates, replace=False)
        px = px[idx]
        py = py[idx]

    zeros_gz = np.zeros(len(px), dtype=np.float64)
    heights = rng.uniform(8.5, 13.8, size=len(px))
    radii = rng.uniform(1.6, 2.7, size=len(px))
    az_degs = rng.uniform(0.0, 360.0, size=len(px))
    return np.column_stack([px, py, zeros_gz, heights, radii, az_degs]).astype(np.float64)


def _write_v5_terrain_xml(
    scene_id: str,
    out_dir: Path,
    z_mj: np.ndarray,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    dx: float,
    dy: float,
    z_span: float,
    pad_A: Tuple[float, float, float],
    pad_B: Tuple[float, float, float],
    plants: Optional[np.ndarray],
    max_clumps: int = 180,
) -> Dict[str, Any]:
    """Write V5-style terrain.xml with atmospheric lighting, Pad A/B decks, and bamboo clumps."""
    gxA, gyA = grid_gradient_at(z_mj, x_min, y_min, dx, dy, pad_A[0], pad_A[1])
    gxB, gyB = grid_gradient_at(z_mj, x_min, y_min, dx, dy, pad_B[0], pad_B[1])
    quat_A = normal_to_quat_str(-gxA, -gyA, 1.0)
    quat_B = normal_to_quat_str(-gxB, -gyB, 1.0)

    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    rx = 0.5 * (x_max - x_min)
    ry = 0.5 * (y_max - y_min)
    z_elev = max(float(z_span), 1e-3)

    veg_lines: List[str] = []
    clump_count = 0
    veg_geom_count = 0
    if plants is not None and len(plants) > 0:
        sel_plants, dA, dB, d_seg = _select_spatial_bamboo_clumps(
            plants,
            (pad_A[0], pad_A[1]),
            (pad_B[0], pad_B[1]),
            x_min,
            x_max,
            y_min,
            y_max,
            max_clumps=max_clumps,
        )
        if len(sel_plants) > 0:
            veg_lines, veg_geom_count = _build_natural_bamboo_clusters_xml(
                sel_plants, dA, dB, d_seg, z_mj, x_min, y_min, dx, dy
            )
            clump_count = int(len(sel_plants))

    pad_a_lines = _build_pad_a_xml(pad_A, quat_A, z_mj, x_min, y_min, dx, dy)
    pad_b_lines = _build_pad_b_xml(pad_B, quat_B, z_mj, x_min, y_min, dx, dy)

    mid_x = 0.5 * (pad_A[0] + pad_B[0])
    mid_y = 0.5 * (pad_A[1] + pad_B[1])
    top_l = max(pad_A[2], pad_B[2]) + 320.0

    leaf_hues = [
        "0.18 0.38 0.16 0.96",
        "0.22 0.44 0.18 0.96",
        "0.26 0.48 0.19 0.96",
        "0.16 0.36 0.15 0.96",
        "0.29 0.51 0.22 0.96",
    ]
    culm_hues = [
        "0.43 0.50 0.23 1.0",
        "0.48 0.55 0.26 1.0",
        "0.39 0.46 0.21 1.0",
    ]

    xml_lines: List[str] = [
        f'<mujoco model="terrain_{scene_id}">',
        "  <visual>",
        '    <global offwidth="1920" offheight="1080"/>',
        '    <quality shadowsize="4096"/>',
        '    <map fogstart="220" fogend="920" znear="0.001" zfar="50.0"/>',
        '    <rgba haze="0.74 0.82 0.90 1"/>',
        '    <headlight ambient="0.28 0.30 0.33" diffuse="0.36 0.36 0.35" specular="0.06 0.06 0.06"/>',
        "  </visual>",
        "  <asset>",
        '    <texture name="valley_skybox" type="skybox" builtin="gradient" rgb1="0.46 0.66 0.88" rgb2="0.82 0.89 0.95" width="512" height="512"/>',
        f'    <hfield name="{MJCF_NAMES["hfield"]}" file="hfield.bin" size="{rx:.6f} {ry:.6f} {z_elev:.6f} 10.00"/>',
        '    <texture name="terrain_tex" type="2d" file="texture.png"/>',
        '    <material name="terrain_mat" texture="terrain_tex" texuniform="false" texrepeat="1 1" specular="0.03" shininess="0.05" reflectance="0.0"/>',
    ]
    for idx, rgba in enumerate(leaf_hues):
        xml_lines.append(
            f'    <material name="bamboo_leaf_mat_{idx}" rgba="{rgba}" specular="0.02" shininess="0.02" roughness="0.95" reflectance="0.0"/>'
        )
    for idx, rgba in enumerate(culm_hues):
        xml_lines.append(
            f'    <material name="bamboo_culm_mat_{idx}" rgba="{rgba}" specular="0.05" shininess="0.08" roughness="0.85" reflectance="0.0"/>'
        )
    xml_lines.extend([
        "  </asset>",
        "  <worldbody>",
        f'    <light name="sun_light" pos="{mid_x - 140.0:.2f} {mid_y - 180.0:.2f} {top_l:.2f}" dir="0.38 0.44 -0.81" directional="true" diffuse="0.86 0.78 0.66" specular="0.18 0.15 0.12" castshadow="true"/>',
        f'    <light name="fill_light" pos="{mid_x + 160.0:.2f} {mid_y + 180.0:.2f} {top_l:.2f}" dir="-0.32 -0.36 -0.87" directional="true" diffuse="0.32 0.40 0.52" specular="0.02 0.02 0.02" castshadow="false"/>',
        f'    <geom name="{MJCF_NAMES["terrain_geom"]}" type="hfield" hfield="{MJCF_NAMES["hfield"]}" material="terrain_mat" pos="{cx:.6f} {cy:.6f} 0.000000" condim="3" friction="0.9 0.05 0.01" group="0"/>',
        f'    <site name="{MJCF_NAMES["site_A"]}" pos="{pad_A[0]:.4f} {pad_A[1]:.4f} {pad_A[2]:.4f}" size="1.5 0.05" type="cylinder" rgba="0.15 0.85 0.25 0.0"/>',
        f'    <site name="{MJCF_NAMES["site_B"]}" pos="{pad_B[0]:.4f} {pad_B[1]:.4f} {pad_B[2]:.4f}" size="1.5 0.05" type="cylinder" rgba="0.95 0.45 0.10 0.0"/>',
    ])
    xml_lines.extend(pad_a_lines)
    xml_lines.extend(pad_b_lines)
    xml_lines.extend(veg_lines)
    xml_lines.extend(["  </worldbody>", "</mujoco>", ""])

    terrain_xml_path = out_dir / "terrain.xml"
    terrain_xml_path.write_text("\n".join(xml_lines), encoding="utf-8")
    return {
        "terrain_xml_path": str(terrain_xml_path),
        "vegetation_clump_count": clump_count,
        "vegetation_geom_count": veg_geom_count,
        "total_pad_geom_count": len([l for l in (pad_a_lines + pad_b_lines) if "<geom " in l]),
        "pad_a_slope_deg": float(math.degrees(math.atan(math.hypot(gxA, gyA)))),
        "pad_b_slope_deg": float(math.degrees(math.atan(math.hypot(gxB, gyB)))),
    }


def build_site_v5_scene(
    site_row: Dict[str, Any],
    out_dir: Union[str, Path],
    pad_m: float = 220.0,
    grid_step_m: float = 5.0,
    fabdem_path: Union[str, Path] = DEFAULT_FABDEM_PATH,
    s2_path: Optional[Union[str, Path]] = DEFAULT_S2_PATH,
    bamboo_mask_path: Optional[Union[str, Path]] = DEFAULT_BAMBOO_MASK_PATH,
    max_clumps: int = 180,
) -> Dict[str, Any]:
    """Build a full V5 MuJoCo scene bundle from real FABDEM + S2 + bamboo cover."""
    site_id = str(site_row["site_id"])
    lonA = float(site_row["base_lon"])
    latA = float(site_row["base_lat"])
    lonB = float(site_row["far_lon"])
    latB = float(site_row["far_lat"])

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    crs_enu = CRS.from_proj4(
        f"+proj=aeqd +lat_0={latA} +lon_0={lonA} +datum=WGS84 +units=m +no_defs"
    )
    wgs84_to_enu = Transformer.from_crs("EPSG:4326", crs_enu, always_xy=True)
    enu_to_wgs84 = Transformer.from_crs(crs_enu, "EPSG:4326", always_xy=True)

    eB, nB = wgs84_to_enu.transform(lonB, latB)
    dist_AB = float(math.hypot(eB, nB))
    if dist_AB < 10.0:
        raise ValueError(f"Endpoints too close ({dist_AB:.2f} m) for {site_id}")

    ux = float(eB / dist_AB)
    uy = float(nB / dist_AB)
    azimuth_deg = float((math.degrees(math.atan2(eB, nB)) + 360.0) % 360.0)

    x_min = -math.ceil(pad_m / grid_step_m) * grid_step_m
    x_max = math.ceil((dist_AB + pad_m) / grid_step_m) * grid_step_m
    y_min = -math.ceil(pad_m / grid_step_m) * grid_step_m
    y_max = math.ceil(pad_m / grid_step_m) * grid_step_m

    nx = int(round((x_max - x_min) / grid_step_m)) + 1
    ny = int(round((y_max - y_min) / grid_step_m)) + 1
    dx = float((x_max - x_min) / (nx - 1))
    dy = float((y_max - y_min) / (ny - 1))

    xs = np.linspace(x_min, x_max, nx, dtype=np.float64)
    ys = np.linspace(y_min, y_max, ny, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys)

    ee = ux * xx - uy * yy
    nn = uy * xx + ux * yy
    lons, lats = enu_to_wgs84.transform(ee, nn)

    with rasterio.open(fabdem_path) as fab:
        z_sampled, in_fab = _sample_raster_window_bilinear(
            fab, lons, lats, bands=(1,), fill_nodata_with_mean=True, order=3
        )
        if float(np.mean(in_fab)) < 0.99:
            raise ValueError(f"Site {site_id} partially outside FABDEM ({np.mean(in_fab):.3f})")
        z_abs = z_sampled[0]

    z_origin = float(np.min(z_abs))
    z_mj = (z_abs - z_origin).astype(np.float32)
    z_span = float(np.max(z_mj))

    z_grid_path, hfield_png_path, hfield_bin_path = write_hfield_files(z_mj, z_span, out_dir)

    s2_resolved = Path(s2_path) if s2_path is not None else None
    tex_img, tex_source = _sample_s2_or_fallback_texture(
        s2_resolved, enu_to_wgs84, ux, uy, x_min, x_max, y_min, y_max, z_mj, dx, dy
    )
    texture_path = out_dir / "texture.png"
    tex_img.convert("RGB").save(texture_path)
    s2_alias = out_dir / "s2_texture.png"
    if not s2_alias.exists():
        try:
            s2_alias.symlink_to("texture.png")
        except OSError:
            shutil.copy2(texture_path, s2_alias)

    pad_A_xy = (0.0, 0.0)
    pad_B_xy = (dist_AB, 0.0)
    zA = bilinear_sample_grid(z_mj, x_min, y_min, dx, dy, pad_A_xy[0], pad_A_xy[1])
    zB = bilinear_sample_grid(z_mj, x_min, y_min, dx, dy, pad_B_xy[0], pad_B_xy[1])
    pad_A = (float(pad_A_xy[0]), float(pad_A_xy[1]), float(zA))
    pad_B = (float(pad_B_xy[0]), float(pad_B_xy[1]), float(zB))

    seed = abs(hash(site_id)) % (2**31 - 1)
    plants = _sample_bamboo_plants_for_patch(
        Path(bamboo_mask_path) if bamboo_mask_path is not None else None,
        enu_to_wgs84,
        ux,
        uy,
        x_min,
        x_max,
        y_min,
        y_max,
        seed=seed,
    )
    plants_path = out_dir / "bamboo_plants.npy"
    np.save(plants_path, plants.astype(np.float32))

    xml_info = _write_v5_terrain_xml(
        scene_id=site_id,
        out_dir=out_dir,
        z_mj=z_mj,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        dx=dx,
        dy=dy,
        z_span=z_span,
        pad_A=pad_A,
        pad_B=pad_B,
        plants=plants,
        max_clumps=max_clumps,
    )

    slope_mean, slope_max = compute_slope_stats(z_mj, dx, dy)
    dz_m = float(pad_B[2] - pad_A[2])

    meta: Dict[str, Any] = {
        "scene_id": site_id,
        "site_id": site_id,
        "source": "FABDEM_pingshan",
        "texture_source": tex_source,
        "z_origin": z_origin,
        "x_min": float(x_min),
        "x_max": float(x_max),
        "y_min": float(y_min),
        "y_max": float(y_max),
        "nx": int(nx),
        "ny": int(ny),
        "dx": float(dx),
        "dy": float(dy),
        "z_span": z_span,
        "pad_A": [pad_A[0], pad_A[1], pad_A[2]],
        "pad_B": [pad_B[0], pad_B[1], pad_B[2]],
        "distance_m": dist_AB,
        "dz_m": dz_m,
        "slope_deg_mean": slope_mean,
        "slope_deg_max": slope_max,
        "pad_a_slope_deg": xml_info["pad_a_slope_deg"],
        "pad_b_slope_deg": xml_info["pad_b_slope_deg"],
        "lon_lat_A": [lonA, latA],
        "lon_lat_B": [lonB, latB],
        "azimuth_deg": azimuth_deg,
        "track_xy": [[0.0, 0.0], [dist_AB, 0.0]],
        "z_grid_path": str(z_grid_path),
        "hfield_png_path": str(hfield_png_path),
        "hfield_bin_path": str(hfield_bin_path),
        "texture_path": str(texture_path),
        "bamboo_plants_path": str(plants_path),
        "terrain_xml_path": xml_info["terrain_xml_path"],
        "vegetation_clump_count": xml_info["vegetation_clump_count"],
        "vegetation_geom_count": xml_info["vegetation_geom_count"],
        "total_pad_geom_count": xml_info["total_pad_geom_count"],
    }
    meta_path = out_dir / "scene_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    site_spec: Dict[str, Any] = {
        "site_id": site_id,
        "scene_dir": str(out_dir),
        "terrain_xml": xml_info["terrain_xml_path"],
        "scene_meta_path": str(meta_path),
        "d_m": round(dist_AB, 3),
        "dh_m": round(dz_m, 3),
        "haul_direction": "downhill" if dz_m >= 0.0 else "uphill",
        "slope_far_deg": float(site_row["slope_far_deg"]),
        "slope_base_deg": float(site_row["slope_base_deg"]),
        "dem_slope_mean_deg": round(slope_mean, 3),
        "dem_slope_max_deg": round(slope_max, 3),
        "slope_bin": str(site_row["slope_bin"]),
        "elev_base_m": round(z_origin + pad_A[2], 2),
        "elev_far_m": round(z_origin + pad_B[2], 2),
        "pad_a_xy": [round(pad_A[0], 3), round(pad_A[1], 3)],
        "pad_b_xy": [round(pad_B[0], 3), round(pad_B[1], 3)],
        "pad_a_xyz": [round(pad_A[0], 3), round(pad_A[1], 3), round(pad_A[2], 3)],
        "pad_b_xyz": [round(pad_B[0], 3), round(pad_B[1], 3), round(pad_B[2], 3)],
        "base_lon": lonA,
        "base_lat": latA,
        "far_lon": lonB,
        "far_lat": latB,
        "azimuth_deg": round(azimuth_deg, 2),
        "county_name": str(site_row["county_name"]),
        "emp_n_sorties": int(site_row["emp_n_sorties"]),
        "emp_n_battery_sorties": int(site_row["emp_n_battery_sorties"]),
        "emp_mean_laps": float(site_row["emp_mean_laps"]),
        "emp_med_payload_kg": float(site_row["emp_med_payload_kg"]),
        "emp_med_total_payload_kg": float(site_row["emp_med_total_payload_kg"]),
        "emp_mean_end_soc": float(site_row["emp_mean_end_soc"]),
        "emp_mean_start_soc": float(site_row["emp_mean_start_soc"]),
        "emp_mean_flight_s": float(site_row["emp_mean_flight_s"]),
        "emp_med_range_m": float(site_row["emp_med_range_m"]),
        "emp_med_dh_m": float(site_row["emp_med_dh_m"]),
        "texture_source": tex_source,
        "vegetation_clump_count": xml_info["vegetation_clump_count"],
    }
    return site_spec


def build_all_20_sites(
    scenes_root: Union[str, Path] = SCENES_20_DIR,
    manifest_path: Union[str, Path] = MANIFEST_PATH,
    parquet_path: Union[str, Path] = PARQUET_PATH,
    fabdem_path: Union[str, Path] = DEFAULT_FABDEM_PATH,
    s2_path: Optional[Union[str, Path]] = DEFAULT_S2_PATH,
    bamboo_mask_path: Optional[Union[str, Path]] = DEFAULT_BAMBOO_MASK_PATH,
    pad_m: float = 220.0,
    grid_step_m: float = 5.0,
    max_clumps: int = 180,
) -> List[Dict[str, Any]]:
    """Select and build all 20 real Zhushan DEM scenes and write manifest_20sites.json."""
    scenes_root = Path(scenes_root).resolve()
    scenes_root.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(manifest_path).resolve()

    selected = select_20_diverse_sites(parquet_path=parquet_path, fabdem_path=fabdem_path)
    specs: List[Dict[str, Any]] = []
    for idx, row in enumerate(selected, 1):
        sid = str(row["site_id"])
        t0 = time.perf_counter()
        spec = build_site_v5_scene(
            site_row=row,
            out_dir=scenes_root / sid,
            pad_m=pad_m,
            grid_step_m=grid_step_m,
            fabdem_path=fabdem_path,
            s2_path=s2_path,
            bamboo_mask_path=bamboo_mask_path,
            max_clumps=max_clumps,
        )
        dt_s = time.perf_counter() - t0
        specs.append(spec)
        print(
            f"[{idx:02d}/20] {sid} ({spec['slope_bin']}, {spec['haul_direction']}) "
            f"d={spec['d_m']:.1f}m dh={spec['dh_m']:+.1f}m slope={spec['slope_far_deg']:.1f}° "
            f"n={spec['emp_n_sorties']} laps={spec['emp_mean_laps']:.2f} "
            f"q={spec['emp_med_payload_kg']:.1f}kg soc={spec['emp_mean_end_soc']:.1f}% "
            f"clumps={spec['vegetation_clump_count']} ({dt_s:.2f}s)",
            flush=True,
        )

    payload = {
        "version": "1.0",
        "source_parquet": str(parquet_path),
        "source_dem": str(fabdem_path),
        "source_s2": str(s2_path) if s2_path else None,
        "source_bamboo_mask": str(bamboo_mask_path) if bamboo_mask_path else None,
        "n_sites": len(specs),
        "slope_bin_counts": {
            lbl: sum(1 for s in specs if s["slope_bin"] == lbl) for lbl, _, _ in SLOPE_BINS
        },
        "haul_direction_counts": {
            "downhill": sum(1 for s in specs if s["haul_direction"] == "downhill"),
            "uphill": sum(1 for s in specs if s["haul_direction"] == "uphill"),
        },
        "sites": specs,
    }
    manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return specs


def load_site_manifest(manifest_path: Union[str, Path] = MANIFEST_PATH) -> List[Dict[str, Any]]:
    """Load list of 20 Zhushan site spec dicts from manifest_20sites.json."""
    p = Path(manifest_path)
    if not p.exists():
        raise FileNotFoundError(f"Site manifest not found: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict) and isinstance(raw.get("sites"), list):
        return raw["sites"]
    raise ValueError(f"Unexpected manifest format in {p}")


def get_site_spec(
    site_id: str,
    manifest_path: Union[str, Path] = MANIFEST_PATH,
) -> Dict[str, Any]:
    """Look up a single site specification dict by site_id."""
    specs = load_site_manifest(manifest_path)
    for item in specs:
        if str(item.get("site_id")) == str(site_id):
            return item
    if Path(manifest_path).resolve() == MANIFEST_PATH.resolve():
        try:
            from zhushan_env.universal_region_builder import get_any_site_spec
            return get_any_site_spec(site_id)
        except Exception:
            pass
    available = [str(item.get("site_id")) for item in specs]
    raise KeyError(f"Unknown site_id '{site_id}'. Available: {available}")


def build_dynamic_pad_scene(
    site_id: str,
    pad_a_xy: Sequence[float],
    pad_b_xy: Optional[Sequence[float]] = None,
    out_dir: Optional[Union[str, Path]] = None,
    max_clumps: int = 180,
    max_pad_slope_deg: float = 25.0,
    edge_margin_m: float = 12.0,
    manifest_path: Union[str, Path] = MANIFEST_PATH,
) -> Dict[str, Any]:
    """Dynamically place Pad A (and optional Pad B) anywhere on an existing site's DEM patch.

    Samples ground elevation on `z_grid.npy`, evaluates local pad slope & flatness & clearance,
    re-clears bamboo clumps around the new Pad A & flight corridor, and emits ready-to-load
    `terrain.xml` + `scene_meta.json` (symlinking static hfield/texture assets for speed).
    """
    spec = get_site_spec(site_id, manifest_path=manifest_path)
    base_dir = Path(spec["scene_dir"]).resolve()
    base_meta = json.loads((base_dir / "scene_meta.json").read_text(encoding="utf-8"))

    z_mj = np.load(base_dir / "z_grid.npy").astype(np.float32)
    x_min = float(base_meta["x_min"])
    x_max = float(base_meta["x_max"])
    y_min = float(base_meta["y_min"])
    y_max = float(base_meta["y_max"])
    dx = float(base_meta["dx"])
    dy = float(base_meta["dy"])
    z_span = float(base_meta["z_span"])
    z_origin = float(base_meta["z_origin"])

    ax, ay = float(pad_a_xy[0]), float(pad_a_xy[1])
    if pad_b_xy is None:
        bx, by = float(base_meta["pad_B"][0]), float(base_meta["pad_B"][1])
    else:
        bx, by = float(pad_b_xy[0]), float(pad_b_xy[1])

    in_bounds_a = (
        (x_min + edge_margin_m <= ax <= x_max - edge_margin_m)
        and (y_min + edge_margin_m <= ay <= y_max - edge_margin_m)
    )
    in_bounds_b = (
        (x_min + edge_margin_m <= bx <= x_max - edge_margin_m)
        and (y_min + edge_margin_m <= by <= y_max - edge_margin_m)
    )
    in_bounds = bool(in_bounds_a and in_bounds_b)

    ax_s = float(np.clip(ax, x_min + 6.0, x_max - 6.0))
    ay_s = float(np.clip(ay, y_min + 6.0, y_max - 6.0))
    bx_s = float(np.clip(bx, x_min + 6.0, x_max - 6.0))
    by_s = float(np.clip(by, y_min + 6.0, y_max - 6.0))

    zA = bilinear_sample_grid(z_mj, x_min, y_min, dx, dy, ax_s, ay_s)
    zB = bilinear_sample_grid(z_mj, x_min, y_min, dx, dy, bx_s, by_s)
    pad_A = (ax_s, ay_s, float(zA))
    pad_B = (bx_s, by_s, float(zB))

    ring_zs = [
        bilinear_sample_grid(z_mj, x_min, y_min, dx, dy, ax_s + ox, ay_s + oy)
        for ox in (-3.0, 0.0, 3.0)
        for oy in (-3.0, 0.0, 3.0)
    ]
    pad_a_flatness_m = float(max(ring_zs) - min(ring_zs))

    corridor_dist_m = float(math.hypot(bx_s - ax_s, by_s - ay_s))
    dz_m = float(zB - zA)

    if out_dir is None:
        tag = f"{site_id}_pa_{ax_s:+.1f}_{ay_s:+.1f}".replace(".", "p")
        out_path = (SCENES_20_DIR / "_dynamic" / tag).resolve()
    else:
        out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    for fname in ("hfield.bin", "hfield.png", "z_grid.npy", "texture.png", "s2_texture.png"):
        src_p = base_dir / fname
        dst_p = out_path / fname
        if src_p.exists() and src_p.resolve() != dst_p.resolve():
            if dst_p.exists() or dst_p.is_symlink():
                dst_p.unlink()
            try:
                dst_p.symlink_to(src_p)
            except OSError:
                shutil.copy2(src_p, dst_p)

    plants: Optional[np.ndarray] = None
    plants_file = base_dir / "bamboo_plants.npy"
    if plants_file.exists():
        plants = np.load(plants_file).astype(np.float64)

    xml_info = _write_v5_terrain_xml(
        scene_id=f"{site_id}_dyn",
        out_dir=out_path,
        z_mj=z_mj,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        dx=dx,
        dy=dy,
        z_span=z_span,
        pad_A=pad_A,
        pad_B=pad_B,
        plants=plants,
        max_clumps=max_clumps,
    )

    pad_a_slope_deg = float(xml_info["pad_a_slope_deg"])
    pad_b_slope_deg = float(xml_info["pad_b_slope_deg"])
    pad_a_slope_ok = bool(pad_a_slope_deg <= max_pad_slope_deg)
    pad_clearance_ok = bool(in_bounds and corridor_dist_m >= 20.0)

    dyn_meta = dict(base_meta)
    dyn_meta.update({
        "scene_id": f"{site_id}_dyn",
        "base_site_id": site_id,
        "is_dynamic_pad": True,
        "pad_A": [pad_A[0], pad_A[1], pad_A[2]],
        "pad_B": [pad_B[0], pad_B[1], pad_B[2]],
        "distance_m": corridor_dist_m,
        "dz_m": dz_m,
        "elev_base_m": z_origin + pad_A[2],
        "elev_far_m": z_origin + pad_B[2],
        "pad_a_slope_deg": pad_a_slope_deg,
        "pad_b_slope_deg": pad_b_slope_deg,
        "pad_a_flatness_m": pad_a_flatness_m,
        "pad_a_slope_ok": pad_a_slope_ok,
        "in_bounds": in_bounds,
        "pad_clearance_ok": pad_clearance_ok,
        "track_xy": [[pad_A[0], pad_A[1]], [pad_B[0], pad_B[1]]],
        "z_grid_path": str(out_path / "z_grid.npy"),
        "hfield_png_path": str(out_path / "hfield.png"),
        "hfield_bin_path": str(out_path / "hfield.bin"),
        "texture_path": str(out_path / "texture.png"),
        "terrain_xml_path": xml_info["terrain_xml_path"],
        "vegetation_clump_count": xml_info["vegetation_clump_count"],
        "vegetation_geom_count": xml_info["vegetation_geom_count"],
        "total_pad_geom_count": xml_info["total_pad_geom_count"],
    })
    meta_path = out_path / "scene_meta.json"
    meta_path.write_text(json.dumps(dyn_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "site_id": site_id,
        "out_dir": str(out_path),
        "terrain_xml_path": xml_info["terrain_xml_path"],
        "scene_meta_path": str(meta_path),
        "scene_meta": dyn_meta,
        "pad_A": [pad_A[0], pad_A[1], pad_A[2]],
        "pad_B": [pad_B[0], pad_B[1], pad_B[2]],
        "distance_m": corridor_dist_m,
        "dz_m": dz_m,
        "pad_a_slope_deg": pad_a_slope_deg,
        "pad_b_slope_deg": pad_b_slope_deg,
        "pad_a_flatness_m": pad_a_flatness_m,
        "in_bounds": in_bounds,
        "pad_a_slope_ok": pad_a_slope_ok,
        "pad_clearance_ok": pad_clearance_ok,
    }


def verify_all_20_scenes(
    manifest_path: Union[str, Path] = MANIFEST_PATH,
    n_steps: int = 100,
    airframe: str = "T100S",
) -> Dict[str, Any]:
    """Load ALL 20 built terrain.xml + build_v5_world_mjcf in MuJoCo and run 100 steps each + dynamic Pad A test."""
    import mujoco
    from contracts.schema import SimConfig
    from v5_irl.mujoco_v5.airframes_v5 import build_v5_world_mjcf

    specs = load_site_manifest(manifest_path)
    cfg = SimConfig()
    results: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="verify_20sites_") as tmpdir:
        tmp_root = Path(tmpdir)
        for sp in specs:
            sid = sp["site_id"]
            t_xml = Path(sp["terrain_xml"])
            meta = json.loads(Path(sp["scene_meta_path"]).read_text(encoding="utf-8"))
            out_xml = tmp_root / f"{sid}_world.xml"
            build_v5_world_mjcf(str(t_xml), meta, airframe, cfg, out_xml, start_attached=False)
            xml_str = out_xml.read_text(encoding="utf-8")
            model = mujoco.MjModel.from_xml_string(xml_str)
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)

            site_a_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, MJCF_NAMES["site_A"])
            site_b_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, MJCF_NAMES["site_B"])
            pos_a = data.site_xpos[site_a_id].copy()
            pos_b = data.site_xpos[site_b_id].copy()

            for _ in range(n_steps):
                mujoco.mj_step(model, data)

            finite_ok = bool(np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)))
            h_ok = bool(
                math.isfinite(float(pos_a[2]))
                and math.isfinite(float(pos_b[2]))
                and 0.0 <= float(pos_a[2]) <= float(meta["z_span"]) + 1.0
                and 0.0 <= float(pos_b[2]) <= float(meta["z_span"]) + 1.0
            )
            ok = finite_ok and h_ok
            results.append({
                "site_id": sid,
                "ok": ok,
                "ngeom": int(model.ngeom),
                "site_A_z": round(float(pos_a[2]), 3),
                "site_B_z": round(float(pos_b[2]), 3),
                "sim_time_s": round(float(data.time), 3),
            })
            if not ok:
                raise RuntimeError(f"Verification FAILED for {sid}: {results[-1]}")

        # Dynamic Pad A placement test on first site
        test_sid = specs[0]["site_id"]
        dyn_out = tmp_root / "dyn_pad_test"
        dyn = build_dynamic_pad_scene(test_sid, pad_a_xy=(35.0, -40.0), out_dir=dyn_out)
        dyn_world = tmp_root / "dyn_world.xml"
        build_v5_world_mjcf(
            dyn["terrain_xml_path"], dyn["scene_meta"], airframe, cfg, dyn_world, start_attached=False
        )
        m_dyn = mujoco.MjModel.from_xml_string(dyn_world.read_text(encoding="utf-8"))
        d_dyn = mujoco.MjData(m_dyn)
        mujoco.mj_forward(m_dyn, d_dyn)
        site_a_id = mujoco.mj_name2id(m_dyn, mujoco.mjtObj.mjOBJ_SITE, MJCF_NAMES["site_A"])
        dyn_pos_a = d_dyn.site_xpos[site_a_id].copy()
        for _ in range(n_steps):
            mujoco.mj_step(m_dyn, d_dyn)
        dyn_ok = bool(
            np.all(np.isfinite(d_dyn.qpos))
            and abs(float(dyn_pos_a[0]) - 35.0) < 1e-3
            and abs(float(dyn_pos_a[1]) - (-40.0)) < 1e-3
            and abs(float(dyn_pos_a[2]) - float(dyn["pad_A"][2])) < 1e-2
        )
        if not dyn_ok:
            raise RuntimeError(f"Dynamic Pad A verification FAILED: pos_a={dyn_pos_a}, dyn={dyn}")

    return {
        "n_verified": sum(1 for r in results if r["ok"]),
        "n_total": len(results),
        "n_steps_per_scene": n_steps,
        "airframe": airframe,
        "dynamic_pad_test": {
            "site_id": test_sid,
            "pad_a_xy": [35.0, -40.0],
            "pad_A_xyz": [round(float(x), 3) for x in dyn["pad_A"]],
            "distance_m": round(float(dyn["distance_m"]), 3),
            "dz_m": round(float(dyn["dz_m"]), 3),
            "pad_a_slope_deg": round(float(dyn["pad_a_slope_deg"]), 3),
            "pad_a_flatness_m": round(float(dyn["pad_a_flatness_m"]), 3),
            "pad_a_slope_ok": bool(dyn["pad_a_slope_ok"]),
            "pad_clearance_ok": bool(dyn["pad_clearance_ok"]),
            "mujoco_ok": dyn_ok,
        },
        "per_site": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & verify 20-site Zhushan DEM scene library")
    parser.add_argument("--build", action="store_true", help="Build all 20 scenes + manifest")
    parser.add_argument("--verify", action="store_true", help="Verify all 20 scenes + dynamic Pad A in MuJoCo")
    args = parser.parse_args()

    if not args.build and not args.verify:
        args.build = True
        args.verify = True

    if args.build:
        t0 = time.perf_counter()
        specs = build_all_20_sites()
        print(f"Built {len(specs)} scenes in {time.perf_counter() - t0:.2f}s -> {MANIFEST_PATH}")

    if args.verify:
        t0 = time.perf_counter()
        res = verify_all_20_scenes()
        print(
            f"VERIFIED {res['n_verified']}/{res['n_total']} scenes ({res['n_steps_per_scene']} steps each, "
            f"{res['airframe']}) + dynamic Pad A test ok={res['dynamic_pad_test']['mujoco_ok']} "
            f"in {time.perf_counter() - t0:.2f}s"
        )
        print("Dynamic Pad A test:", json.dumps(res["dynamic_pad_test"], indent=2))


if __name__ == "__main__":
    main()
