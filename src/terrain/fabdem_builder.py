"""FABDEM + Sentinel-2 scene builder for arbitrary GPS endpoints and cases.json."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import rasterio
from PIL import Image
from pyproj import CRS, Transformer
from rasterio.windows import Window
from scipy.ndimage import map_coordinates

from src.terrain.scene_io import generate_shaded_relief_texture, write_scene_bundle

DEFAULT_FABDEM_PATH = Path("/data/bamboo_econ_20261103/haotian_site/rasters/FABDEM_pingshan.tif")
DEFAULT_S2_PATH = Path("/data/bamboo_econ_20261103/haotian_site/rasters/county_s2_summer.tif")
DEFAULT_CASES_JSON_PATH = Path("/data/bamboo_econ_20261103/haotian_site/public/data/cases.json")
DEFAULT_SCENES_ROOT = Path("/data/bamboo_mujoco_sim/assets/scenes")


def _sample_raster_window_bilinear(
    ds: rasterio.DatasetReader,
    lons: np.ndarray,
    lats: np.ndarray,
    bands: Tuple[int, ...],
    fill_nodata_with_mean: bool = True,
    order: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Read minimal window from EPSG:4326 raster and bilinear-sample onto (lons, lats).

    Returns:
        (sampled_data with shape (len(bands), *lons.shape), valid_mask with shape lons.shape)
    """
    lon_min, lon_max = float(np.min(lons)), float(np.max(lons))
    lat_min, lat_max = float(np.min(lats)), float(np.max(lats))

    # Full-dataset pixel coordinates via inverse affine transform (pixel center is (col+0.5, row+0.5)).
    inv_t = ~ds.transform
    c0, r1 = inv_t * (lon_min, lat_min)
    c1, r0 = inv_t * (lon_max, lat_max)

    pad_px = 6 if order >= 3 else 3
    col_start = max(0, int(math.floor(min(c0, c1))) - pad_px)
    col_stop = min(ds.width, int(math.ceil(max(c0, c1))) + pad_px + 1)
    row_start = max(0, int(math.floor(min(r0, r1))) - pad_px)
    row_stop = min(ds.height, int(math.ceil(max(r0, r1))) + pad_px + 1)

    if col_stop <= col_start or row_stop <= row_start:
        out = np.zeros((len(bands),) + lons.shape, dtype=np.float64)
        return out, np.zeros(lons.shape, dtype=bool)

    win = Window(col_start, row_start, col_stop - col_start, row_stop - row_start)
    win_transform = ds.window_transform(win)
    sub = ds.read(list(bands), window=win).astype(np.float64)

    # Check domain bounds in pixel-center space of the window
    col_f, row_f = (~win_transform) * (lons, lats)
    col_f = np.asarray(col_f, dtype=np.float64) - 0.5
    row_f = np.asarray(row_f, dtype=np.float64) - 0.5

    h_w, w_w = sub.shape[1], sub.shape[2]
    in_domain = (
        (row_f >= -0.5)
        & (row_f <= h_w - 0.5)
        & (col_f >= -0.5)
        & (col_f <= w_w - 0.5)
    )

    if ds.nodata is not None:
        nodata_mask = np.any(sub == float(ds.nodata), axis=0) | np.any(~np.isfinite(sub), axis=0)
    else:
        nodata_mask = np.any(~np.isfinite(sub), axis=0)

    if fill_nodata_with_mean and np.any(nodata_mask):
        for b_idx in range(sub.shape[0]):
            valid_vals = sub[b_idx][~nodata_mask]
            fill_val = float(np.mean(valid_vals)) if valid_vals.size > 0 else 0.0
            sub[b_idx][nodata_mask] = fill_val

    coords = np.stack([row_f, col_f], axis=0)
    out = np.empty((len(bands),) + lons.shape, dtype=np.float64)
    for b_idx in range(len(bands)):
        out[b_idx] = map_coordinates(sub[b_idx], coords, order=order, mode="nearest")

    return out, in_domain


def _sample_s2_or_fallback_texture(
    s2_path: Optional[Path],
    enu_to_wgs84: Transformer,
    ux: float,
    uy: float,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    z_mj: np.ndarray,
    dx: float,
    dy: float,
) -> Tuple[Image.Image, str]:
    """Sample Sentinel-2 RGB onto local texture grid (row0=+Y), falling back to shaded relief."""
    span_x = x_max - x_min
    span_y = y_max - y_min
    tex_res_m = 2.0
    max_dim = 2048
    tex_w = int(np.clip(round(span_x / tex_res_m), 128, max_dim))
    tex_h = int(np.clip(round(span_y / tex_res_m), 128, max_dim))

    relief_img = generate_shaded_relief_texture(z_mj, dx, dy, out_size_wh=(tex_w, tex_h))

    if s2_path is None or not Path(s2_path).exists():
        return relief_img, "shaded_relief_fallback"

    with rasterio.open(s2_path) as s2:
        # Row 0 maps to +Y (y_max), row tex_h-1 maps to -Y (y_min); col 0 maps to -X (x_min).
        tx_vals = np.linspace(x_min, x_max, tex_w, dtype=np.float64)
        ty_vals = np.linspace(y_max, y_min, tex_h, dtype=np.float64)
        txx, tyy = np.meshgrid(tx_vals, ty_vals)

        tee = ux * txx - uy * tyy
        tnn = uy * txx + ux * tyy
        lons_t, lats_t = enu_to_wgs84.transform(tee, tnn)

        lon_in = (np.max(lons_t) >= s2.bounds.left) and (np.min(lons_t) <= s2.bounds.right)
        lat_in = (np.max(lats_t) >= s2.bounds.bottom) and (np.min(lats_t) <= s2.bounds.top)
        if not (lon_in and lat_in):
            return relief_img, "shaded_relief_fallback"

        s2_rgb, in_domain = _sample_raster_window_bilinear(
            s2, lons_t, lats_t, bands=(1, 2, 3), fill_nodata_with_mean=False
        )
        valid = in_domain & (np.sum(s2_rgb, axis=0) > 1.0)
        coverage = float(np.mean(valid))
        if coverage < 0.10:
            return relief_img, "shaded_relief_fallback"

        # True-color stretch matched to summer Sichuan forest Sentinel-2 uint16 scale
        stretched = np.clip((s2_rgb - 80.0) / 2200.0, 0.0, 1.0) ** 0.65 * 255.0
        rgb_u8 = np.clip(np.round(np.moveaxis(stretched, 0, -1)), 0, 255).astype(np.uint8)

        if coverage < 0.999:
            relief_arr = np.asarray(relief_img, dtype=np.uint8)
            rgb_u8 = np.where(valid[:, :, None], rgb_u8, relief_arr)

        return Image.fromarray(rgb_u8), "county_s2_summer"


def build_scene_from_endpoints(
    lonA: float,
    latA: float,
    lonB: float,
    latB: float,
    scene_id: str,
    out_dir: Optional[Union[str, Path]] = None,
    pad_m: float = 220.0,
    grid_step_m: float = 5.0,
    fabdem_path: Union[str, Path] = DEFAULT_FABDEM_PATH,
    s2_path: Optional[Union[str, Path]] = DEFAULT_S2_PATH,
) -> Dict[str, Any]:
    """Build a MuJoCo terrain scene bundle in a local ENU frame (A at origin, A->B along +X)."""
    if out_dir is None:
        out_dir = DEFAULT_SCENES_ROOT / scene_id
    out_dir = Path(out_dir)

    crs_enu = CRS.from_proj4(
        f"+proj=aeqd +lat_0={float(latA)} +lon_0={float(lonA)} +datum=WGS84 +units=m +no_defs"
    )
    wgs84_to_enu = Transformer.from_crs("EPSG:4326", crs_enu, always_xy=True)
    enu_to_wgs84 = Transformer.from_crs(crs_enu, "EPSG:4326", always_xy=True)

    eB, nB = wgs84_to_enu.transform(float(lonB), float(latB))
    dist_AB = float(math.hypot(eB, nB))
    if dist_AB < 1e-3:
        raise ValueError(f"Endpoints A and B are too close ({dist_AB} m) for scene {scene_id}")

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
    xx, yy = np.meshgrid(xs, ys)  # shape (ny, nx), row 0 = y_min

    ee = ux * xx - uy * yy
    nn = uy * xx + ux * yy
    lons, lats = enu_to_wgs84.transform(ee, nn)

    with rasterio.open(fabdem_path) as fab:
        z_sampled, in_fab = _sample_raster_window_bilinear(
            fab, lons, lats, bands=(1,), fill_nodata_with_mean=True, order=3
        )
        if not np.any(in_fab):
            raise ValueError(
                f"Scene {scene_id} is completely outside FABDEM extent {fab.bounds}"
            )
        z_abs = z_sampled[0]

    z_origin = float(np.min(z_abs))
    z_mj = (z_abs - z_origin).astype(np.float32)

    s2_resolved = Path(s2_path) if s2_path is not None else None
    tex_img, tex_source = _sample_s2_or_fallback_texture(
        s2_resolved, enu_to_wgs84, ux, uy, x_min, x_max, y_min, y_max, z_mj, dx, dy
    )

    pad_A_xy = (0.0, 0.0)
    pad_B_xy = (dist_AB, 0.0)
    track_xy = [[0.0, 0.0], [dist_AB, 0.0]]

    return write_scene_bundle(
        scene_id=scene_id,
        out_dir=out_dir,
        z_abs=z_abs,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        dx=dx,
        dy=dy,
        pad_A_xy=pad_A_xy,
        pad_B_xy=pad_B_xy,
        texture_img=tex_img,
        track_xy=track_xy,
        vegetation_xml_lines=None,
        extra_meta={
            "source": "FABDEM_pingshan",
            "texture_source": tex_source,
            "lon_lat_A": [float(lonA), float(latA)],
            "lon_lat_B": [float(lonB), float(latB)],
            "azimuth_deg": azimuth_deg,
        },
    )


def build_all_cases_scenes(
    cases_json_path: Union[str, Path] = DEFAULT_CASES_JSON_PATH,
    scenes_root: Union[str, Path] = DEFAULT_SCENES_ROOT,
    pad_m: float = 220.0,
    grid_step_m: float = 5.0,
) -> Dict[str, Dict[str, Any]]:
    """Pre-build all scenes listed in cases.json under scenes_root/<case_id>/."""
    cases_json_path = Path(cases_json_path)
    scenes_root = Path(scenes_root)

    with cases_json_path.open("r", encoding="utf-8") as f:
        cases = json.load(f)["cases"]

    results: Dict[str, Dict[str, Any]] = {}
    for entry in cases:
        cid = str(entry["id"])
        lonA, latA = float(entry["start"][0]), float(entry["start"][1])
        lonB, latB = float(entry["end"][0]), float(entry["end"][1])
        meta = build_scene_from_endpoints(
            lonA=lonA,
            latA=latA,
            lonB=lonB,
            latB=latB,
            scene_id=cid,
            out_dir=scenes_root / cid,
            pad_m=pad_m,
            grid_step_m=grid_step_m,
        )
        results[cid] = meta
    return results
