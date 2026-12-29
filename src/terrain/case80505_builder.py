"""Scene builder for the flagship case80505 bamboo transport benchmark."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import numpy as np
from PIL import Image

from src.terrain.scene_io import bilinear_sample_grid, write_scene_bundle

DEFAULT_CASE80505_DIR = Path("/data/bamboo_econ_20261103/haotian_site/public/data/case80505")
DEFAULT_OUT_DIR = Path("/data/bamboo_mujoco_sim/assets/scenes/case80505")


def _select_bamboo_clumps(
    plants: np.ndarray,
    pad_A_xy: Tuple[float, float],
    pad_B_xy: Tuple[float, float],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    max_clumps: int = 360,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Filter bamboo clumps away from pads & A-B corridor and select representative subset.

    Returns:
        (selected_plants, dA, dB, d_seg)
    """
    px = plants[:, 0]
    py = plants[:, 1]

    dA = np.hypot(px - pad_A_xy[0], py - pad_A_xy[1])
    dB = np.hypot(px - pad_B_xy[0], py - pad_B_xy[1])

    # Distance to A-B line segment in XY
    abx = pad_B_xy[0] - pad_A_xy[0]
    aby = pad_B_xy[1] - pad_A_xy[1]
    ab_len2 = abx * abx + aby * aby
    if ab_len2 > 1e-9:
        t = np.clip(((px - pad_A_xy[0]) * abx + (py - pad_A_xy[1]) * aby) / ab_len2, 0.0, 1.0)
        proj_x = pad_A_xy[0] + t * abx
        proj_y = pad_A_xy[1] + t * aby
        d_seg = np.hypot(px - proj_x, py - proj_y)
    else:
        d_seg = dA

    in_bounds = (
        (px >= x_min + 4.0)
        & (px <= x_max - 4.0)
        & (py >= y_min + 4.0)
        & (py <= y_max - 4.0)
    )
    valid_mask = in_bounds & (dA >= 14.0) & (dB >= 14.0) & (d_seg >= 8.0)

    valid_idx = np.flatnonzero(valid_mask)
    if len(valid_idx) <= max_clumps:
        sel = valid_idx
    else:
        corridor_idx = valid_idx[d_seg[valid_idx] <= 75.0]
        outer_idx = valid_idx[d_seg[valid_idx] > 75.0]

        n_corr = min(len(corridor_idx), int(round(max_clumps * 0.72)))
        n_outer = max_clumps - n_corr

        if len(corridor_idx) > n_corr:
            corr_picks = corridor_idx[np.linspace(0, len(corridor_idx) - 1, n_corr, dtype=int)]
        else:
            corr_picks = corridor_idx

        if len(outer_idx) > n_outer and n_outer > 0:
            outer_picks = outer_idx[np.linspace(0, len(outer_idx) - 1, n_outer, dtype=int)]
        else:
            outer_picks = outer_idx[:n_outer]

        sel = np.concatenate([corr_picks, outer_picks])

    return plants[sel], dA[sel], dB[sel], d_seg[sel]


def _build_vegetation_xml_lines(
    plants: np.ndarray,
    dA: np.ndarray,
    dB: np.ndarray,
    d_seg: np.ndarray,
    z_mj: np.ndarray,
    x_min: float,
    y_min: float,
    dx: float,
    dy: float,
) -> List[str]:
    """Emit MJCF cylinder geoms for bamboo stalks and foliage canopies."""
    lines: List[str] = []
    for i, row in enumerate(plants):
        px, py, _old_gz, height_m, canopy_r, az_deg = (float(v) for v in row)
        z_ground = bilinear_sample_grid(z_mj, x_min, y_min, dx, dy, px, py)

        # Keep collision disabled near takeoff/landing transition zones & inner corridor edges
        collide = (dA[i] >= 20.0) and (dB[i] >= 20.0) and (d_seg[i] >= 10.0)
        contype = "1" if collide else "0"
        conaffinity = "1" if collide else "0"

        stalk_r = 0.32
        stalk_half_h = max(0.42 * height_m, 1.0)
        stalk_z = z_ground + stalk_half_h - 0.25

        canopy_rad = float(np.clip(canopy_r, 0.9, 2.8))
        canopy_half_h = max(0.24 * height_m, 0.8)
        canopy_z = z_ground + 0.74 * height_m

        # Deterministic subtle botanical green variation
        shade = 0.85 + 0.25 * math.sin(math.radians(az_deg))
        r_col = float(np.clip(0.16 * shade, 0.08, 0.30))
        g_col = float(np.clip(0.40 * shade, 0.25, 0.58))
        b_col = float(np.clip(0.14 * shade, 0.08, 0.24))

        lines.append(
            f'    <geom name="bamboo_stalk_{i:03d}" type="cylinder" '
            f'size="{stalk_r:.3f} {stalk_half_h:.3f}" '
            f'pos="{px:.3f} {py:.3f} {stalk_z:.3f}" '
            f'rgba="0.28 0.36 0.16 1.0" '
            f'contype="{contype}" conaffinity="{conaffinity}" group="1"/>'
        )
        lines.append(
            f'    <geom name="bamboo_canopy_{i:03d}" type="cylinder" '
            f'size="{canopy_rad:.3f} {canopy_half_h:.3f}" '
            f'pos="{px:.3f} {py:.3f} {canopy_z:.3f}" '
            f'rgba="{r_col:.3f} {g_col:.3f} {b_col:.3f} 0.85" '
            f'contype="0" conaffinity="0" group="1"/>'
        )
    return lines


def build_case80505_scene(
    out_dir: Union[str, Path] = DEFAULT_OUT_DIR,
    terrain_json_path: Union[str, Path] = DEFAULT_CASE80505_DIR / "terrain.json",
    texture_path: Union[str, Path] = DEFAULT_CASE80505_DIR / "terrain_texture_r3_summer.png",
    vegetation_json_path: Union[str, Path] = DEFAULT_CASE80505_DIR / "terrain_vegetation.json",
    max_clumps: int = 360,
) -> Dict[str, Any]:
    """Build complete MuJoCo scene bundle for case80505."""
    terrain_json_path = Path(terrain_json_path)
    texture_path = Path(texture_path)
    vegetation_json_path = Path(vegetation_json_path)

    with terrain_json_path.open("r", encoding="utf-8") as f:
        tj = json.load(f)

    x_arr = np.asarray(tj["x"], dtype=np.float64)
    y_arr = np.asarray(tj["y"], dtype=np.float64)
    z_abs = np.asarray(tj["z"], dtype=np.float64)  # shape (ny=93, nx=129)

    nx = len(x_arr)
    ny = len(y_arr)
    if z_abs.shape != (ny, nx):
        raise ValueError(f"Expected z shape ({ny}, {nx}), got {z_abs.shape}")

    x_min, x_max = float(x_arr[0]), float(x_arr[-1])
    y_min, y_max = float(y_arr[0]), float(y_arr[-1])
    dx = float((x_max - x_min) / (nx - 1))
    dy = float((y_max - y_min) / (ny - 1))

    pad_A_xy = (float(tj["a"][0]), float(tj["a"][1]))
    pad_B_xy = (float(tj["b"][0]), float(tj["b"][1]))

    z_origin = float(np.min(z_abs))
    z_mj = (z_abs - z_origin).astype(np.float32)

    # Load satellite texture (verified: top row maps to +Y, left col maps to -X)
    tex_img = Image.open(texture_path).convert("RGB")

    # Build filtered bamboo vegetation cylinders aligned to z_mj
    veg_lines: List[str] = []
    clump_count = 0
    if vegetation_json_path.exists():
        with vegetation_json_path.open("r", encoding="utf-8") as f:
            vj = json.load(f)
        plants = np.asarray(vj["plants"], dtype=np.float64)
        sel_plants, dA, dB, d_seg = _select_bamboo_clumps(
            plants, pad_A_xy, pad_B_xy, x_min, x_max, y_min, y_max, max_clumps=max_clumps
        )
        veg_lines = _build_vegetation_xml_lines(
            sel_plants, dA, dB, d_seg, z_mj, x_min, y_min, dx, dy
        )
        clump_count = int(len(sel_plants))

    track_xy = [[float(pt[0]), float(pt[1])] for pt in tj.get("track_xy", [])]

    return write_scene_bundle(
        scene_id="case80505",
        out_dir=Path(out_dir),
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
        vegetation_xml_lines=veg_lines,
        extra_meta={
            "source": "case80505_dem12_r3_summer",
            "texture_source": str(texture_path),
            "vegetation_clump_count": clump_count,
        },
    )
