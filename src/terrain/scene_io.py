"""Shared MuJoCo terrain bundle writers and shaded-relief fallback utilities."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from contracts.schema import MJCF_NAMES


def compute_slope_stats(z_grid: np.ndarray, dx: float, dy: float) -> Tuple[float, float]:
    """Compute mean and max terrain slope in degrees."""
    dz_dy, dz_dx = np.gradient(z_grid.astype(np.float64), dy, dx)
    slope_deg = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))
    return float(np.mean(slope_deg)), float(np.max(slope_deg))


def normal_to_quat_str(nx: float, ny: float, nz: float) -> str:
    """Return MuJoCo quaternion 'w x y z' rotating +Z [0,0,1] to unit normal [nx,ny,nz]."""
    n = np.array([nx, ny, nz], dtype=np.float64)
    norm = float(np.linalg.norm(n))
    if norm < 1e-12:
        return "1 0 0 0"
    n /= norm
    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    dot = float(np.clip(np.dot(z_axis, n), -1.0, 1.0))
    if dot > 0.999999:
        return "1 0 0 0"
    if dot < -0.999999:
        return "0 1 0 0"
    axis = np.cross(z_axis, n)
    w = 1.0 + dot
    q = np.array([w, axis[0], axis[1], axis[2]], dtype=np.float64)
    q /= np.linalg.norm(q)
    return f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}"


def bilinear_sample_grid(
    z_grid: np.ndarray, x_min: float, y_min: float, dx: float, dy: float, x: float, y: float
) -> float:
    """Scalar bilinear interpolation on a (ny, nx) grid where row 0 is y_min."""
    ny, nx = z_grid.shape
    fx = float(np.clip((x - x_min) / dx, 0.0, nx - 1.0))
    fy = float(np.clip((y - y_min) / dy, 0.0, ny - 1.0))
    ix = min(int(math.floor(fx)), nx - 2)
    iy = min(int(math.floor(fy)), ny - 2)
    tx = fx - ix
    ty = fy - iy
    return float(
        (1.0 - tx) * (1.0 - ty) * z_grid[iy, ix]
        + tx * (1.0 - ty) * z_grid[iy, ix + 1]
        + (1.0 - tx) * ty * z_grid[iy + 1, ix]
        + tx * ty * z_grid[iy + 1, ix + 1]
    )


def grid_gradient_at(
    z_grid: np.ndarray, x_min: float, y_min: float, dx: float, dy: float, x: float, y: float
) -> Tuple[float, float]:
    """Return local (dz/dx, dz/dy) at (x, y) via bilinear interpolation of grid gradients."""
    dz_dy, dz_dx = np.gradient(z_grid.astype(np.float64), dy, dx)
    gx = bilinear_sample_grid(dz_dx, x_min, y_min, dx, dy, x, y)
    gy = bilinear_sample_grid(dz_dy, x_min, y_min, dx, dy, x, y)
    return gx, gy


def generate_shaded_relief_texture(
    z_mj: np.ndarray,
    dx: float,
    dy: float,
    out_size_wh: Optional[Tuple[int, int]] = None,
    azimuth_deg: float = 315.0,
    altitude_deg: float = 45.0,
) -> Image.Image:
    """Generate a shaded-relief RGB texture oriented with row 0 = +Y, col 0 = -X."""
    dz_dy, dz_dx = np.gradient(z_mj.astype(np.float64), dy, dx)
    slope = np.arctan(np.hypot(dz_dx, dz_dy))
    # Geographic aspect: orientation of steepest descent in (E, N) -> azimuth from North (+Y)
    aspect = np.arctan2(-dz_dx, -dz_dy)

    az_rad = np.radians(azimuth_deg)
    alt_rad = np.radians(altitude_deg)
    zen_rad = 0.5 * np.pi - alt_rad
    hs = np.cos(zen_rad) * np.cos(slope) + np.sin(zen_rad) * np.sin(slope) * np.cos(az_rad - aspect)
    hs = np.clip(0.35 + 0.65 * hs, 0.2, 1.0)

    z_max = max(float(np.max(z_mj)), 1e-3)
    z_norm = np.clip(z_mj / z_max, 0.0, 1.0)

    # Subtropical Sichuan bamboo forest palette: lush deep green valley -> olive/sage ridge
    r_base = 42.0 + 48.0 * z_norm
    g_base = 76.0 + 46.0 * z_norm
    b_base = 44.0 + 30.0 * z_norm

    rgb = np.stack([r_base * hs, g_base * hs, b_base * hs], axis=-1)
    # Orient top row (row 0) to +Y
    rgb = np.flipud(rgb)
    rgb_u8 = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
    img = Image.fromarray(rgb_u8)

    if out_size_wh is not None:
        w, h = int(out_size_wh[0]), int(out_size_wh[1])
        if img.size != (w, h):
            img = img.resize((w, h), resample=Image.Resampling.BILINEAR)
    return img


def write_hfield_files(
    z_mj: np.ndarray, z_span: float, out_dir: Path
) -> Tuple[Path, Path, Path]:
    """Write z_grid.npy, hfield.png (16-bit uint16, row0=+Y), and hfield.bin (float32, row0=-Y)."""
    ny, nx = z_mj.shape
    z_grid_path = out_dir / "z_grid.npy"
    np.save(z_grid_path, z_mj.astype(np.float32))

    denom = max(float(z_span), 1e-3)
    norm = np.clip(z_mj.astype(np.float64) / denom, 0.0, 1.0)

    # MuJoCo PNG reader maps PNG row 0 to +Y (y_max), so flipud before saving hfield.png.
    u16 = np.round(np.flipud(norm) * 65535.0).astype(np.uint16)
    hfield_png_path = out_dir / "hfield.png"
    Image.fromarray(u16).save(hfield_png_path)

    # MuJoCo binary heightfield reader maps row 0 to -Y (y_min) with full float32 precision
    # (avoiding MuJoCo's internal 8-bit PNG truncation that introduces >0.5 m error on steep terrain).
    hfield_bin_path = out_dir / "hfield.bin"
    with hfield_bin_path.open("wb") as f:
        f.write(struct.pack("<ii", ny, nx))
        f.write(norm.astype(np.float32).tobytes(order="C"))

    return z_grid_path, hfield_png_path, hfield_bin_path


def _pad_marker_xml(
    name_prefix: str,
    px: float,
    py: float,
    pz: float,
    quat_str: str,
    rgba_pad: str,
    rgba_ring: str,
) -> List[str]:
    """Build flush visual landing pad markers (contype=0 conaffinity=0, group=1)."""
    lines = [
        f'    <geom name="{name_prefix}_pad_disk" type="cylinder" size="1.8 0.015" '
        f'pos="{px:.4f} {py:.4f} {pz + 0.010:.4f}" quat="{quat_str}" '
        f'rgba="{rgba_pad}" contype="0" conaffinity="0" group="1"/>',
    ]
    # 4 bold outer radial chevrons at 3.2 m radius so pads stand out clearly in aerial views.
    offsets = [(3.2, 0.0), (-3.2, 0.0), (0.0, 3.2), (0.0, -3.2)]
    for idx, (ox, oy) in enumerate(offsets):
        sx, sy = (0.95, 0.32) if abs(ox) > 0 else (0.32, 0.95)
        lines.append(
            f'    <geom name="{name_prefix}_tick_{idx}" type="box" size="{sx} {sy} 0.04" '
            f'pos="{px + ox:.4f} {py + oy:.4f} {pz + 0.03:.4f}" quat="{quat_str}" '
            f'rgba="{rgba_ring}" contype="0" conaffinity="0" group="1"/>'
        )
    return lines


def build_terrain_xml_str(
    scene_id: str,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    z_span: float,
    pad_A: Tuple[float, float, float],
    pad_B: Tuple[float, float, float],
    quat_A: str,
    quat_B: str,
    vegetation_xml_lines: Optional[List[str]] = None,
) -> str:
    """Create standalone MJCF XML string for a terrain scene."""
    hfield_name = MJCF_NAMES["hfield"]
    geom_name = MJCF_NAMES["terrain_geom"]
    site_A = MJCF_NAMES["site_A"]
    site_B = MJCF_NAMES["site_B"]

    z_elev = max(float(z_span), 1e-3)
    base_z = 10.0

    lines = [
        f'<mujoco model="terrain_{scene_id}">',
        "  <asset>",
        f'    <hfield name="{hfield_name}" file="hfield.bin" size="{rx:.6f} {ry:.6f} {z_elev:.6f} {base_z:.2f}"/>',
        '    <texture name="terrain_tex" type="2d" file="texture.png"/>',
        '    <material name="terrain_mat" texture="terrain_tex" texuniform="false" texrepeat="1 1" specular="0.08" shininess="0.1" reflectance="0.0"/>',
        "  </asset>",
        "  <worldbody>",
        f'    <geom name="{geom_name}" type="hfield" hfield="{hfield_name}" material="terrain_mat" '
        f'pos="{cx:.6f} {cy:.6f} 0.000000" condim="3" friction="0.9 0.05 0.01" group="0"/>',
        f'    <site name="{site_A}" pos="{pad_A[0]:.4f} {pad_A[1]:.4f} {pad_A[2]:.4f}" '
        f'size="1.5 0.05" type="cylinder" rgba="0.15 0.85 0.25 0.65"/>',
        f'    <site name="{site_B}" pos="{pad_B[0]:.4f} {pad_B[1]:.4f} {pad_B[2]:.4f}" '
        f'size="1.5 0.05" type="cylinder" rgba="0.95 0.45 0.10 0.65"/>',
    ]
    lines.extend(_pad_marker_xml("pad_A", pad_A[0], pad_A[1], pad_A[2], quat_A, "0.18 0.82 0.28 0.92", "0.95 0.95 0.95 0.95"))
    lines.extend(_pad_marker_xml("pad_B", pad_B[0], pad_B[1], pad_B[2], quat_B, "0.95 0.48 0.12 0.92", "0.98 0.88 0.20 0.95"))
    if vegetation_xml_lines:
        lines.extend(vegetation_xml_lines)
    lines.extend(["  </worldbody>", "</mujoco>", ""])
    return "\n".join(lines)


def write_scene_bundle(
    scene_id: str,
    out_dir: Path,
    z_abs: np.ndarray,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    dx: float,
    dy: float,
    pad_A_xy: Tuple[float, float],
    pad_B_xy: Tuple[float, float],
    texture_img: Image.Image,
    track_xy: List[List[float]],
    vegetation_xml_lines: Optional[List[str]] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Write complete MuJoCo terrain bundle and return scene_meta dictionary."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ny, nx = z_abs.shape
    z_origin = float(np.min(z_abs))
    z_mj = (z_abs.astype(np.float64) - z_origin).astype(np.float32)
    z_span = float(np.max(z_mj))

    z_grid_path, hfield_png_path, hfield_bin_path = write_hfield_files(z_mj, z_span, out_dir)

    texture_path = out_dir / "texture.png"
    texture_img.convert("RGB").save(texture_path)

    zA = bilinear_sample_grid(z_mj, x_min, y_min, dx, dy, pad_A_xy[0], pad_A_xy[1])
    zB = bilinear_sample_grid(z_mj, x_min, y_min, dx, dy, pad_B_xy[0], pad_B_xy[1])
    pad_A = [float(pad_A_xy[0]), float(pad_A_xy[1]), float(zA)]
    pad_B = [float(pad_B_xy[0]), float(pad_B_xy[1]), float(zB)]

    gxA, gyA = grid_gradient_at(z_mj, x_min, y_min, dx, dy, pad_A[0], pad_A[1])
    gxB, gyB = grid_gradient_at(z_mj, x_min, y_min, dx, dy, pad_B[0], pad_B[1])
    quat_A = normal_to_quat_str(-gxA, -gyA, 1.0)
    quat_B = normal_to_quat_str(-gxB, -gyB, 1.0)

    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    rx = 0.5 * (x_max - x_min)
    ry = 0.5 * (y_max - y_min)

    terrain_xml_path = out_dir / "terrain.xml"
    xml_str = build_terrain_xml_str(
        scene_id=scene_id,
        cx=cx,
        cy=cy,
        rx=rx,
        ry=ry,
        z_span=z_span,
        pad_A=(pad_A[0], pad_A[1], pad_A[2]),
        pad_B=(pad_B[0], pad_B[1], pad_B[2]),
        quat_A=quat_A,
        quat_B=quat_B,
        vegetation_xml_lines=vegetation_xml_lines,
    )
    terrain_xml_path.write_text(xml_str, encoding="utf-8")

    slope_mean, slope_max = compute_slope_stats(z_mj, dx, dy)
    distance_m = float(math.hypot(pad_B[0] - pad_A[0], pad_B[1] - pad_A[1]))
    dz_m = float(pad_B[2] - pad_A[2])

    meta: Dict[str, Any] = {
        "scene_id": scene_id,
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
        "pad_A": pad_A,
        "pad_B": pad_B,
        "distance_m": distance_m,
        "dz_m": dz_m,
        "slope_deg_mean": slope_mean,
        "slope_deg_max": slope_max,
        "track_xy": track_xy,
        "z_grid_path": str(z_grid_path),
        "hfield_png_path": str(hfield_png_path),
        "hfield_bin_path": str(hfield_bin_path),
        "texture_path": str(texture_path),
        "terrain_xml_path": str(terrain_xml_path),
    }
    if extra_meta:
        meta.update(extra_meta)

    meta_path = out_dir / "scene_meta.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    return meta
