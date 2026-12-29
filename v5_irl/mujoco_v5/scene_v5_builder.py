"""V5.0 Upgraded Case80505 Scene Builder (Natural Moso Bamboo Clumps, Pads, Atmospheric Lighting)."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import numpy as np

from contracts.schema import MJCF_NAMES
from src.terrain.scene_io import bilinear_sample_grid, grid_gradient_at, normal_to_quat_str

BASE_CASE80505_SCENES_DIR = Path("/data/bamboo_mujoco_sim/assets/scenes/case80505")
DEFAULT_CASE80505_DIR = Path("/data/bamboo_econ_20261103/haotian_site/public/data/case80505")
DEFAULT_V5_SCENE_DIR = Path("/data/bamboo_mujoco_sim/v5_irl/scenes/case80505_v5")


def _rot_z_quat(yaw_rad: float, nx: float = 0.0, ny: float = 0.0, nz: float = 1.0) -> str:
    """Combine surface normal tilt with local Z yaw rotation into MuJoCo wxyz quaternion."""
    n = np.array([nx, ny, nz], dtype=np.float64)
    n /= max(float(np.linalg.norm(n)), 1e-12)
    z_ax = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    dot = float(np.clip(np.dot(z_ax, n), -1.0, 1.0))
    if dot > 0.999999:
        qn = np.array([1.0, 0.0, 0.0, 0.0])
    elif dot < -0.999999:
        qn = np.array([0.0, 1.0, 0.0, 0.0])
    else:
        ax = np.cross(z_ax, n)
        qn = np.array([1.0 + dot, ax[0], ax[1], ax[2]], dtype=np.float64)
        qn /= np.linalg.norm(qn)
    cy = math.cos(0.5 * yaw_rad)
    sy = math.sin(0.5 * yaw_rad)
    w1, x1, y1, z1 = qn
    w2, x2, y2, z2 = cy, 0.0, 0.0, sy
    q = np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])
    q /= max(float(np.linalg.norm(q)), 1e-12)
    return f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}"


def _select_spatial_bamboo_clumps(
    plants: np.ndarray,
    pad_a_xy: Tuple[float, float],
    pad_b_xy: Tuple[float, float],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    max_clumps: int = 215,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Select well-distributed bamboo clusters across valley flanks while keeping pads/corridor clear."""
    px = plants[:, 0]
    py = plants[:, 1]
    dA = np.hypot(px - pad_a_xy[0], py - pad_a_xy[1])
    dB = np.hypot(px - pad_b_xy[0], py - pad_b_xy[1])

    abx = pad_b_xy[0] - pad_a_xy[0]
    aby = pad_b_xy[1] - pad_a_xy[1]
    ab_len2 = abx * abx + aby * aby
    if ab_len2 > 1e-9:
        t = np.clip(((px - pad_a_xy[0]) * abx + (py - pad_a_xy[1]) * aby) / ab_len2, 0.0, 1.0)
        d_seg = np.hypot(px - (pad_a_xy[0] + t * abx), py - (pad_a_xy[1] + t * aby))
    else:
        d_seg = dA

    valid_mask = (
        (px >= x_min + 6.0)
        & (px <= x_max - 6.0)
        & (py >= y_min + 6.0)
        & (py <= y_max - 6.0)
        & (dA >= 16.0)
        & (dB >= 16.0)
        & (d_seg >= 9.5)
    )
    valid_idx = np.flatnonzero(valid_mask)
    if len(valid_idx) <= max_clumps:
        sel = valid_idx
    else:
        # Spatial grid stratification across (x, y) + mild near-corridor enrichment
        rng = np.random.default_rng(20260805)
        vx = px[valid_idx]
        vy = py[valid_idx]
        vd = d_seg[valid_idx]
        gx = np.floor((vx - x_min) / 38.0).astype(int)
        gy = np.floor((vy - y_min) / 38.0).astype(int)
        cells: Dict[Tuple[int, int], List[int]] = {}
        for idx_local, cell in enumerate(zip(gx, gy)):
            cells.setdefault(cell, []).append(valid_idx[idx_local])

        picked: List[int] = []
        # First pass: 1 representative per occupied 38m grid cell for valley-wide coverage
        for cell_key in sorted(cells.keys()):
            cands = cells[cell_key]
            picked.append(int(cands[int(rng.integers(0, len(cands)))]))

        picked_set = set(picked)
        if len(picked) > max_clumps:
            picked = list(rng.choice(picked, size=max_clumps, replace=False))
        elif len(picked) < max_clumps:
            rem = [int(i) for i in valid_idx if int(i) not in picked_set]
            # Favor near-corridor hillsides (d_seg < 95m) slightly for visual richness
            weights = np.where(d_seg[rem] <= 95.0, 2.2, 0.7)
            weights /= np.sum(weights)
            need = min(max_clumps - len(picked), len(rem))
            extra = rng.choice(rem, size=need, replace=False, p=weights)
            picked.extend(int(i) for i in extra)
        sel = np.array(sorted(picked), dtype=int)

    return plants[sel], dA[sel], dB[sel], d_seg[sel]


def _build_pad_a_xml(
    pad_a: Tuple[float, float, float],
    quat_a: str,
    z_mj: np.ndarray,
    x_min: float,
    y_min: float,
    dx: float,
    dy: float,
) -> List[str]:
    """Build crisp Pad A roadside concrete/gravel staging deck, H-marking, bollards, and stacked bamboo."""
    ax, ay, az = pad_a
    # Strictly stepped z heights above local terrain so zero z-fighting ever occurs
    lines: List[str] = [
        f'    <body name="pad_A_deck" pos="{ax:.4f} {ay:.4f} {az:.4f}" quat="{quat_a}">',
        '      <geom name="pad_A_gravel_apron" type="box" size="3.65 3.65 0.080" pos="0 0 -0.020" rgba="0.26 0.25 0.24 1.0" contype="0" conaffinity="0" group="1"/>',
        '      <geom name="pad_A_concrete_slab" type="box" size="2.95 2.95 0.045" pos="0 0 0.040" rgba="0.38 0.39 0.40 1.0" contype="0" conaffinity="0" group="1"/>',
        '      <geom name="pad_A_amber_ring" type="cylinder" size="2.18 0.008" pos="0 0 0.088" rgba="0.92 0.56 0.10 1.0" contype="0" conaffinity="0" group="1"/>',
        '      <geom name="pad_A_inner_slab" type="cylinder" size="1.94 0.009" pos="0 0 0.097" rgba="0.28 0.29 0.31 1.0" contype="0" conaffinity="0" group="1"/>',
        '      <geom name="pad_A_H_left" type="box" size="0.14 0.90 0.006" pos="-0.60 0 0.109" rgba="0.94 0.95 0.96 1.0" contype="0" conaffinity="0" group="1"/>',
        '      <geom name="pad_A_H_right" type="box" size="0.14 0.90 0.006" pos="0.60 0 0.109" rgba="0.94 0.95 0.96 1.0" contype="0" conaffinity="0" group="1"/>',
        '      <geom name="pad_A_H_bar" type="box" size="0.60 0.14 0.006" pos="0 0 0.109" rgba="0.94 0.95 0.96 1.0" contype="0" conaffinity="0" group="1"/>',
        '      <geom name="pad_A_tick_0" type="box" size="0.38 0.10 0.006" pos="2.52 0 0.090" rgba="0.92 0.56 0.10 1.0" contype="0" conaffinity="0" group="1"/>',
        '      <geom name="pad_A_tick_1" type="box" size="0.38 0.10 0.006" pos="-2.52 0 0.090" rgba="0.92 0.56 0.10 1.0" contype="0" conaffinity="0" group="1"/>',
        '      <geom name="pad_A_tick_2" type="box" size="0.10 0.38 0.006" pos="0 2.52 0.090" rgba="0.92 0.56 0.10 1.0" contype="0" conaffinity="0" group="1"/>',
        '      <geom name="pad_A_tick_3" type="box" size="0.10 0.38 0.006" pos="0 -2.52 0.090" rgba="0.92 0.56 0.10 1.0" contype="0" conaffinity="0" group="1"/>',
    ]
    for idx, (bx, by) in enumerate(((-2.82, -2.82), (2.82, -2.82), (2.82, 2.82), (-2.82, 2.82))):
        lines.append(
            f'      <geom name="pad_A_bollard_base_{idx}" type="cylinder" size="0.075 0.18" '
            f'pos="{bx:.2f} {by:.2f} 0.25" rgba="0.20 0.22 0.25 1.0" contype="0" conaffinity="0" group="1"/>'
        )
        lines.append(
            f'      <geom name="pad_A_bollard_top_{idx}" type="cylinder" size="0.078 0.075" '
            f'pos="{bx:.2f} {by:.2f} 0.48" rgba="0.96 0.45 0.08 1.0" contype="0" conaffinity="0" group="1"/>'
        )
    lines.append("    </body>")

    px, py = ax - 4.9, ay + 4.5
    pz = bilinear_sample_grid(z_mj, x_min, y_min, dx, dy, px, py)
    gx, gy = grid_gradient_at(z_mj, x_min, y_min, dx, dy, px, py)
    q_pile = _rot_z_quat(0.35, -gx, -gy, 1.0)
    lines.append(f'    <body name="pad_A_harvest_pile" pos="{px:.4f} {py:.4f} {pz:.4f}" quat="{q_pile}">')
    lines.append('      <geom name="pad_A_skid_0" type="box" size="0.09 0.85 0.06" pos="-1.25 0 0.05" rgba="0.38 0.28 0.18 1.0" contype="0" conaffinity="0" group="1"/>')
    lines.append('      <geom name="pad_A_skid_1" type="box" size="0.09 0.85 0.06" pos="1.25 0 0.05" rgba="0.38 0.28 0.18 1.0" contype="0" conaffinity="0" group="1"/>')
    culm_idx = 0
    for z_off, y_offs in [(0.21, (-0.54, -0.18, 0.18, 0.54)), (0.39, (-0.36, 0.0, 0.36))]:
        for y_off in y_offs:
            c_rgba = "0.52 0.58 0.26 1.0" if (culm_idx % 2 == 0) else "0.60 0.59 0.30 1.0"
            lines.append(
                f'      <geom name="pad_A_culm_{culm_idx}" type="capsule" fromto="-2.05 {y_off:.3f} {z_off:.3f} 2.05 {y_off:.3f} {z_off:.3f}" '
                f'size="0.095" rgba="{c_rgba}" contype="0" conaffinity="0" group="1"/>'
            )
            culm_idx += 1
    for s_idx, sx in enumerate((-1.15, 1.15)):
        lines.append(
            f'      <geom name="pad_A_strap_{s_idx}" type="box" size="0.035 0.68 0.20" '
            f'pos="{sx:.2f} 0 0.28" rgba="0.25 0.18 0.10 0.98" contype="0" conaffinity="0" group="1"/>'
        )
    lines.append("    </body>")
    return lines


def _build_pad_b_xml(
    pad_b: Tuple[float, float, float],
    quat_b: str,
    z_mj: np.ndarray,
    x_min: float,
    y_min: float,
    dx: float,
    dy: float,
) -> List[str]:
    """Build crisp Pad B mountain logging clearing, safety-orange marker, and staged bamboo pile."""
    bx, by, bz = pad_b
    lines: List[str] = [
        f'    <body name="pad_B_clearing" pos="{bx:.4f} {by:.4f} {bz:.4f}" quat="{quat_b}">',
        '      <geom name="pad_B_earth_outer" type="cylinder" size="3.15 0.070" pos="0 0 -0.020" rgba="0.44 0.35 0.25 1.0" contype="0" conaffinity="0" group="1"/>',
        '      <geom name="pad_B_earth_inner" type="cylinder" size="2.45 0.030" pos="0 0 0.045" rgba="0.54 0.43 0.31 1.0" contype="0" conaffinity="0" group="1"/>',
        '      <geom name="pad_B_orange_ring" type="cylinder" size="2.02 0.008" pos="0 0 0.078" rgba="0.96 0.46 0.08 1.0" contype="0" conaffinity="0" group="1"/>',
        '      <geom name="pad_B_center_soil" type="cylinder" size="1.74 0.009" pos="0 0 0.087" rgba="0.55 0.44 0.32 1.0" contype="0" conaffinity="0" group="1"/>',
        '      <geom name="pad_B_cross_x" type="box" size="0.90 0.12 0.006" pos="0 0 0.099" rgba="0.96 0.46 0.08 1.0" contype="0" conaffinity="0" group="1"/>',
        '      <geom name="pad_B_cross_y" type="box" size="0.12 0.90 0.006" pos="0 0 0.099" rgba="0.96 0.46 0.08 1.0" contype="0" conaffinity="0" group="1"/>',
        '      <geom name="pad_B_tick_0" type="box" size="0.52 0.13 0.006" pos="2.52 0 0.080" rgba="0.98 0.78 0.16 1.0" contype="0" conaffinity="0" group="1"/>',
        '      <geom name="pad_B_tick_1" type="box" size="0.52 0.13 0.006" pos="-2.52 0 0.080" rgba="0.98 0.78 0.16 1.0" contype="0" conaffinity="0" group="1"/>',
        '      <geom name="pad_B_tick_2" type="box" size="0.13 0.52 0.006" pos="0 2.52 0.080" rgba="0.98 0.78 0.16 1.0" contype="0" conaffinity="0" group="1"/>',
        '      <geom name="pad_B_tick_3" type="box" size="0.13 0.52 0.006" pos="0 -2.52 0.080" rgba="0.98 0.78 0.16 1.0" contype="0" conaffinity="0" group="1"/>',
        "    </body>",
    ]

    sx, sy = bx + 5.0, by - 4.2
    sz = bilinear_sample_grid(z_mj, x_min, y_min, dx, dy, sx, sy)
    gx, gy = grid_gradient_at(z_mj, x_min, y_min, dx, dy, sx, sy)
    q_stage = _rot_z_quat(-0.42, -gx, -gy, 1.0)
    lines.append(f'    <body name="pad_B_staged_pile" pos="{sx:.4f} {sy:.4f} {sz:.4f}" quat="{q_stage}">')
    for idx, (y_off, z_off) in enumerate(((-0.32, 0.14), (0.0, 0.14), (0.32, 0.14), (-0.16, 0.30), (0.16, 0.30))):
        c_rgba = "0.48 0.56 0.23 1.0" if (idx % 2 == 0) else "0.56 0.60 0.28 1.0"
        lines.append(
            f'      <geom name="pad_B_culm_{idx}" type="capsule" fromto="-2.0 {y_off:.3f} {z_off:.3f} 2.0 {y_off:.3f} {z_off:.3f}" '
            f'size="0.095" rgba="{c_rgba}" contype="0" conaffinity="0" group="1"/>'
        )
    lines.append("    </body>")
    return lines


def _build_natural_bamboo_clusters_xml(
    plants: np.ndarray,
    dA: np.ndarray,
    dB: np.ndarray,
    d_seg: np.ndarray,
    z_mj: np.ndarray,
    x_min: float,
    y_min: float,
    dx: float,
    dy: float,
) -> Tuple[List[str], int]:
    """Emit organic multi-stalk + staggered matte feathery ellipsoid-canopy Moso bamboo clusters."""
    lines: List[str] = []
    geom_count = 0

    for i, row in enumerate(plants):
        px, py, _old_gz, raw_h, raw_r, az_deg = (float(v) for v in row)
        rng = np.random.default_rng(50805 + i * 37)

        h_norm = float(np.clip((raw_h - 4.8) / (12.4 - 4.8), 0.0, 1.0))
        cluster_h = float(np.clip(8.5 + 7.2 * h_norm + float(rng.uniform(-0.7, 0.7)), 8.0, 16.0))
        base_rad = float(np.clip(raw_r, 1.3, 2.7))

        collide = (dA[i] >= 22.0) and (dB[i] >= 22.0) and (d_seg[i] >= 12.0)

        n_stalks = 3 if (i % 4 == 0) else 2
        az0 = math.radians(az_deg)
        culm_tops: List[Tuple[float, float, float, float]] = []

        for s_idx in range(n_stalks):
            ang = az0 + s_idx * (2.0 * math.pi / n_stalks) + float(rng.uniform(-0.40, 0.40))
            base_off = float(rng.uniform(0.20, 0.60))
            x0 = px + base_off * math.cos(ang)
            y0 = py + base_off * math.sin(ang)
            z0 = bilinear_sample_grid(z_mj, x_min, y_min, dx, dy, x0, y0) - 0.35

            # Culm stops gracefully inside lower-mid foliage crown (no stick poking out top)
            crown_top_z = z0 + 0.35 + cluster_h * float(rng.uniform(0.84, 1.02))
            stalk_h = (crown_top_z - z0) * float(rng.uniform(0.80, 0.88))
            lean_m = stalk_h * math.tan(math.radians(float(rng.uniform(4.0, 10.5))))
            x1 = x0 + lean_m * math.cos(ang)
            y1 = y0 + lean_m * math.sin(ang)
            z1 = z0 + stalk_h
            culm_tops.append((x1, y1, crown_top_z, ang))

            stalk_r = float(rng.uniform(0.10, 0.145))
            mat_culm = f"bamboo_culm_mat_{i % 3}"
            c_flag = "1" if (collide and s_idx == 0) else "0"
            lines.append(
                f'    <geom name="bamboo_culm_{i:03d}_{s_idx}" type="capsule" '
                f'fromto="{x0:.3f} {y0:.3f} {z0:.3f} {x1:.3f} {y1:.3f} {z1:.3f}" '
                f'size="{stalk_r:.3f}" material="{mat_culm}" '
                f'contype="{c_flag}" conaffinity="{c_flag}" group="1"/>'
            )
            geom_count += 1

        # 2 to 3 staggered feathery ellipsoid plumes (varied height & tilt, zero shiny plastic)
        n_crowns = 3 if (i % 3 != 1) else 2
        for c_idx in range(n_crowns):
            tx, ty, c_top_z, ang = culm_tops[c_idx % len(culm_tops)]
            # Stagger crown vertically from mid-upper to upper tip
            z_drop = float(rng.uniform(0.9, 2.4)) * (0.35 + 0.55 * c_idx)
            cz = c_top_z - z_drop
            cx = tx + 0.55 * math.cos(ang) + float(rng.uniform(-0.55, 0.55))
            cy = ty + 0.55 * math.sin(ang) + float(rng.uniform(-0.55, 0.55))

            rx = float(np.clip(base_rad * float(rng.uniform(0.70, 1.12)), 1.25, 2.65))
            ry = float(np.clip(base_rad * float(rng.uniform(0.58, 0.96)), 1.05, 2.25))
            rz = float(rng.uniform(0.95, 1.55))

            roll = float(rng.uniform(-22.0, 22.0))
            pitch = float(rng.uniform(-22.0, 22.0))
            yaw = float(math.degrees(ang) + rng.uniform(-35.0, 35.0))

            mat_leaf = f"bamboo_leaf_mat_{(i + c_idx) % 5}"
            lines.append(
                f'    <geom name="bamboo_plume_{i:03d}_{c_idx}" type="ellipsoid" '
                f'size="{rx:.3f} {ry:.3f} {rz:.3f}" pos="{cx:.3f} {cy:.3f} {cz:.3f}" '
                f'euler="{roll:.2f} {pitch:.2f} {yaw:.2f}" '
                f'material="{mat_leaf}" '
                f'contype="0" conaffinity="0" group="1"/>'
            )
            geom_count += 1

    return lines, geom_count


def build_v5_case80505_scene(
    out_dir: Union[str, Path] = DEFAULT_V5_SCENE_DIR,
    base_scene_dir: Union[str, Path] = BASE_CASE80505_SCENES_DIR,
    vegetation_json_path: Union[str, Path] = DEFAULT_CASE80505_DIR / "terrain_vegetation.json",
    max_clumps: int = 215,
) -> Dict[str, Any]:
    """Build upgraded V5 case80505 MuJoCo scene bundle reusing verified 5m hfield & S2 texture."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    base_dir = Path(base_scene_dir).resolve()

    with (base_dir / "scene_meta.json").open("r", encoding="utf-8") as f:
        meta = json.load(f)

    for fname in ("hfield.bin", "hfield.png", "z_grid.npy", "texture.png"):
        src_p = base_dir / fname
        if src_p.exists():
            dst_p = out_dir / fname
            if src_p.resolve() != dst_p.resolve():
                shutil.copy2(src_p, dst_p)

    s2_alias = out_dir / "s2_texture.png"
    if not s2_alias.exists() and (out_dir / "texture.png").exists():
        try:
            s2_alias.symlink_to("texture.png")
        except OSError:
            shutil.copy2(out_dir / "texture.png", s2_alias)

    z_mj = np.load(out_dir / "z_grid.npy").astype(np.float32)
    x_min = float(meta["x_min"])
    x_max = float(meta["x_max"])
    y_min = float(meta["y_min"])
    y_max = float(meta["y_max"])
    dx = float(meta["dx"])
    dy = float(meta["dy"])
    z_span = float(meta["z_span"])

    pad_A = tuple(float(v) for v in meta["pad_A"])
    pad_B = tuple(float(v) for v in meta["pad_B"])
    gxA, gyA = grid_gradient_at(z_mj, x_min, y_min, dx, dy, pad_A[0], pad_A[1])
    gxB, gyB = grid_gradient_at(z_mj, x_min, y_min, dx, dy, pad_B[0], pad_B[1])
    quat_A = normal_to_quat_str(-gxA, -gyA, 1.0)
    quat_B = normal_to_quat_str(-gxB, -gyB, 1.0)

    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    rx = 0.5 * (x_max - x_min)
    ry = 0.5 * (y_max - y_min)
    z_elev = max(z_span, 1e-3)

    veg_lines: List[str] = []
    clump_count = 0
    veg_geom_count = 0
    veg_path = Path(vegetation_json_path)
    if veg_path.exists():
        with veg_path.open("r", encoding="utf-8") as f:
            vj = json.load(f)
        plants = np.asarray(vj["plants"], dtype=np.float64)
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
        veg_lines, veg_geom_count = _build_natural_bamboo_clusters_xml(
            sel_plants, dA, dB, d_seg, z_mj, x_min, y_min, dx, dy
        )
        clump_count = int(len(sel_plants))

    pad_a_lines = _build_pad_a_xml(pad_A, quat_A, z_mj, x_min, y_min, dx, dy)  # type: ignore[arg-type]
    pad_b_lines = _build_pad_b_xml(pad_B, quat_B, z_mj, x_min, y_min, dx, dy)  # type: ignore[arg-type]

    mid_x = 0.5 * (pad_A[0] + pad_B[0])
    mid_y = 0.5 * (pad_A[1] + pad_B[1])
    top_l = max(pad_A[2], pad_B[2]) + 320.0

    # Matte botanical materials (eliminates plastic specular glare)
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
        '<mujoco model="terrain_case80505_v5">',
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

    meta_out = dict(meta)
    meta_out.update({
        "scene_id": "case80505_v5",
        "z_grid_path": str(out_dir / "z_grid.npy"),
        "hfield_png_path": str(out_dir / "hfield.png"),
        "hfield_bin_path": str(out_dir / "hfield.bin"),
        "texture_path": str(out_dir / "texture.png"),
        "terrain_xml_path": str(terrain_xml_path),
        "vegetation_clump_count": clump_count,
        "vegetation_geom_count": veg_geom_count,
        "total_pad_geom_count": len([l for l in (pad_a_lines + pad_b_lines) if "<geom " in l]),
    })
    with (out_dir / "scene_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2, ensure_ascii=False)
    return meta_out
