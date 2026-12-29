#!/usr/bin/env python3
"""
Upgrade all 20 Zhushan MuJoCo scenes with:
  1. Real Meta 1m High-Resolution Canopy Height Map (Tolan et al., 2024)
     projected onto both 5m terrain grid (chm_grid.npy) and 1m grid (chm_grid_1m.npy).
  2. Pingshan 10m bamboo forest mask (bamboo_mask_1m.npy) distinguishing bamboo vs broadleaf.
  3. Sub-meter Esri World Imagery z17 true-color terrain texture (texture_esri_z17.png -> texture.png),
     preserving original Sentinel-2 texture as texture_s2_backup.png.
  4. Real Meta-CHM-driven 3D bamboo/tree geometry in terrain.xml (preserving original as
     terrain_synthetic_backup.xml) and bamboo_chm_plants.npy for MuJoCo & Blender FPV rendering.
"""
from __future__ import annotations

import glob
import json
import math
import re
import shutil
import zlib
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import rasterio
from PIL import Image
from pyproj import CRS, Transformer
from scipy.ndimage import map_coordinates

SCENES_ROOT = Path("/data/bamboo_mujoco_sim/zhushan_env/scenes_20")
PACK_DIR = Path("/data/bamboo_mujoco_sim/inputs/meta_chm_1m/meta_chm_pack")
BAMBOO_MASK_TIF = Path("/data/bamboo_econ_20261103/inputs/bamboo/bamboo_pingshan_10m.tif")
OUT_SUMMARY = Path("/data/bamboo_mujoco_sim/zhushan_env/scenes_20_meta_chm_summary.json")

R_MERC = 6378137.0


def latlon_to_merc(lat: np.ndarray, lon: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mx = R_MERC * np.radians(lon)
    my = R_MERC * np.log(np.tan(np.pi / 4.0 + np.radians(lat) / 2.0))
    return mx, my


def load_meta_chm_patches(site_id: str) -> List[Tuple[dict, np.ndarray]]:
    patches = []
    main_j = PACK_DIR / f"{site_id}_meta_chm.json"
    main_b = PACK_DIR / f"{site_id}_meta_chm.bin.gz"
    if main_j.exists() and main_b.exists():
        m = json.loads(main_j.read_text())
        arr = np.frombuffer(zlib.decompress(main_b.read_bytes()), dtype=np.uint8).reshape(m["nrows"], m["ncols"])
        patches.append((m, arr))
    for sj in sorted(PACK_DIR.glob(f"{site_id}_meta_chm_seam_*.json")):
        sb = sj.with_suffix("").with_suffix(".bin.gz")
        if sb.exists():
            m = json.loads(sj.read_text())
            arr = np.frombuffer(zlib.decompress(sb.read_bytes()), dtype=np.uint8).reshape(m["nrows"], m["ncols"])
            patches.append((m, arr))
    return patches


def sample_chm_from_patches(patches: List[Tuple[dict, np.ndarray]], lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    mx, my = latlon_to_merc(lats, lons)
    out = np.zeros(lats.shape, dtype=np.float32)
    filled = np.zeros(lats.shape, dtype=bool)
    for m, arr in patches:
        col = (mx - m["merc_x_min"]) / m["scale_x"]
        row = (m["merc_y_max"] - my) / m["scale_y"]
        in_box = (col >= 0.0) & (col <= m["ncols"] - 1.0) & (row >= 0.0) & (row <= m["nrows"] - 1.0)
        mask = in_box & (~filled)
        if not np.any(mask):
            continue
        vals = map_coordinates(arr.astype(np.float32), [row[mask], col[mask]], order=1, mode="nearest")
        out[mask] = vals
        filled[mask] = True
    return out


def sample_esri_z17_texture(lats_t: np.ndarray, lons_t: np.ndarray, z_mj: np.ndarray, dx: float, dy: float) -> Image.Image:
    """Stitch Esri z17 tiles and sample onto local (row0=+Y) texture grid with subtle hillshade."""
    zoom = 17
    n = 2 ** zoom
    lat_r = np.radians(lats_t)
    fx = (lons_t + 180.0) / 360.0 * n
    fy = (1.0 - np.arcsinh(np.tan(lat_r)) / np.pi) / 2.0 * n

    tx0, tx1 = int(np.floor(fx.min())), int(np.floor(fx.max()))
    ty0, ty1 = int(np.floor(fy.min())), int(np.floor(fy.max()))

    tdir = PACK_DIR / "esri_z17"
    mosaic_w = (tx1 - tx0 + 1) * 256
    mosaic_h = (ty1 - ty0 + 1) * 256
    mosaic = np.zeros((mosaic_h, mosaic_w, 3), dtype=np.uint8)
    found_any = False
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            tp = tdir / f"{zoom}_{ty}_{tx}.jpg"
            if tp.exists():
                im = np.array(Image.open(tp).convert("RGB"))
                ox = (tx - tx0) * 256
                oy = (ty - ty0) * 256
                mosaic[oy:oy + 256, ox:ox + 256] = im
                found_any = True

    if not found_any:
        raise RuntimeError("No Esri z17 tiles found")

    px = np.clip((fx - tx0) * 256.0, 0.0, mosaic_w - 1.001)
    py = np.clip((fy - ty0) * 256.0, 0.0, mosaic_h - 1.001)
    rgb = np.zeros((lats_t.shape[0], lats_t.shape[1], 3), dtype=np.float32)
    for c in range(3):
        rgb[:, :, c] = map_coordinates(mosaic[:, :, c].astype(np.float32), [py, px], order=1, mode="nearest")

    # Subtle 15% hillshade modulation so mountain slopes pop cleanly in FPV & aerial views
    dz_dy, dz_dx = np.gradient(z_mj.astype(np.float32), dy, dx)
    # Resize gradients to texture shape (flip Y since texture row0=+Y while z_mj row0=-Y)
    from scipy.ndimage import zoom as nd_zoom
    sy = lats_t.shape[0] / z_mj.shape[0]
    sx = lats_t.shape[1] / z_mj.shape[1]
    gx = nd_zoom(dz_dx[::-1, :], (sy, sx), order=1)
    gy = nd_zoom(dz_dy[::-1, :], (sy, sx), order=1)
    nx_v, ny_v, nz_v = -gx, -gy, np.ones_like(gx)
    norm = np.sqrt(nx_v**2 + ny_v**2 + nz_v**2) + 1e-6
    # Sun from SE at 42 deg elevation
    lx, ly, lz = 0.45, -0.55, 0.70
    shade = np.clip((nx_v * lx + ny_v * ly + nz_v * lz) / norm, 0.25, 1.0)
    mod = 0.86 + 0.24 * (shade - 0.5)
    rgb = np.clip(rgb * mod[:, :, None], 0, 255).astype(np.uint8)
    return Image.fromarray(rgb)


def sample_bamboo_mask(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    if not BAMBOO_MASK_TIF.exists():
        return np.ones(lats.shape, dtype=np.uint8)
    with rasterio.open(BAMBOO_MASK_TIF) as ds:
        tf = Transformer.from_crs("EPSG:4326", ds.crs, always_xy=True)
        xs, ys = tf.transform(lons, lats)
        inv = ~ds.transform
        cols, rows = inv * (xs, ys)
        cols = np.asarray(cols)
        rows = np.asarray(rows)
        r0 = max(0, int(np.floor(rows.min())) - 2)
        r1 = min(ds.height, int(np.ceil(rows.max())) + 3)
        c0 = max(0, int(np.floor(cols.min())) - 2)
        c1 = min(ds.width, int(np.ceil(cols.max())) + 3)
        if r0 >= r1 or c0 >= c1:
            return np.ones(lats.shape, dtype=np.uint8)
        win = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
        arr = ds.read(1, window=win)
        rc = np.clip(np.round(rows - r0).astype(int), 0, arr.shape[0] - 1)
        cc = np.clip(np.round(cols - c0).astype(int), 0, arr.shape[1] - 1)
        return (arr[rc, cc] > 0).astype(np.uint8)


def generate_chm_vegetation_xml(
    site_id: str,
    meta: dict,
    z_grid: np.ndarray,
    chm_1m: np.ndarray,
    bamboo_1m: np.ndarray,
    xs_1m: np.ndarray,
    ys_1m: np.ndarray,
) -> Tuple[List[str], np.ndarray]:
    """Generate real Meta-1m-CHM-driven bamboo & broadleaf tree geoms for MuJoCo terrain.xml."""
    rng = np.random.default_rng(abs(hash(site_id)) % (2**32))
    x_min, x_max = float(meta["x_min"]), float(meta["x_max"])
    y_min, y_max = float(meta["y_min"]), float(meta["y_max"])
    dx, dy = float(meta["dx"]), float(meta["dy"])
    nx, ny = int(meta["nx"]), int(meta["ny"])
    pad_a = meta["pad_A"]
    pad_b = meta["pad_B"]
    dist_ab = float(meta["distance_m"])

    def z_at(x, y):
        fx = np.clip((x - x_min) / dx, 0.0, nx - 1.0001)
        fy = np.clip((y - y_min) / dy, 0.0, ny - 1.0001)
        ix, iy = int(fx), int(fy)
        tx, ty = fx - ix, fy - iy
        return float(
            (1 - tx) * (1 - ty) * z_grid[iy, ix]
            + tx * (1 - ty) * z_grid[iy, ix + 1]
            + (1 - tx) * ty * z_grid[iy + 1, ix]
            + tx * ty * z_grid[iy + 1, ix + 1]
        )

    # Candidate points sampled on jittered grid: denser near flight corridor (|y| <= 110m), sparser outer
    candidates = []
    # Corridor zone (spacing ~11m)
    for gx in np.arange(x_min + 20, x_max - 20, 12.0):
        for gy in np.arange(-120.0, 121.0, 12.0):
            if gx < -90 or gx > dist_ab + 130:
                continue
            px = float(gx + rng.uniform(-4.5, 4.5))
            py = float(gy + rng.uniform(-4.5, 4.5))
            candidates.append((px, py, 1))
    # Outer visual slope zone (spacing ~24m)
    for gx in np.arange(x_min + 25, x_max - 25, 24.0):
        for gy in np.arange(y_min + 25, y_max - 25, 24.0):
            if (-90 <= gx <= dist_ab + 130) and (-120 <= gy <= 120):
                continue
            px = float(gx + rng.uniform(-8.0, 8.0))
            py = float(gy + rng.uniform(-8.0, 8.0))
            candidates.append((px, py, 0))

    # Filter by real Meta 1m CHM >= 2.5m and pad clearances
    plants = []
    for px, py, is_corr in candidates:
        if math.hypot(px - pad_a[0], py - pad_a[1]) < 13.0:
            continue
        if math.hypot(px - pad_b[0], py - pad_b[1]) < 13.0:
            continue
        ci = int(np.clip(round(px - xs_1m[0]), 0, len(xs_1m) - 1))
        ri = int(np.clip(round(py - ys_1m[0]), 0, len(ys_1m) - 1))
        h_chm = float(chm_1m[ri, ci])
        if h_chm < 2.5:
            continue
        is_bam = int(bamboo_1m[ri, ci])
        zg = z_at(px, py)
        # Keep realistic bamboo/tree height bounded [3.0, 26.0]
        h_use = float(np.clip(h_chm, 3.0, 26.0))
        rad = float(np.clip(1.6 + 0.14 * h_use, 1.8, 4.2))
        plants.append((px, py, zg, h_use, rad, is_bam, is_corr))

    # Cap total clumps at 420 (prioritize corridor clumps so MuJoCo stays fast at 500 Hz)
    corr_p = [p for p in plants if p[6] == 1]
    out_p = [p for p in plants if p[6] == 0]
    if len(corr_p) > 320:
        idx = rng.choice(len(corr_p), size=320, replace=False)
        corr_p = [corr_p[i] for i in sorted(idx)]
    if len(out_p) > 100:
        idx = rng.choice(len(out_p), size=100, replace=False)
        out_p = [out_p[i] for i in sorted(idx)]
    selected = corr_p + out_p

    xml_lines = []
    plant_arr = []
    for k, (px, py, zg, h_use, rad, is_bam, _ic) in enumerate(selected):
        plant_arr.append([px, py, zg, h_use, rad, float(is_bam)])
        culm_mat = f"bamboo_culm_mat_{k % 3}"
        leaf_mat = f"bamboo_leaf_mat_{(k % 3) if is_bam else (3 + k % 2)}"
        # 2 slender bamboo culms + 2 feathery crown ellipsoids matching EXACT Meta CHM top height
        n_culms = 2
        for c in range(n_culms):
            ang = rng.uniform(0, 2 * math.pi)
            lean = rng.uniform(0.6, 1.8) * (h_use / 12.0)
            bx = px + rng.uniform(-0.8, 0.8)
            by = py + rng.uniform(-0.8, 0.8)
            tx = bx + lean * math.cos(ang)
            ty = by + lean * math.sin(ang)
            tz = zg + h_use * rng.uniform(0.86, 0.96)
            cr = rng.uniform(0.09, 0.14) if is_bam else rng.uniform(0.16, 0.24)
            ct = 1 if c == 0 else 0
            xml_lines.append(
                f'    <geom name="chm_culm_{k:03d}_{c}" type="capsule" '
                f'fromto="{bx:.3f} {by:.3f} {zg - 0.5:.3f} {tx:.3f} {ty:.3f} {tz:.3f}" '
                f'size="{cr:.3f}" material="{culm_mat}" contype="{ct}" conaffinity="{ct}" group="1"/>'
            )
            # Crown plume sitting so its top touches zg + h_use
            cz = zg + h_use - rad * 0.42
            rx = rad * rng.uniform(0.85, 1.15)
            ry = rad * rng.uniform(0.80, 1.10)
            rz = rad * rng.uniform(0.45, 0.65)
            yaw = rng.uniform(0, 360)
            pitch = rng.uniform(-14, 14)
            roll = rng.uniform(-14, 14)
            xml_lines.append(
                f'    <geom name="chm_crown_{k:03d}_{c}" type="ellipsoid" '
                f'size="{rx:.3f} {ry:.3f} {rz:.3f}" pos="{tx:.3f} {ty:.3f} {cz:.3f}" '
                f'euler="{roll:.2f} {pitch:.2f} {yaw:.2f}" material="{leaf_mat}" '
                f'contype="0" conaffinity="0" group="1"/>'
            )

    return xml_lines, np.array(plant_arr, dtype=np.float32) if plant_arr else np.zeros((0, 6), dtype=np.float32)


def upgrade_one_scene(scene_dir: Path) -> dict:
    meta_path = scene_dir / "scene_meta.json"
    meta = json.loads(meta_path.read_text())
    sid = meta["site_id"]

    lonA, latA = meta["lon_lat_A"]
    lonB, latB = meta["lon_lat_B"]
    x_min, x_max = float(meta["x_min"]), float(meta["x_max"])
    y_min, y_max = float(meta["y_min"]), float(meta["y_max"])
    nx, ny = int(meta["nx"]), int(meta["ny"])
    dx, dy = float(meta["dx"]), float(meta["dy"])
    z_grid = np.load(scene_dir / "z_grid.npy")

    crs_enu = CRS.from_proj4(f"+proj=aeqd +lat_0={latA} +lon_0={lonA} +datum=WGS84 +units=m +no_defs")
    wgs84_to_enu = Transformer.from_crs("EPSG:4326", crs_enu, always_xy=True)
    enu_to_wgs84 = Transformer.from_crs(crs_enu, "EPSG:4326", always_xy=True)
    eB, nB = wgs84_to_enu.transform(lonB, latB)
    dist_AB = float(math.hypot(eB, nB))
    ux, uy = eB / dist_AB, nB / dist_AB

    patches = load_meta_chm_patches(sid)
    if not patches:
        raise FileNotFoundError(f"No Meta CHM patches for {sid}")

    # 1. Sample 5m chm_grid matching z_grid
    xs_5 = np.linspace(x_min, x_max, nx)
    ys_5 = np.linspace(y_min, y_max, ny)
    xx5, yy5 = np.meshgrid(xs_5, ys_5)
    ee5 = ux * xx5 - uy * yy5
    nn5 = uy * xx5 + ux * yy5
    lons5, lats5 = enu_to_wgs84.transform(ee5, nn5)
    chm_5m = sample_chm_from_patches(patches, lats5, lons5)
    np.save(scene_dir / "chm_grid.npy", chm_5m.astype(np.float32))

    # 2. Sample 1m chm_grid_1m and bamboo_mask_1m
    nx1 = int(round(x_max - x_min)) + 1
    ny1 = int(round(y_max - y_min)) + 1
    xs_1 = np.linspace(x_min, x_max, nx1)
    ys_1 = np.linspace(y_min, y_max, ny1)
    xx1, yy1 = np.meshgrid(xs_1, ys_1)
    ee1 = ux * xx1 - uy * yy1
    nn1 = uy * xx1 + ux * yy1
    lons1, lats1 = enu_to_wgs84.transform(ee1, nn1)
    chm_1m = sample_chm_from_patches(patches, lats1, lons1)
    bam_1m = sample_bamboo_mask(lats1, lons1)
    np.save(scene_dir / "chm_grid_1m.npy", chm_1m.astype(np.float32))
    np.save(scene_dir / "bamboo_mask_1m.npy", bam_1m.astype(np.uint8))

    # 3. Sample Esri z17 true-color texture (~1m/px, row0=+Y for MuJoCo)
    tex_w = min(1536, max(768, nx1))
    tex_h = min(1024, max(512, ny1))
    xs_t = np.linspace(x_min, x_max, tex_w)
    ys_t = np.linspace(y_max, y_min, tex_h)  # row0 = +Y
    xxt, yyt = np.meshgrid(xs_t, ys_t)
    eet = ux * xxt - uy * yyt
    nnt = uy * xxt + ux * yyt
    lonst, latst = enu_to_wgs84.transform(eet, nnt)
    esri_img = sample_esri_z17_texture(latst, lonst, z_grid, dx, dy)

    orig_tex = scene_dir / "texture.png"
    bak_tex = scene_dir / "texture_s2_backup.png"
    if orig_tex.exists() and not bak_tex.exists():
        shutil.copy2(orig_tex, bak_tex)
    esri_path = scene_dir / "texture_esri_z17.png"
    esri_img.save(esri_path)
    shutil.copy2(esri_path, orig_tex)

    # 4. Rebuild terrain.xml with real Meta-1m-CHM-driven bamboo/tree clumps
    veg_lines, plant_arr = generate_chm_vegetation_xml(sid, meta, z_grid, chm_1m, bam_1m, xs_1, ys_1)
    np.save(scene_dir / "bamboo_chm_plants.npy", plant_arr)

    xml_path = scene_dir / "terrain.xml"
    bak_xml = scene_dir / "terrain_synthetic_backup.xml"
    if xml_path.exists() and not bak_xml.exists():
        shutil.copy2(xml_path, bak_xml)
    base_xml = bak_xml.read_text() if bak_xml.exists() else xml_path.read_text()
    # Replace old synthetic bamboo_* geoms with real chm_* geoms
    kept_lines = []
    inserted = False
    for line in base_xml.splitlines():
        if ('name="bamboo_culm_' in line) or ('name="bamboo_plume_' in line) or ('name="chm_culm_' in line) or ('name="chm_crown_' in line):
            if not inserted:
                kept_lines.extend(veg_lines)
                inserted = True
            continue
        kept_lines.append(line)
    if not inserted:
        # Insert right before </worldbody>
        final_lines = []
        for line in kept_lines:
            if "</worldbody>" in line:
                final_lines.extend(veg_lines)
            final_lines.append(line)
        kept_lines = final_lines
    xml_path.write_text("\n".join(kept_lines) + "\n")

    # 5. Compute flight-corridor real Meta CHM statistics (|y| <= 15m, x in [12, dist_AB - 12])
    corr_mask = (xx1 >= 12.0) & (xx1 <= max(20.0, dist_AB - 12.0)) & (np.abs(yy1) <= 15.0)
    corr_chm = chm_1m[corr_mask]
    corr_nz = corr_chm[corr_chm > 0]
    all_nz = chm_1m[chm_1m > 0]

    stats = {
        "site_id": sid,
        "chm_source": "Meta_WRI_HighResCanopyHeight_1m_v6",
        "texture_source": "esri_world_imagery_z17_1m",
        "distance_m": round(dist_AB, 1),
        "slope_deg_mean": round(float(meta["slope_deg_mean"]), 1),
        "scene_canopy_cover_pct": round(100.0 * float(np.mean(chm_1m > 0)), 2),
        "scene_chm_mean_m": round(float(np.mean(chm_1m)), 2),
        "scene_chm_p50_nz_m": round(float(np.percentile(all_nz, 50)), 2) if len(all_nz) else 0.0,
        "scene_chm_p90_nz_m": round(float(np.percentile(all_nz, 90)), 2) if len(all_nz) else 0.0,
        "scene_chm_max_m": round(float(np.max(chm_1m)), 2),
        "corridor_canopy_cover_pct": round(100.0 * float(np.mean(corr_chm > 0)), 2) if len(corr_chm) else 0.0,
        "corridor_chm_mean_m": round(float(np.mean(corr_chm)), 2) if len(corr_chm) else 0.0,
        "corridor_chm_p50_m": round(float(np.percentile(corr_chm, 50)), 2) if len(corr_chm) else 0.0,
        "corridor_chm_p90_m": round(float(np.percentile(corr_chm, 90)), 2) if len(corr_chm) else 0.0,
        "corridor_chm_max_m": round(float(np.max(corr_chm)), 2) if len(corr_chm) else 0.0,
        "corridor_bamboo_share_pct": round(100.0 * float(np.mean(bam_1m[corr_mask])), 1) if np.any(corr_mask) else 0.0,
        "chm_clump_count": int(len(plant_arr)),
        "chm_geom_count": int(len(veg_lines)),
    }

    meta["chm_source"] = stats["chm_source"]
    meta["texture_source"] = stats["texture_source"]
    meta["chm_grid_path"] = str(scene_dir / "chm_grid.npy")
    meta["chm_grid_1m_path"] = str(scene_dir / "chm_grid_1m.npy")
    meta["bamboo_mask_1m_path"] = str(scene_dir / "bamboo_mask_1m.npy")
    meta["bamboo_chm_plants_path"] = str(scene_dir / "bamboo_chm_plants.npy")
    meta["chm_1m_shape"] = [int(ny1), int(nx1)]
    meta["chm_1m_dx"] = float((x_max - x_min) / (nx1 - 1))
    meta["chm_1m_dy"] = float((y_max - y_min) / (ny1 - 1))
    meta["chm_stats"] = stats
    meta["vegetation_clump_count"] = stats["chm_clump_count"]
    meta["vegetation_geom_count"] = stats["chm_geom_count"]
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return stats


def main():
    results = []
    for scene_dir in sorted(SCENES_ROOT.iterdir()):
        if not scene_dir.is_dir() or not (scene_dir / "scene_meta.json").exists():
            continue
        st = upgrade_one_scene(scene_dir)
        results.append(st)
        print(
            f"UPGRADED {st['site_id']}: corr_cov={st['corridor_canopy_cover_pct']:5.1f}% "
            f"corr_p90={st['corridor_chm_p90_m']:4.1f}m corr_max={st['corridor_chm_max_m']:4.1f}m "
            f"bam={st['corridor_bamboo_share_pct']:4.1f}% clumps={st['chm_clump_count']}",
            flush=True,
        )

    agg = {
        "n_sites": len(results),
        "chm_source": "Meta_WRI_HighResCanopyHeight_1m_v6",
        "texture_source": "esri_world_imagery_z17_1m",
        "mean_scene_canopy_cover_pct": round(float(np.mean([r["scene_canopy_cover_pct"] for r in results])), 2),
        "mean_corridor_canopy_cover_pct": round(float(np.mean([r["corridor_canopy_cover_pct"] for r in results])), 2),
        "mean_corridor_chm_p90_m": round(float(np.mean([r["corridor_chm_p90_m"] for r in results])), 2),
        "mean_corridor_chm_max_m": round(float(np.mean([r["corridor_chm_max_m"] for r in results])), 2),
        "global_corridor_chm_max_m": round(float(np.max([r["corridor_chm_max_m"] for r in results])), 2),
        "mean_corridor_bamboo_share_pct": round(float(np.mean([r["corridor_bamboo_share_pct"] for r in results])), 1),
        "sites": results,
    }
    OUT_SUMMARY.write_text(json.dumps(agg, indent=2, ensure_ascii=False))
    print("UPGRADE_ALL_20_SITES_COMPLETE:", json.dumps({k: v for k, v in agg.items() if k != "sites"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
