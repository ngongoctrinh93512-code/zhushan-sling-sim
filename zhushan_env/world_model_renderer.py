#!/usr/bin/env python3
"""
Photorealistic Dual-Camera UAV World Model Renderer in Blender 4.2/4.3 LTS (Headless CPU Cycles).

Designed to match real DJI Agras/T100S RC Plus dual-camera perspectives:
  - forward_fpv: Wide-angle front horizon-stabilized gimbal (14.5 mm / 36 mm sensor, ~102 deg HFOV)
                 with subtle toggleable dark-carbon front rotor arm corners.
  - nadir_belly: Straight-down belly hook/cargo camera (16.5 mm / 36 mm sensor, ~95 deg HFOV)
                 with gimbal-lock-free explicit yaw-aligned rotation matrix.

Clean, HUD-free dual-camera RGB streams are always rendered separately for UAV World Model training,
along with exact 6-DoF camera extrinsics, intrinsics, actions, swing angles, and canopy clearances.

Geo-aligned inputs:
  - FABDEM bare-earth terrain (z_grid.npy) + seamless 3.2 km x 3.2 km procedural mountain horizon skirt
  - Meta 1m High-Resolution Canopy Height Map (chm_grid_1m.npy)
  - Pingshan 10m bamboo forest mask (bamboo_mask_1m.npy)
  - Esri World Imagery z17 true-color aerial texture (texture_esri_z17.png) blended with multi-scale PBR detail
  - 500 Hz MuJoCo physics trajectory + swinging slung bamboo bundle (traj_<site>*.json)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import bmesh
import bpy
import mathutils
import numpy as np


WEATHER_PRESETS = {
    "sichuan_clear": {
        "sky_mode": "nishita",
        "sun_elevation_deg": 38.0,
        "sun_rotation_deg": 118.0,
        "air_density": 1.35,
        "dust_density": 1.35,
        "ozone_density": 1.35,
        "world_strength": 0.34,
        "mist_start": 105.0,
        "mist_depth": 1050.0,
        "mist_color": (0.34, 0.46, 0.60),
        "mist_max": 0.54,
        "exposure": -1.35,
    },
    "sichuan_mist": {
        "sky_mode": "overcast",
        "sky_color_low": (0.50, 0.57, 0.66),
        "sky_color_high": (0.34, 0.42, 0.52),
        "sun_elevation_deg": 42.0,
        "sun_rotation_deg": 95.0,
        "sun_energy": 1.15,
        "sun_angle_deg": 18.0,
        "world_strength": 1.05,
        "mist_start": 55.0,
        "mist_depth": 500.0,
        "mist_color": (0.42, 0.51, 0.60),
        "mist_max": 0.68,
        "exposure": -0.55,
    },
    "morning_sun": {
        "sky_mode": "nishita",
        "sun_elevation_deg": 24.0,
        "sun_rotation_deg": 78.0,
        "air_density": 1.65,
        "dust_density": 2.00,
        "ozone_density": 1.45,
        "world_strength": 0.32,
        "mist_start": 80.0,
        "mist_depth": 820.0,
        "mist_color": (0.46, 0.50, 0.58),
        "mist_max": 0.52,
        "exposure": -1.25,
    },
    "overcast_diffuse": {
        "sky_mode": "overcast",
        "sky_color_low": (0.56, 0.62, 0.68),
        "sky_color_high": (0.42, 0.49, 0.56),
        "sun_elevation_deg": 55.0,
        "sun_rotation_deg": 140.0,
        "sun_energy": 0.72,
        "sun_angle_deg": 35.0,
        "world_strength": 1.18,
        "mist_start": 120.0,
        "mist_depth": 1150.0,
        "mist_color": (0.46, 0.53, 0.62),
        "mist_max": 0.40,
        "exposure": -0.50,
    },
}


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="A0009_S0026")
    ap.add_argument("--scenes-root", default="/data/bamboo_mujoco_sim/zhushan_env/scenes_20")
    ap.add_argument("--traj", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--samples", type=int, default=14)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--engine", choices=["CYCLES", "EEVEE"], default="CYCLES")
    ap.add_argument("--device", choices=["CPU", "CUDA", "OPTIX"], default="CPU")
    ap.add_argument("--gpu-id", type=int, default=-1, help="Restrict GPU index when device!=CPU (-1 = all visible)")
    ap.add_argument("--no-denoising", action="store_true", default=False)
    ap.add_argument("--png-compression", type=int, default=15, help="Lossless PNG zlib compression 0..100 (default 15)")
    ap.add_argument("--no-persistent-data", action="store_true", default=False)
    ap.add_argument("--batch-forest", dest="batch_forest", action="store_true", default=None,
                    help="Merge static forest instances per template into <=8 world-space meshes (default: auto ON for EEVEE)")
    ap.add_argument("--no-batch-forest", dest="batch_forest", action="store_false")
    ap.add_argument("--output-mode", choices=["png", "mp4", "anim_mp4"], default="png",
                    help="png: PNG sequence; mp4: /dev/shm BMP pipe; anim_mp4: fastest native render(animation=True) H.264 MP4")
    ap.add_argument("--mp4-codec", choices=["libx264", "h264_nvenc", "libx265"], default="libx264")
    ap.add_argument("--mp4-crf", type=int, default=18)
    ap.add_argument("--mp4-fps", type=float, default=10.0)
    ap.add_argument("--mp4-preset", choices=["GOOD", "REALTIME", "BEST"], default="GOOD",
                    help="Blender native FFMPEG H.264 preset for anim_mp4 mode (GOOD=0.48MB/dual, REALTIME=0.55MB/dual & faster)")
    ap.add_argument("--save-ref-frames", default="", help="Optional comma-separated frame indices to also dump as lossless PNG in mp4 mode")
    ap.add_argument("--eevee-sun-energy", type=float, default=11.0)
    ap.add_argument("--eevee-bg-strength", type=float, default=0.55)
    ap.add_argument("--eevee-exposure", type=float, default=-1.10)
    ap.add_argument("--frame-stride", type=int, default=1)
    ap.add_argument("--frame-start", type=int, default=0, help="Inclusive index into strided frame list")
    ap.add_argument("--frame-end", type=int, default=-1, help="Exclusive index into strided frame list (-1 = all)")
    ap.add_argument("--cameras", choices=["both", "forward", "nadir"], default="both")
    ap.add_argument("--weather", choices=list(WEATHER_PRESETS.keys()), default="sichuan_clear")
    ap.add_argument("--bundle-style", choices=["horizontal_poles", "vertical_culms"], default="horizontal_poles")
    ap.add_argument("--show-airframe-corners", action="store_true", default=True)
    ap.add_argument("--no-airframe-corners", dest="show_airframe_corners", action="store_false")
    ap.add_argument("--preview-only", action="store_true")
    ap.add_argument("--seed", type=int, default=20261222)
    return ap.parse_args(argv)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def set_input_safe(node, name: str, val):
    if name in node.inputs:
        node.inputs[name].default_value = val


def make_pbr_mat(name: str, color, roughness=0.76, subsurface=0.0, metallic=0.0, spec=0.14):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    set_input_safe(bsdf, "Base Color", (*color, 1.0))
    set_input_safe(bsdf, "Roughness", roughness)
    set_input_safe(bsdf, "Metallic", metallic)
    set_input_safe(bsdf, "Specular IOR Level", spec)
    if subsurface > 0.0:
        set_input_safe(bsdf, "Subsurface Weight", subsurface)
        set_input_safe(bsdf, "Subsurface Scale", 0.06)
    return mat


def make_foliage_mat(name: str, base_rgb, dark_rgb, roughness=0.72, subsurface=0.16, spec=0.10):
    """Natural leaf shader with subtle spatial color variation so canopies never look uniform."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    set_input_safe(bsdf, "Roughness", roughness)
    set_input_safe(bsdf, "Specular IOR Level", spec)
    set_input_safe(bsdf, "Subsurface Weight", subsurface)
    set_input_safe(bsdf, "Subsurface Scale", 0.05)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 0.18
    noise.inputs["Detail"].default_value = 4.0
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])

    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["A"].default_value = (*dark_rgb, 1.0)
    mix.inputs["B"].default_value = (*base_rgb, 1.0)
    nt.links.new(noise.outputs["Fac"], mix.inputs["Factor"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    return mat


def make_z_interp_fn(z_grid: np.ndarray, meta: dict):
    x_min, x_max = float(meta["x_min"]), float(meta["x_max"])
    y_min, y_max = float(meta["y_min"]), float(meta["y_max"])
    dx, dy = float(meta["dx"]), float(meta["dy"])
    nx, ny = int(meta["nx"]), int(meta["ny"])

    def z_at(x: float, y: float) -> float:
        fx = float(np.clip((x - x_min) / dx, 0.0, nx - 1.0001))
        fy = float(np.clip((y - y_min) / dy, 0.0, ny - 1.0001))
        ix, iy = int(fx), int(fy)
        tx, ty = fx - ix, fy - iy
        return float(
            (1.0 - tx) * (1.0 - ty) * z_grid[iy, ix]
            + tx * (1.0 - ty) * z_grid[iy, ix + 1]
            + (1.0 - tx) * ty * z_grid[iy + 1, ix]
            + tx * ty * z_grid[iy + 1, ix + 1]
        )

    return z_at


def _build_detailed_terrain_material(tex_path: Path):
    mat = bpy.data.materials.new("TerrainPBR_v23")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    set_input_safe(bsdf, "Roughness", 0.92)
    set_input_safe(bsdf, "Specular IOR Level", 0.08)

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")

    # Macro + micro procedural forest floor/moss noise to eliminate blurry satellite pixels up close
    noise_macro = nt.nodes.new("ShaderNodeTexNoise")
    noise_macro.inputs["Scale"].default_value = 0.22
    noise_macro.inputs["Detail"].default_value = 7.0
    noise_macro.inputs["Roughness"].default_value = 0.68
    nt.links.new(tex_coord.outputs["Object"], noise_macro.inputs["Vector"])

    noise_micro = nt.nodes.new("ShaderNodeTexNoise")
    noise_micro.inputs["Scale"].default_value = 2.6
    noise_micro.inputs["Detail"].default_value = 9.0
    noise_micro.inputs["Roughness"].default_value = 0.72
    nt.links.new(tex_coord.outputs["Object"], noise_micro.inputs["Vector"])

    ramp_litter = nt.nodes.new("ShaderNodeValToRGB")
    ramp_litter.color_ramp.elements[0].position = 0.25
    ramp_litter.color_ramp.elements[0].color = (0.042, 0.068, 0.022, 1.0)  # deep forest moss/shadow
    e_mid = ramp_litter.color_ramp.elements.new(0.55)
    e_mid.color = (0.088, 0.112, 0.036, 1.0)  # bamboo understory olive
    ramp_litter.color_ramp.elements[-1].position = 0.85
    ramp_litter.color_ramp.elements[-1].color = (0.145, 0.125, 0.068, 1.0)  # dry bamboo litter/earth
    nt.links.new(noise_micro.outputs["Fac"], ramp_litter.inputs["Fac"])

    if tex_path.exists():
        tex_img = nt.nodes.new("ShaderNodeTexImage")
        img = bpy.data.images.load(str(tex_path))
        tex_img.image = img
        tex_img.extension = "EXTEND"
        nt.links.new(tex_coord.outputs["UV"], tex_img.inputs["Vector"])

        # Slightly desaturate & darken satellite albedo so it blends naturally under Nishita sky + AgX
        hsv = nt.nodes.new("ShaderNodeHueSaturation")
        hsv.inputs["Saturation"].default_value = 0.86
        hsv.inputs["Value"].default_value = 0.78
        nt.links.new(tex_img.outputs["Color"], hsv.inputs["Color"])

        # Mix procedural litter/grass detail over blurry satellite texture
        mix_detail = nt.nodes.new("ShaderNodeMix")
        mix_detail.data_type = "RGBA"
        mix_detail.blend_type = "MIX"
        mix_detail.inputs["Factor"].default_value = 0.30
        nt.links.new(hsv.outputs["Color"], mix_detail.inputs["A"])
        nt.links.new(ramp_litter.outputs["Color"], mix_detail.inputs["B"])

        # Soft overlay modulation for natural patchy shading
        mix_ov = nt.nodes.new("ShaderNodeMix")
        mix_ov.data_type = "RGBA"
        mix_ov.blend_type = "OVERLAY"
        mix_ov.inputs["Factor"].default_value = 0.28
        nt.links.new(mix_detail.outputs["Result"], mix_ov.inputs["A"])
        nt.links.new(noise_macro.outputs["Fac"], mix_ov.inputs["B"])
        nt.links.new(mix_ov.outputs["Result"], bsdf.inputs["Base Color"])
    else:
        nt.links.new(ramp_litter.outputs["Color"], bsdf.inputs["Base Color"])

    # Layered terrain micro-bump
    bump_macro = nt.nodes.new("ShaderNodeBump")
    bump_macro.inputs["Strength"].default_value = 0.30
    bump_macro.inputs["Distance"].default_value = 0.8
    nt.links.new(noise_macro.outputs["Fac"], bump_macro.inputs["Height"])

    bump_micro = nt.nodes.new("ShaderNodeBump")
    bump_micro.inputs["Strength"].default_value = 0.42
    bump_micro.inputs["Distance"].default_value = 0.22
    nt.links.new(noise_micro.outputs["Fac"], bump_micro.inputs["Height"])
    nt.links.new(bump_macro.outputs["Normal"], bump_micro.inputs["Normal"])
    nt.links.new(bump_micro.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def build_terrain_mesh(scene_dir: Path, meta: dict):
    z_grid = np.load(scene_dir / "z_grid.npy").astype(np.float64)
    x_min, x_max = float(meta["x_min"]), float(meta["x_max"])
    y_min, y_max = float(meta["y_min"]), float(meta["y_max"])
    ny, nx = z_grid.shape

    ny2, nx2 = (ny - 1) * 2 + 1, (nx - 1) * 2 + 1
    xs_o = np.linspace(x_min, x_max, nx)
    ys_o = np.linspace(y_min, y_max, ny)
    xs = np.linspace(x_min, x_max, nx2)
    ys = np.linspace(y_min, y_max, ny2)

    z_tmp = np.zeros((ny, nx2), dtype=np.float64)
    for r in range(ny):
        z_tmp[r] = np.interp(xs, xs_o, z_grid[r])
    z_hi = np.zeros((ny2, nx2), dtype=np.float64)
    for c in range(nx2):
        z_hi[:, c] = np.interp(ys, ys_o, z_tmp[:, c])

    bm = bmesh.new()
    verts = [[None] * nx2 for _ in range(ny2)]
    for r in range(ny2):
        y = float(ys[r])
        for c in range(nx2):
            x = float(xs[c])
            verts[r][c] = bm.verts.new((x, y, float(z_hi[r, c])))
    bm.verts.ensure_lookup_table()

    uv_layer = bm.loops.layers.uv.new("UVMap")
    for r in range(ny2 - 1):
        v0 = r / float(ny2 - 1)
        v1 = (r + 1) / float(ny2 - 1)
        for c in range(nx2 - 1):
            u0 = c / float(nx2 - 1)
            u1 = (c + 1) / float(nx2 - 1)
            f = bm.faces.new((verts[r][c], verts[r][c + 1], verts[r + 1][c + 1], verts[r + 1][c]))
            f.smooth = True
            for loop, uv in zip(f.loops, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]):
                loop[uv_layer].uv = uv

    mesh = bpy.data.meshes.new("TerrainMesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("ZhushanTerrain", mesh)
    bpy.context.collection.objects.link(obj)

    tex_path = scene_dir / "texture_esri_z17.png"
    s2_backup = scene_dir / "texture_s2_backup.png"
    if not tex_path.exists():
        tex_path = scene_dir / "texture.png"
    elif s2_backup.exists():
        # Auto-guard against cloud-covered Esri tiles (e.g. A0060_S0033 white_frac=0.066)
        def _img_white_frac(p: Path) -> float:
            im_tmp = bpy.data.images.load(str(p), check_existing=False)
            try:
                px = np.asarray(im_tmp.pixels[:], dtype=np.float32).reshape(-1, 4)[:, :3]
                return float(np.mean(np.all(px > (210.0 / 255.0), axis=1)))
            finally:
                bpy.data.images.remove(im_tmp)
        try:
            wf_esri = _img_white_frac(tex_path)
            if wf_esri > 0.03:
                wf_s2 = _img_white_frac(s2_backup)
                if wf_s2 < 0.02:
                    print(f"CLOUDY_ESRI_FALLBACK_S2: {tex_path.name} white_frac={wf_esri:.4f} -> using {s2_backup.name} (white_frac={wf_s2:.4f})", flush=True)
                    tex_path = s2_backup
        except Exception as e:
            print(f"TEX_GUARD_SKIP: {e}", flush=True)
    obj.data.materials.append(_build_detailed_terrain_material(tex_path))
    return obj, z_grid


def _fbm_ridge(x: float, y: float) -> float:
    """Deterministic smooth multi-octave Sichuan mountain ridge heightfield for distant horizon backdrop."""
    h = 0.0
    h += 82.0 * (0.5 + 0.5 * math.sin(0.0018 * x + 0.0014 * y + 0.7)) * math.cos(0.0013 * x - 0.0020 * y)
    h += 44.0 * math.sin(0.0036 * x - 0.0024 * y + 1.4) * math.cos(0.0029 * y + 0.4)
    h += 20.0 * math.sin(0.0068 * x + 0.0055 * y + 2.1)
    h += 9.0 * math.cos(0.0125 * x - 0.0105 * y + 0.9)
    return h


def build_distant_mountain_skirt(meta: dict, z_grid: np.ndarray):
    """Seamless 3.2 km x 3.2 km concentric mountain horizon backdrop eliminating terrain cutoff voids."""
    x_min, x_max = float(meta["x_min"]), float(meta["x_max"])
    y_min, y_max = float(meta["y_min"]), float(meta["y_max"])
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    hx = 0.5 * (x_max - x_min)
    hy = 0.5 * (y_max - y_min)
    z_at = make_z_interp_fn(z_grid, meta)
    z_med = float(np.median(z_grid))

    n_ang = 192
    radii = [
        0.995, 1.005, 1.05, 1.14, 1.28, 1.48, 1.78, 2.18, 2.70, 3.35, 4.15, 5.10, 6.20, 7.40, 8.60
    ]  # normalized outside hero box (~200 m -> ~1,750 m!)

    bm = bmesh.new()
    rings = []
    for ri, r_scale in enumerate(radii):
        ring = []
        blend = min(1.0, max(0.0, (r_scale - 1.06) / 2.2))
        blend_smooth = blend * blend * (3.0 - 2.0 * blend)
        dist_lift = 14.0 * max(0.0, r_scale - 1.45) ** 1.08
        for ai in range(n_ang):
            ang = 2.0 * math.pi * ai / n_ang
            ca, sa = math.cos(ang), math.sin(ang)
            m = max(abs(ca) / hx, abs(sa) / hy, 1e-6)
            bx = cx + ca / m
            by = cy + sa / m
            px = cx + (bx - cx) * r_scale
            py = cy + (by - cy) * r_scale
            z_edge = z_at(bx, by)
            if ri <= 1:
                pz = z_edge - (0.35 if ri == 0 else 0.12)
            else:
                # Start smoothly from exact border slope before lifting into misty distant ridges
                z_far = z_med + dist_lift + _fbm_ridge(px, py)
                pz = (1.0 - blend_smooth) * (z_edge - 0.12) + blend_smooth * z_far
            ring.append(bm.verts.new((px, py, pz)))
        rings.append(ring)

    for ri in range(len(rings) - 1):
        for ai in range(n_ang):
            ai2 = (ai + 1) % n_ang
            # CCW x outward = upward (+Z) face normals (critical so distant ridges light naturally!)
            f = bm.faces.new((rings[ri][ai], rings[ri][ai2], rings[ri + 1][ai2], rings[ri + 1][ai]))
            f.smooth = True

    mesh = bpy.data.meshes.new("DistantMountainSkirtMesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("DistantMountainSkirt", mesh)
    bpy.context.collection.objects.link(obj)

    mat = bpy.data.materials.new("DistantForestMat")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    set_input_safe(bsdf, "Roughness", 0.94)
    set_input_safe(bsdf, "Specular IOR Level", 0.04)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    n1 = nt.nodes.new("ShaderNodeTexNoise")
    n1.inputs["Scale"].default_value = 0.032
    n1.inputs["Detail"].default_value = 10.0
    n1.inputs["Roughness"].default_value = 0.72
    nt.links.new(tc.outputs["Object"], n1.inputs["Vector"])

    n2 = nt.nodes.new("ShaderNodeTexNoise")
    n2.inputs["Scale"].default_value = 0.0085
    n2.inputs["Detail"].default_value = 6.0
    n2.inputs["Roughness"].default_value = 0.62
    nt.links.new(tc.outputs["Object"], n2.inputs["Vector"])

    mix_fac = nt.nodes.new("ShaderNodeMix")
    mix_fac.data_type = "FLOAT"
    mix_fac.inputs["Factor"].default_value = 0.42
    nt.links.new(n1.outputs["Fac"], mix_fac.inputs["A"])
    nt.links.new(n2.outputs["Fac"], mix_fac.inputs["B"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.24
    ramp.color_ramp.elements[0].color = (0.014, 0.044, 0.018, 1.0)
    el_mid = ramp.color_ramp.elements.new(0.52)
    el_mid.color = (0.028, 0.072, 0.024, 1.0)
    ramp.color_ramp.elements[-1].position = 0.80
    ramp.color_ramp.elements[-1].color = (0.052, 0.112, 0.034, 1.0)
    nt.links.new(mix_fac.outputs["Result"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.65
    bump.inputs["Distance"].default_value = 2.4
    nt.links.new(n1.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    obj.data.materials.append(mat)
    return obj


def _add_leaf_spray(bm, origin: mathutils.Vector, base_ang: float, rng: random.Random,
                    n_blades: int, len_range, wid_mult_range, droop_range, mat_choices):
    for sp in range(n_blades):
        s_ang = base_ang + rng.uniform(-2.7, 2.7) + sp * (2.0 * math.pi / max(n_blades, 1))
        s_len = rng.uniform(*len_range)
        s_wid = s_len * rng.uniform(*wid_mult_range)
        dx, dy = math.cos(s_ang), math.sin(s_ang)
        px_n, py_n = -dy, dx
        droop = rng.uniform(*droop_range)
        twig = origin + mathutils.Vector((dx * rng.uniform(0.01, 0.045), dy * rng.uniform(0.01, 0.045), rng.uniform(-0.01, 0.025)))
        v0 = bm.verts.new(twig)
        v1 = bm.verts.new(twig + mathutils.Vector((dx * s_len * 0.42 + px_n * s_wid * 0.5, dy * s_len * 0.42 + py_n * s_wid * 0.5, droop * 0.22 + 0.012)))
        v2 = bm.verts.new(twig + mathutils.Vector((dx * s_len, dy * s_len, droop)))
        v3 = bm.verts.new(twig + mathutils.Vector((dx * s_len * 0.42 - px_n * s_wid * 0.5, dy * s_len * 0.42 - py_n * s_wid * 0.5, droop * 0.22 + 0.012)))
        f = bm.faces.new((v0, v1, v2, v3))
        f.material_index = rng.choice(mat_choices)
        f.smooth = True


def create_bamboo_clump_mesh(variant_idx: int, mat_culm, mat_leaf_a, mat_leaf_b):
    """Unit-height (1.0 m tall) multi-culm arched Sichuan Mao-bamboo clump with lush feathery crowns."""
    rng = random.Random(1000 + variant_idx * 97)
    bm = bmesh.new()

    n_culms = 7
    for c in range(n_culms):
        ang = (2.0 * math.pi * c / n_culms) + rng.uniform(-0.35, 0.35)
        base_r = rng.uniform(0.025, 0.13)
        bx = base_r * math.cos(ang)
        by = base_r * math.sin(ang)
        h_culm = rng.uniform(0.84, 1.04)
        bend = rng.uniform(0.14, 0.32)

        n_seg = 6
        pts = []
        for s in range(n_seg + 1):
            t = s / float(n_seg)
            arch = bend * (t ** 2.05)
            pts.append(mathutils.Vector((bx + arch * math.cos(ang), by + arch * math.sin(ang), t * h_culm)))

        sides = 5
        rings = []
        for s, p in enumerate(pts):
            t = s / float(n_seg)
            rad = 0.0115 * (1.0 - 0.65 * t)
            ring = [bm.verts.new((p.x + rad * math.cos(2.0 * math.pi * k / sides),
                                  p.y + rad * math.sin(2.0 * math.pi * k / sides), p.z))
                    for k in range(sides)]
            rings.append(ring)
        for s in range(n_seg):
            for k in range(sides):
                k2 = (k + 1) % sides
                f = bm.faces.new((rings[s][k], rings[s][k2], rings[s + 1][k2], rings[s + 1][k]))
                f.material_index = 0
                f.smooth = True

        for leaf_t in (0.44, 0.54, 0.63, 0.71, 0.79, 0.86, 0.93, 0.99):
            idx = min(n_seg - 1, int(leaf_t * n_seg))
            frac = leaf_t * n_seg - idx
            origin = pts[idx].lerp(pts[idx + 1], frac)
            n_blades = 5 if leaf_t > 0.60 else 3
            _add_leaf_spray(
                bm, origin, ang, rng, n_blades=n_blades,
                len_range=(0.075, 0.148),
                wid_mult_range=(0.20, 0.30),
                droop_range=(-0.055, 0.018),
                mat_choices=(1, 1, 2),
            )

    mesh = bpy.data.meshes.new(f"BambooClumpVar{variant_idx}")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat_culm)
    mesh.materials.append(mat_leaf_a)
    mesh.materials.append(mat_leaf_b)
    return mesh


def create_realistic_broadleaf_mesh(variant_idx: int, mat_bark, mat_leaf_a, mat_leaf_b):
    """Multi-tier branching mountain broadleaf tree with angled leaf cards (ZERO spheres/icospheres)."""
    rng = random.Random(3000 + variant_idx * 71)
    bm = bmesh.new()

    # Tapered slightly crooked trunk
    trunk_pts = [
        mathutils.Vector((0.0, 0.0, 0.0)),
        mathutils.Vector((rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02), 0.25)),
        mathutils.Vector((rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03), 0.50)),
        mathutils.Vector((rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02), 0.72)),
    ]
    sides = 5
    rings = []
    for s, p in enumerate(trunk_pts):
        rad = 0.038 * (1.0 - 0.58 * (s / 3.0))
        rings.append([bm.verts.new((p.x + rad * math.cos(2 * math.pi * k / sides),
                                    p.y + rad * math.sin(2 * math.pi * k / sides), p.z))
                      for k in range(sides)])
    for s in range(len(trunk_pts) - 1):
        for k in range(sides):
            k2 = (k + 1) % sides
            f = bm.faces.new((rings[s][k], rings[s][k2], rings[s + 1][k2], rings[s + 1][k]))
            f.material_index = 0
            f.smooth = True

    # 8-10 branching limbs radiating from upper trunk with dense angled leaf-card clusters
    n_limbs = 10
    for b in range(n_limbs):
        t_h = rng.uniform(0.38, 0.78)
        ang = 2.0 * math.pi * b / n_limbs + rng.uniform(-0.35, 0.35)
        reach = rng.uniform(0.18, 0.34) * (1.18 - 0.45 * t_h)
        rise = rng.uniform(0.10, 0.26)
        p0 = mathutils.Vector((0.0, 0.0, t_h))
        p1 = mathutils.Vector((reach * math.cos(ang), reach * math.sin(ang), min(0.98, t_h + rise)))
        # Thin branch strut
        d = (p1 - p0).normalized()
        side = d.cross(mathutils.Vector((0.0, 0.0, 1.0)))
        if side.length < 1e-4:
            side = mathutils.Vector((1.0, 0.0, 0.0))
        else:
            side.normalize()
        up = side.cross(d).normalized()
        r0, r1 = 0.012, 0.004
        for off in (side, -side):
            pass
        v0 = bm.verts.new(p0 + side * r0)
        v1 = bm.verts.new(p0 - side * r0)
        v2 = bm.verts.new(p1 - side * r1)
        v3 = bm.verts.new(p1 + side * r1)
        fb = bm.faces.new((v0, v1, v2, v3))
        fb.material_index = 0

        # Layered foliage clusters along outer 60% of branch
        for frac in (0.48, 0.74, 1.0):
            c_pt = p0.lerp(p1, frac)
            _add_leaf_spray(
                bm, c_pt, ang, rng, n_blades=9,
                len_range=(0.10, 0.19),
                wid_mult_range=(0.45, 0.68),
                droop_range=(-0.06, 0.07),
                mat_choices=(1, 2),
            )
    # Crown apex foliage
    _add_leaf_spray(
        bm, mathutils.Vector((0.0, 0.0, 0.88)), 0.0, rng, n_blades=16,
        len_range=(0.11, 0.21),
        wid_mult_range=(0.48, 0.70),
        droop_range=(-0.04, 0.10),
        mat_choices=(1, 1, 2),
    )

    mesh = bpy.data.meshes.new(f"BroadleafVar{variant_idx}")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat_bark)
    mesh.materials.append(mat_leaf_a)
    mesh.materials.append(mat_leaf_b)
    return mesh


def create_mountain_fir_mesh(variant_idx: int, mat_bark, mat_needle_a, mat_needle_b):
    """Layered conical mountain Cunninghamia / Chinese fir tree using flat tiered frond fans."""
    rng = random.Random(5000 + variant_idx * 43)
    bm = bmesh.new()

    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=5,
        radius1=0.028, radius2=0.005, depth=0.92,
        matrix=mathutils.Matrix.Translation((0.0, 0.0, 0.46)),
    )
    for f in bm.faces:
        f.material_index = 0
        f.smooth = True

    n_tiers = 8
    for ti in range(n_tiers):
        h = 0.24 + 0.72 * (ti / float(n_tiers - 1))
        rad = 0.26 * (1.0 - 0.80 * (ti / float(n_tiers - 1)))
        n_fronds = 6 if ti < 5 else 4
        base_rot = ti * 0.65 + rng.uniform(-0.2, 0.2)
        for fi in range(n_fronds):
            ang = base_rot + 2.0 * math.pi * fi / n_fronds + rng.uniform(-0.22, 0.22)
            dx, dy = math.cos(ang), math.sin(ang)
            px, py = -dy, dx
            w = rad * 0.42
            droop = -0.055 * (1.0 - 0.55 * (ti / float(n_tiers - 1)))
            v0 = bm.verts.new((0.0, 0.0, h))
            v1 = bm.verts.new((dx * rad * 0.45 + px * w, dy * rad * 0.45 + py * w, h + droop * 0.4))
            v2 = bm.verts.new((dx * rad, dy * rad, h + droop))
            v3 = bm.verts.new((dx * rad * 0.45 - px * w, dy * rad * 0.45 - py * w, h + droop * 0.4))
            ff = bm.faces.new((v0, v1, v2, v3))
            ff.material_index = 1 if (ti + fi) % 2 == 0 else 2
            ff.smooth = True

    mesh = bpy.data.meshes.new(f"MountainFirVar{variant_idx}")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat_bark)
    mesh.materials.append(mat_needle_a)
    mesh.materials.append(mat_needle_b)
    return mesh


def create_understory_shrub_mesh(variant_idx: int, mat_a, mat_b):
    """Low lush fern/shrub tuft for clearings and forest floor gaps."""
    rng = random.Random(7000 + variant_idx * 31)
    bm = bmesh.new()
    _add_leaf_spray(
        bm, mathutils.Vector((0.0, 0.0, 0.06)), 0.0, rng, n_blades=14,
        len_range=(0.45, 0.95),
        wid_mult_range=(0.24, 0.36),
        droop_range=(0.15, 0.52),
        mat_choices=(0, 1),
    )
    mesh = bpy.data.meshes.new(f"ShrubVar{variant_idx}")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat_a)
    mesh.materials.append(mat_b)
    return mesh


def _build_batched_mesh_from_instances(name: str, tmpl_mesh, instances: list) -> object:
    """Vectorized NumPy merge of K transformed instances of tmpl_mesh into 1 static world-space mesh."""
    k = len(instances)
    n_v = len(tmpl_mesh.vertices)
    n_l = len(tmpl_mesh.loops)
    n_p = len(tmpl_mesh.polygons)

    verts = np.empty(n_v * 3, dtype=np.float32)
    tmpl_mesh.vertices.foreach_get("co", verts)
    verts = verts.reshape(n_v, 3)

    loop_verts = np.empty(n_l, dtype=np.int32)
    tmpl_mesh.loops.foreach_get("vertex_index", loop_verts)
    loop_starts = np.empty(n_p, dtype=np.int32)
    tmpl_mesh.polygons.foreach_get("loop_start", loop_starts)
    loop_totals = np.empty(n_p, dtype=np.int32)
    tmpl_mesh.polygons.foreach_get("loop_total", loop_totals)
    mat_idxs = np.empty(n_p, dtype=np.int32)
    tmpl_mesh.polygons.foreach_get("material_index", mat_idxs)
    smooths = np.empty(n_p, dtype=bool)
    tmpl_mesh.polygons.foreach_get("use_smooth", smooths)

    arr = np.asarray(instances, dtype=np.float32)  # (K, 9): px,py,pz, rx,ry,rz, sx,sy,sz
    t_xyz = arr[:, 0:3]
    rx, ry, rz = arr[:, 3], arr[:, 4], arr[:, 5]
    sx, sy, sz = arr[:, 6], arr[:, 7], arr[:, 8]

    cx, sxr = np.cos(rx), np.sin(rx)
    cy, syr = np.cos(ry), np.sin(ry)
    cz, szr = np.cos(rz), np.sin(rz)

    # XYZ Euler rotation matrix (matches Blender default XYZ rotation_euler) * per-axis scale
    m = np.empty((k, 3, 3), dtype=np.float32)
    m[:, 0, 0] = (cz * cy) * sx
    m[:, 0, 1] = (cz * syr * sxr - szr * cx) * sy
    m[:, 0, 2] = (cz * syr * cx + szr * sxr) * sz
    m[:, 1, 0] = (szr * cy) * sx
    m[:, 1, 1] = (szr * syr * sxr + cz * cx) * sy
    m[:, 1, 2] = (szr * syr * cx - cz * sxr) * sz
    m[:, 2, 0] = (-syr) * sx
    m[:, 2, 1] = (cy * sxr) * sy
    m[:, 2, 2] = (cy * cx) * sz

    all_v = np.einsum("kij,vj->kvi", m, verts) + t_xyz[:, None, :]
    v_off = (np.arange(k, dtype=np.int32) * n_v)[:, None]
    l_off = (np.arange(k, dtype=np.int32) * n_l)[:, None]
    all_lv = (loop_verts[None, :] + v_off).ravel()
    all_ls = (loop_starts[None, :] + l_off).ravel()
    all_lt = np.tile(loop_totals, k)
    all_mi = np.tile(mat_idxs, k)
    all_sm = np.tile(smooths, k)

    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(k * n_v)
    mesh.vertices.foreach_set("co", all_v.ravel())
    mesh.loops.add(k * n_l)
    mesh.loops.foreach_set("vertex_index", all_lv)
    mesh.polygons.add(k * n_p)
    mesh.polygons.foreach_set("loop_start", all_ls)
    mesh.polygons.foreach_set("loop_total", all_lt)
    mesh.polygons.foreach_set("material_index", all_mi)
    mesh.polygons.foreach_set("use_smooth", all_sm)
    mesh.update(calc_edges=True)
    for mat in tmpl_mesh.materials:
        mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    return obj


def populate_meta_chm_forest(scene_dir: Path, meta: dict, z_grid: np.ndarray, seed: int,
                             traj_doc: dict | None = None, batch_forest: bool = False):
    """Scatter ~4,500–8,500 true-height bamboo clumps, branching broadleafs, firs & shrubs.
    When batch_forest=True, merges all instances per template mesh into <=8 world-space meshes
    to eliminate per-frame multi-thousand-object CPU depsgraph overhead (huge speedup for EEVEE Next)."""
    chm_1m = np.load(scene_dir / "chm_grid_1m.npy")
    bam_1m_path = scene_dir / "bamboo_mask_1m.npy"
    bam_1m = np.load(bam_1m_path) if bam_1m_path.exists() else np.ones_like(chm_1m, dtype=np.uint8)
    x_min, x_max = float(meta["x_min"]), float(meta["x_max"])
    y_min, y_max = float(meta["y_min"]), float(meta["y_max"])
    ny1, nx1 = chm_1m.shape
    pad_a = meta["pad_A"]
    pad_b = meta["pad_B"]
    dist_ab = float(meta["distance_m"])
    z_at = make_z_interp_fn(z_grid, meta)

    # Authentic Sichuan subtropical bamboo & mountain forest palette (rich deep emerald matching 52a1081b/e1adf644)
    mat_culm = make_pbr_mat("BambooCulm", (0.095, 0.145, 0.036), roughness=0.62, spec=0.14)
    mat_leaf_1 = make_foliage_mat("BambooLeafMid", (0.030, 0.105, 0.016), (0.016, 0.064, 0.010), roughness=0.72, subsurface=0.12)
    mat_leaf_2 = make_foliage_mat("BambooLeafDeep", (0.016, 0.068, 0.011), (0.009, 0.042, 0.007), roughness=0.76, subsurface=0.08)
    mat_leaf_3 = make_foliage_mat("BambooLeafSun", (0.060, 0.142, 0.022), (0.032, 0.092, 0.014), roughness=0.68, subsurface=0.14)
    mat_bark = make_pbr_mat("TreeBark", (0.095, 0.072, 0.050), roughness=0.92, spec=0.06)
    mat_broad_1 = make_foliage_mat("BroadleafDeep", (0.024, 0.088, 0.022), (0.014, 0.058, 0.014), roughness=0.78, subsurface=0.08)
    mat_broad_2 = make_foliage_mat("BroadleafOlive", (0.052, 0.125, 0.030), (0.030, 0.082, 0.020), roughness=0.76, subsurface=0.10)
    mat_fir_1 = make_foliage_mat("FirDeep", (0.018, 0.065, 0.020), (0.012, 0.044, 0.015), roughness=0.80, subsurface=0.06)
    mat_fir_2 = make_foliage_mat("FirMid", (0.034, 0.095, 0.026), (0.020, 0.062, 0.018), roughness=0.78, subsurface=0.08)
    mat_shrub_1 = make_foliage_mat("ShrubA", (0.058, 0.135, 0.028), (0.032, 0.085, 0.018), roughness=0.80, subsurface=0.12)
    mat_shrub_2 = make_foliage_mat("ShrubB", (0.095, 0.145, 0.035), (0.055, 0.095, 0.022), roughness=0.82, subsurface=0.10)

    bam_meshes = [
        create_bamboo_clump_mesh(0, mat_culm, mat_leaf_1, mat_leaf_2),
        create_bamboo_clump_mesh(1, mat_culm, mat_leaf_3, mat_leaf_1),
        create_bamboo_clump_mesh(2, mat_culm, mat_leaf_2, mat_leaf_3),
    ]
    broad_meshes = [
        create_realistic_broadleaf_mesh(0, mat_bark, mat_broad_1, mat_broad_2),
        create_realistic_broadleaf_mesh(1, mat_bark, mat_broad_2, mat_broad_1),
    ]
    fir_meshes = [
        create_mountain_fir_mesh(0, mat_bark, mat_fir_1, mat_fir_2),
    ]
    shrub_meshes = [
        create_understory_shrub_mesh(0, mat_shrub_1, mat_shrub_2),
        create_understory_shrub_mesh(1, mat_shrub_2, mat_shrub_1),
    ]

    forest_col = bpy.data.collections.new("MetaCHMForest")
    bpy.context.scene.collection.children.link(forest_col)

    rng = np.random.default_rng(seed)
    count_tree = 0
    count_shrub = 0
    batched_buckets: dict = {}

    # Three density tiers: ultra-dense near A-B corridor, medium mid-ground, sparse outer tile
    zones = [
        (-70.0, dist_ab + 100.0, -75.0, 75.0, 3.8, 1.6),
        (-130.0, dist_ab + 165.0, -140.0, 140.0, 6.8, 2.8),
        (x_min + 10.0, x_max - 10.0, y_min + 10.0, y_max - 10.0, 13.5, 5.2),
    ]

    for zi, (x0, x1, y0, y1, step, jit) in enumerate(zones):
        xs_arr = np.arange(max(x_min + 6.0, x0), min(x_max - 6.0, x1), step)
        ys_arr = np.arange(max(y_min + 6.0, y0), min(y_max - 6.0, y1), step)
        for gx in xs_arr:
            for gy in ys_arr:
                if zi == 1 and (-70.0 <= gx <= dist_ab + 100.0) and (-75.0 <= gy <= 75.0):
                    continue
                if zi == 2 and (-130.0 <= gx <= dist_ab + 165.0) and (-140.0 <= gy <= 140.0):
                    continue
                px = float(gx + rng.uniform(-jit, jit))
                py = float(gy + rng.uniform(-jit, jit))
                d_a = math.hypot(px - pad_a[0], py - pad_a[1])
                d_b = math.hypot(px - pad_b[0], py - pad_b[1])
                if d_a < 11.5:  # leave concrete road & staging clearing open
                    continue
                if d_b < 7.5:   # forest clearing right at hookup point
                    continue
                # Clear actual real-pilot pickup/dropoff clearings so Nadir hook camera never clips inside a canopy crown!
                if traj_doc is not None:
                    skip_clear = False
                    for ck, rad in (("pickup_xyz_est", 9.5), ("dropoff_xyz_est", 10.5)):
                        pt = traj_doc.get(ck)
                        if pt and math.hypot(px - float(pt[0]), py - float(pt[1])) < rad:
                            skip_clear = True
                            break
                    if skip_clear:
                        continue
                # Extended rural road corridor near Pad A
                if -60.0 < px < 66.0 and -10.0 < py < -1.8:
                    continue

                ci = int(np.clip(round((px - x_min) / max(x_max - x_min, 1.0) * (nx1 - 1)), 0, nx1 - 1))
                ri = int(np.clip(round((py - y_min) / max(y_max - y_min, 1.0) * (ny1 - 1)), 0, ny1 - 1))
                chm_h = float(chm_1m[ri, ci])
                is_bam = int(bam_1m[ri, ci]) > 0
                pz = z_at(px, py) - 0.15

                if chm_h >= 2.2:
                    h = float(np.clip(chm_h * rng.uniform(0.88, 1.12), 2.5, 21.0))
                    if is_bam or rng.random() < 0.72:
                        mesh = bam_meshes[int(rng.integers(0, len(bam_meshes)))]
                        xy_scale = h * float(rng.uniform(0.56, 0.78))
                        name = f"Bam_{count_tree}"
                    else:
                        if rng.random() < 0.30:
                            mesh = fir_meshes[0]
                            xy_scale = h * float(rng.uniform(0.60, 0.85))
                            name = f"Fir_{count_tree}"
                        else:
                            mesh = broad_meshes[int(rng.integers(0, len(broad_meshes)))]
                            xy_scale = h * float(rng.uniform(0.82, 1.18))
                            name = f"Brd_{count_tree}"
                    rx_i = float(rng.uniform(-0.07, 0.07))
                    ry_i = float(rng.uniform(-0.07, 0.07))
                    rz_i = float(rng.uniform(0.0, 2.0 * math.pi))
                    if batch_forest:
                        batched_buckets.setdefault(mesh.name, (mesh, []))[1].append(
                            (px, py, pz, rx_i, ry_i, rz_i, xy_scale, xy_scale, h)
                        )
                    else:
                        obj = bpy.data.objects.new(name, mesh)
                        obj.location = (px, py, pz)
                        obj.scale = (xy_scale, xy_scale, h)
                        obj.rotation_euler = (rx_i, ry_i, rz_i)
                        forest_col.objects.link(obj)
                    count_tree += 1
                elif zi == 0 and d_a > 12.0 and rng.random() < 0.20:
                    # Subtle clumped understory shrubs/ferns inside canopy gaps (never polka-dot bare slopes)
                    sh = float(rng.uniform(0.65, 2.0))
                    smesh = shrub_meshes[int(rng.integers(0, len(shrub_meshes)))]
                    spz = z_at(px, py) - 0.05
                    srz = float(rng.uniform(0.0, 2.0 * math.pi))
                    if batch_forest:
                        batched_buckets.setdefault(smesh.name, (smesh, []))[1].append(
                            (px, py, spz, 0.0, 0.0, srz, sh * 1.15, sh * 1.15, sh * 0.85)
                        )
                    else:
                        obj = bpy.data.objects.new(f"Shrub_{count_shrub}", smesh)
                        obj.location = (px, py, spz)
                        obj.scale = (sh * 1.15, sh * 1.15, sh * 0.85)
                        obj.rotation_euler = (0.0, 0.0, srz)
                        forest_col.objects.link(obj)
                    count_shrub += 1

    if batch_forest:
        n_batches = 0
        tot_polys = 0
        for mname, (tmpl_mesh, insts) in batched_buckets.items():
            b_obj = _build_batched_mesh_from_instances(f"ForestBatch_{mname}", tmpl_mesh, insts)
            forest_col.objects.link(b_obj)
            n_batches += 1
            tot_polys += len(b_obj.data.polygons)
        print(f"POPULATED_FOREST: trees={count_tree}, shrubs={count_shrub}, batched_objects={n_batches}, tot_polys={tot_polys}", flush=True)
    else:
        print(f"POPULATED_FOREST: trees={count_tree}, shrubs={count_shrub}", flush=True)


def _add_pole_cylinder(bm, p0, p1, r0, r1, sides=7, mat_idx=0):
    d = p1 - p0
    if d.length < 1e-4:
        return
    dn = d.normalized()
    ref = mathutils.Vector((0.0, 0.0, 1.0)) if abs(dn.z) < 0.9 else mathutils.Vector((1.0, 0.0, 0.0))
    u = dn.cross(ref).normalized()
    v = dn.cross(u).normalized()
    ring0 = [bm.verts.new(p0 + r0 * (math.cos(2 * math.pi * k / sides) * u + math.sin(2 * math.pi * k / sides) * v)) for k in range(sides)]
    ring1 = [bm.verts.new(p1 + r1 * (math.cos(2 * math.pi * k / sides) * u + math.sin(2 * math.pi * k / sides) * v)) for k in range(sides)]
    for k in range(sides):
        k2 = (k + 1) % sides
        f = bm.faces.new((ring0[k], ring0[k2], ring1[k2], ring1[k]))
        f.material_index = mat_idx
        f.smooth = True


def build_pads_props_and_payload(meta: dict, z_grid: np.ndarray, bundle_style: str, traj_doc: dict | None = None):
    """Authentic Pad A rural concrete road + stacked bamboo pile + flatbed truck, Pad B felled clearing, and slung bundle."""
    z_at = make_z_interp_fn(z_grid, meta)
    pad_a = meta["pad_A"]
    pad_b = traj_doc["pickup_xyz_est"] if (traj_doc and traj_doc.get("pickup_xyz_est")) else meta["pad_B"]

    # Materials
    mat_concrete = make_pbr_mat("RuralConcrete", (0.30, 0.29, 0.26), roughness=0.90, spec=0.10)
    mat_dirt = make_pbr_mat("ClearingDirt", (0.14, 0.11, 0.075), roughness=0.95, spec=0.05)
    mat_tarp = make_pbr_mat("PadTarp", (0.10, 0.16, 0.26), roughness=0.68, spec=0.18)
    mat_pole_g = make_pbr_mat("CutBambooGreen", (0.21, 0.25, 0.08), roughness=0.58, spec=0.18)
    mat_pole_t = make_pbr_mat("CutBambooTan", (0.28, 0.23, 0.11), roughness=0.64, spec=0.14)
    mat_strap = make_pbr_mat("RiggingStrapYellow", (0.85, 0.62, 0.06), roughness=0.55, spec=0.15)
    mat_rope = make_pbr_mat("DyneemaRope", (0.82, 0.78, 0.56), roughness=0.72, spec=0.10)
    mat_steel = make_pbr_mat("HookSteel", (0.06, 0.065, 0.07), roughness=0.40, metallic=0.85, spec=0.40)
    mat_truck_w = make_pbr_mat("TruckWhite", (0.68, 0.70, 0.71), roughness=0.42, metallic=0.15, spec=0.35)
    mat_truck_d = make_pbr_mat("TruckDark", (0.08, 0.08, 0.09), roughness=0.68, spec=0.20)
    mat_leaf_dry = make_foliage_mat("CutBambooLeaf", (0.065, 0.145, 0.032), (0.042, 0.095, 0.022), roughness=0.75)

    # 1. Rural concrete road strip beside Pad A (4.4 m wide, extended & gently tucked into terrain so ends never look abrupt)
    bm_rd = bmesh.new()
    xs_rd = np.linspace(pad_a[0] - 62.0, pad_a[0] + 68.0, 54)
    prev_pair = None
    for xi in xs_rd:
        yc = pad_a[1] - 5.2 + 1.8 * math.sin(0.06 * xi)
        y0, y1 = yc - 2.2, yc + 2.2
        end_fade = min(1.0, min(xi - (pad_a[0] - 62.0), (pad_a[0] + 68.0) - xi) / 14.0)
        z_lift = -0.10 + 0.19 * max(0.0, end_fade)
        v0 = bm_rd.verts.new((float(xi), y0, z_at(float(xi), y0) + z_lift))
        v1 = bm_rd.verts.new((float(xi), y1, z_at(float(xi), y1) + z_lift))
        if prev_pair is not None:
            f = bm_rd.faces.new((prev_pair[0], v0, v1, prev_pair[1]))
            f.smooth = True
        prev_pair = (v0, v1)
    m_rd = bpy.data.meshes.new("ConcreteRoadMesh")
    bm_rd.to_mesh(m_rd)
    bm_rd.free()
    o_rd = bpy.data.objects.new("ConcreteRoad", m_rd)
    o_rd.data.materials.append(mat_concrete)
    bpy.context.collection.objects.link(o_rd)

    # Subtle weathered staging tarp at Pad A (replaces fake bright orange disc!)
    bm_t = bmesh.new()
    bmesh.ops.create_cube(bm_t, size=1.0)
    m_t = bpy.data.meshes.new("PadATarpMesh")
    bm_t.to_mesh(m_t)
    bm_t.free()
    o_t = bpy.data.objects.new("PadATarp", m_t)
    o_t.location = (pad_a[0], pad_a[1], z_at(pad_a[0], pad_a[1]) + 0.08)
    o_t.scale = (3.4, 2.8, 0.06)
    o_t.data.materials.append(mat_tarp)
    bpy.context.collection.objects.link(o_t)

    # Roadside stacked raw bamboo pole pile near Pad A (matches real e026b5ca!)
    bm_pile = bmesh.new()
    px0, py0 = pad_a[0] + 6.5, pad_a[1] - 1.2
    pz0 = z_at(px0, py0) + 0.12
    rng = random.Random(88)
    for row in range(4):
        for col in range(7 - row):
            oy = (col - (6 - row) * 0.5) * 0.18 + rng.uniform(-0.02, 0.02)
            oz = row * 0.15 + rng.uniform(-0.01, 0.01)
            lx = rng.uniform(5.2, 6.4)
            _add_pole_cylinder(
                bm_pile,
                mathutils.Vector((px0 - lx * 0.5, py0 + oy, pz0 + oz)),
                mathutils.Vector((px0 + lx * 0.5, py0 + oy + rng.uniform(-0.06, 0.06), pz0 + oz + rng.uniform(-0.03, 0.04))),
                0.068, 0.048, sides=6, mat_idx=0 if rng.random() < 0.45 else 1,
            )
    m_pile = bpy.data.meshes.new("RoadsideBambooPile")
    bm_pile.to_mesh(m_pile)
    bm_pile.free()
    m_pile.materials.append(mat_pole_g)
    m_pile.materials.append(mat_pole_t)
    o_pile = bpy.data.objects.new("RoadsideBambooPile", m_pile)
    bpy.context.collection.objects.link(o_pile)

    # Simple parked rural flatbed pickup prop next to Pad A road
    tx, ty = pad_a[0] - 8.5, pad_a[1] - 6.0
    tz = z_at(tx, ty) + 0.12
    truck_col = bpy.data.collections.new("FlatbedTruck")
    bpy.context.scene.collection.children.link(truck_col)
    for part_name, loc, scl, mat in [
        ("TruckBed", (0.0, 0.0, 0.82), (3.1, 1.72, 0.42), mat_truck_w),
        ("TruckCab", (2.15, 0.0, 1.22), (1.35, 1.66, 1.15), mat_truck_w),
        ("TruckChassis", (0.65, 0.0, 0.46), (4.2, 1.48, 0.34), mat_truck_d),
        ("TruckGlass", (2.40, 0.0, 1.42), (0.95, 1.50, 0.48), mat_truck_d),
    ]:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(tx + loc[0], ty + loc[1], tz + loc[2]))
        po = bpy.context.active_object
        po.name = part_name
        po.scale = scl
        po.data.materials.append(mat)
        for col in list(po.users_collection):
            col.objects.unlink(po)
        truck_col.objects.link(po)

    # 2. Pad B realistic forest clearing: NO flat beige slab! Scattered felled bamboo culms & leafy cuttings directly on terrain (matches 31fcc134!)
    bx, by = pad_b[0], pad_b[1]
    bm_fel = bmesh.new()
    rng_b = random.Random(3134)
    for i in range(44):
        ang = rng_b.uniform(0.0, math.pi)
        cx_i = bx + rng_b.uniform(-4.4, 4.4)
        cy_i = by + rng_b.uniform(-4.4, 4.4)
        l_i = rng_b.uniform(2.4, 5.8)
        z0 = z_at(cx_i - 0.5 * l_i * math.cos(ang), cy_i - 0.5 * l_i * math.sin(ang)) + 0.08 + rng_b.uniform(0.0, 0.16)
        z1 = z_at(cx_i + 0.5 * l_i * math.cos(ang), cy_i + 0.5 * l_i * math.sin(ang)) + 0.08 + rng_b.uniform(0.0, 0.22)
        p0 = mathutils.Vector((cx_i - 0.5 * l_i * math.cos(ang), cy_i - 0.5 * l_i * math.sin(ang), z0))
        p1 = mathutils.Vector((cx_i + 0.5 * l_i * math.cos(ang), cy_i + 0.5 * l_i * math.sin(ang), z1))
        _add_pole_cylinder(bm_fel, p0, p1, 0.052, 0.034, sides=5, mat_idx=0 if i % 2 == 0 else 1)
    # Scatter cut leafy bamboo twigs in the clearing
    for i in range(18):
        tx = bx + rng_b.uniform(-3.8, 3.8)
        ty = by + rng_b.uniform(-3.8, 3.8)
        tz = z_at(tx, ty) + 0.15
        _add_leaf_spray(bm_fel, mathutils.Vector((tx, ty, tz)), rng_b.uniform(0, 6.28), rng_b, n_blades=6,
                        len_range=(0.45, 0.85), wid_mult_range=(0.22, 0.34), droop_range=(-0.10, 0.18), mat_choices=(2,))
    m_fel = bpy.data.meshes.new("PadBFelledBamboo")
    bm_fel.to_mesh(m_fel)
    bm_fel.free()
    m_fel.materials.append(mat_pole_g)
    m_fel.materials.append(mat_pole_t)
    m_fel.materials.append(mat_leaf_dry)
    o_fel = bpy.data.objects.new("PadBFelledBamboo", m_fel)
    bpy.context.collection.objects.link(o_fel)

    # 3. Slung bamboo bundle (two real DJI styles: horizontal strapped poles OR vertical leafy culms)
    bm_bun = bmesh.new()
    if bundle_style == "vertical_culms":
        rng_v = random.Random(7022)
        for i in range(5):
            ang = 2.0 * math.pi * i / 5.0
            ox, oy = 0.07 * math.cos(ang), 0.07 * math.sin(ang)
            p_top = mathutils.Vector((ox, oy, 0.25))
            p_bot = mathutils.Vector((ox * 2.2 + rng_v.uniform(-0.18, 0.18), oy * 2.2 + rng_v.uniform(-0.18, 0.18), -7.2))
            _add_pole_cylinder(bm_bun, p_top, p_bot, 0.055, 0.025, sides=6, mat_idx=0 if i % 2 == 0 else 1)
            for zf in (-3.6, -4.7, -5.8, -6.7):
                pt = p_top.lerp(p_bot, (0.25 - zf) / 7.45)
                _add_leaf_spray(bm_bun, pt, ang, rng_v, n_blades=8, len_range=(0.45, 0.85), wid_mult_range=(0.24, 0.34), droop_range=(-0.38, -0.05), mat_choices=(3,))
        # Hook shackle at top
        _add_pole_cylinder(bm_bun, mathutils.Vector((0, 0, 0.45)), mathutils.Vector((0, 0, 0.15)), 0.08, 0.08, sides=8, mat_idx=2)
    else:
        rng_h = random.Random(2605)
        for i in range(15):
            ox = rng_h.uniform(-0.16, 0.16)
            oz = rng_h.uniform(-0.15, 0.15)
            l_half = rng_h.uniform(2.35, 2.75)
            _add_pole_cylinder(
                bm_bun,
                mathutils.Vector((ox, -l_half, oz)),
                mathutils.Vector((ox * 1.15, l_half, oz * 1.15)),
                0.062, 0.044, sides=6, mat_idx=0 if i % 2 == 0 else 1,
            )
        # Yellow nylon rigging straps around bundle + steel hook shackle above
        for sy in (-0.85, 0.85):
            _add_pole_cylinder(bm_bun, mathutils.Vector((0, sy - 0.05, 0)), mathutils.Vector((0, sy + 0.05, 0)), 0.23, 0.23, sides=10, mat_idx=4)
        _add_pole_cylinder(bm_bun, mathutils.Vector((0, 0, 0.40)), mathutils.Vector((0, 0, 0.12)), 0.075, 0.075, sides=8, mat_idx=2)

    m_bun = bpy.data.meshes.new("SlungBambooBundleMesh")
    bm_bun.to_mesh(m_bun)
    bm_bun.free()
    m_bun.materials.append(mat_pole_g)    # 0
    m_bun.materials.append(mat_pole_t)    # 1
    m_bun.materials.append(mat_steel)     # 2
    m_bun.materials.append(mat_leaf_dry)  # 3
    m_bun.materials.append(mat_strap)     # 4
    bundle_obj = bpy.data.objects.new("SlungBambooBundle", m_bun)
    bpy.context.collection.objects.link(bundle_obj)

    # 4. Visible braided Dyneema sling rope (thin crisp line; starts cleanly below nadir camera near-clip!)
    bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.0075, depth=1.0, location=(0, 0, 0))
    cable_obj = bpy.context.active_object
    cable_obj.name = "SlingCable"
    cable_obj.data.materials.append(mat_rope)
    return bundle_obj, cable_obj


def build_airframe_corner_arms(enabled: bool):
    """Subtle dark-carbon front rotor arms & translucent spinning prop tips at the outer top corners of forward_fpv."""
    if not enabled:
        return None
    mat_carbon = make_pbr_mat("UAVCarbonCorner", (0.035, 0.04, 0.045), roughness=0.45, metallic=0.35, spec=0.30)
    mat_blade = bpy.data.materials.new("UAVBladeBlur")
    mat_blade.use_nodes = True
    bsdf_b = mat_blade.node_tree.nodes.get("Principled BSDF")
    set_input_safe(bsdf_b, "Base Color", (0.05, 0.055, 0.06, 1.0))
    set_input_safe(bsdf_b, "Roughness", 0.55)
    set_input_safe(bsdf_b, "Specular IOR Level", 0.14)
    set_input_safe(bsdf_b, "Alpha", 0.32)

    bm = bmesh.new()
    # Positioned sleekly at outer top-left/right periphery of 14.5mm forward gimbal (visible in both -23 & -29 deg pitch!)
    for side in (-1.0, 1.0):
        _add_pole_cylinder(bm, mathutils.Vector((1.02, side * 0.44, -0.22)),
                           mathutils.Vector((1.56, side * 0.80, -0.28)), 0.017, 0.014, sides=6, mat_idx=0)
        _add_pole_cylinder(bm, mathutils.Vector((1.56, side * 0.80, -0.28)),
                           mathutils.Vector((1.56, side * 0.80, -0.24)), 0.030, 0.028, sides=8, mat_idx=0)
        res_disc = bmesh.ops.create_cone(
            bm, cap_ends=True, segments=20, radius1=0.22, radius2=0.22, depth=0.005,
            matrix=mathutils.Matrix.Translation((1.56, side * 0.80, -0.235)),
        )
        disc_verts = set(res_disc["verts"])
        for f in bm.faces:
            if all(v in disc_verts for v in f.verts):
                f.material_index = 1
                f.smooth = True
    mesh = bpy.data.meshes.new("AirframeCornerArms")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat_carbon)
    mesh.materials.append(mat_blade)
    obj = bpy.data.objects.new("AirframeCornerArms", mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def configure_render_engine(scene, engine: str, device: str, samples: int, threads: int,
                            use_denoising: bool, png_compression: int, persistent_data: bool,
                            gpu_id: int = -1) -> dict:
    """Configure Cycles (CPU/CUDA/OPTIX) or EEVEE Next with safe backward-compatible fallbacks."""
    engine_u = engine.upper()
    device_u = device.upper()
    used_devices = []
    actual_engine = "CYCLES"
    actual_device = "CPU"
    actual_denoiser = None

    if engine_u == "EEVEE":
        candidates = ["BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"]
        chosen = None
        for c in candidates:
            try:
                scene.render.engine = c
                chosen = c
                break
            except TypeError:
                continue
        if chosen is None:
            raise RuntimeError("No EEVEE render engine available in this Blender build")
        actual_engine = chosen
        actual_device = "GPU_EGL"
        try:
            scene.eevee.taa_render_samples = max(1, int(samples))
        except Exception:
            pass
        try:
            scene.eevee.use_raytracing = False
        except Exception:
            pass
        for attr, val in (
            ("use_shadows", True),
            ("shadow_ray_count", 1),
            ("shadow_step_count", 4),
            ("shadow_resolution_scale", 1.0),
        ):
            try:
                if hasattr(scene.eevee, attr):
                    setattr(scene.eevee, attr, val)
            except Exception:
                pass
    else:
        scene.render.engine = "CYCLES"
        actual_engine = "CYCLES"
        scene.cycles.samples = int(samples)
        if device_u in ("CUDA", "OPTIX"):
            prefs = bpy.context.preferences.addons["cycles"].preferences
            prefs.compute_device_type = device_u
            prefs.get_devices()
            matching = [d for d in prefs.devices if d.type == device_u]
            if not matching:
                raise RuntimeError(f"Requested Cycles device {device_u} not found; devices={[ (d.type, d.name) for d in prefs.devices ]}")
            for d in prefs.devices:
                d.use = False
            if gpu_id >= 0:
                chosen_devs = [matching[gpu_id]] if gpu_id < len(matching) else [matching[0]]
            else:
                chosen_devs = matching
            for d in chosen_devs:
                d.use = True
                used_devices.append(f"{d.type}:{d.name}")
            scene.cycles.device = "GPU"
            actual_device = device_u
        else:
            scene.cycles.device = "CPU"
            actual_device = "CPU"
            used_devices.append("CPU")

        scene.cycles.use_denoising = bool(use_denoising)
        if use_denoising:
            preferred = "OPTIX" if actual_device == "OPTIX" else "OPENIMAGEDENOISE"
            fallback_order = [preferred, "OPENIMAGEDENOISE"] if preferred != "OPENIMAGEDENOISE" else ["OPENIMAGEDENOISE"]
            for dn in fallback_order:
                try:
                    scene.cycles.denoiser = dn
                    if dn == "OPENIMAGEDENOISE":
                        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
                    actual_denoiser = dn
                    break
                except Exception:
                    continue

        scene.cycles.max_bounces = 4
        scene.cycles.diffuse_bounces = 2
        scene.cycles.glossy_bounces = 1
        scene.cycles.transmission_bounces = 1
        scene.cycles.transparent_max_bounces = 2
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = 0.035

        if hasattr(scene.render, "use_persistent_data"):
            scene.render.use_persistent_data = bool(persistent_data and actual_device in ("CUDA", "OPTIX"))

    compositor_dev = "CPU"
    if (actual_device in ("CUDA", "OPTIX") or actual_engine in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE")) and hasattr(scene.render, "compositor_device"):
        try:
            scene.render.compositor_device = "GPU"
            compositor_dev = str(scene.render.compositor_device)
        except Exception as e:
            print(f"COMPOSITOR_GPU_FALLBACK_CPU: {e}", flush=True)
            compositor_dev = str(getattr(scene.render, "compositor_device", "CPU"))

    scene.render.threads_mode = "FIXED"
    scene.render.threads = int(threads)
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = int(np.clip(png_compression, 0, 100))

    return {
        "engine": actual_engine,
        "device": actual_device,
        "compositor_device": compositor_dev,
        "gpu_devices_used": used_devices,
        "samples": int(samples),
        "use_denoising": bool(use_denoising and actual_engine == "CYCLES"),
        "denoiser": actual_denoiser if actual_engine == "CYCLES" else None,
        "persistent_data": bool(getattr(scene.render, "use_persistent_data", False)) if actual_engine == "CYCLES" else False,
        "png_compression": int(scene.render.image_settings.compression),
        "blender_version": bpy.app.version_string,
    }


def setup_world_and_cameras(width: int, height: int, samples: int, threads: int, weather_name: str,
                            engine: str = "CYCLES", device: str = "CPU", use_denoising: bool = True,
                            png_compression: int = 15, persistent_data: bool = True, gpu_id: int = -1,
                            eevee_sun_energy: float = 8.5, eevee_bg_strength: float = 0.80,
                            eevee_exposure: float = -1.10):
    wp = WEATHER_PRESETS[weather_name]
    scene = bpy.context.scene
    render_info = configure_render_engine(
        scene, engine=engine, device=device, samples=samples, threads=threads,
        use_denoising=use_denoising, png_compression=png_compression,
        persistent_data=persistent_data, gpu_id=gpu_id,
    )
    is_eevee = render_info["engine"] in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE")

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100

    # Physical sky & atmosphere
    world = bpy.data.worlds.new("SichuanWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputWorld")
    bg_n = nt.nodes.new("ShaderNodeBackground")
    bg_n.inputs["Strength"].default_value = float(eevee_bg_strength if (is_eevee and wp["sky_mode"] == "nishita") else wp["world_strength"])

    if wp["sky_mode"] == "nishita":
        sky = nt.nodes.new("ShaderNodeTexSky")
        sky.sky_type = "NISHITA"
        sky.sun_disc = (not is_eevee)
        sky.sun_size = math.radians(1.2)
        sky.sun_intensity = 0.88
        sky.sun_elevation = math.radians(wp["sun_elevation_deg"])
        sky.sun_rotation = math.radians(wp["sun_rotation_deg"])
        sky.air_density = float(wp["air_density"])
        sky.dust_density = float(wp["dust_density"])
        sky.ozone_density = float(wp["ozone_density"])
        nt.links.new(sky.outputs["Color"], bg_n.inputs["Color"])
        if is_eevee:
            # EEVEE Next does not cast directional shadows from World Nishita sun_disc;
            # add an explicit matched physical SUN lamp with real-time shadows.
            sun_data = bpy.data.lights.new("EeveeDirectSun", type="SUN")
            sun_data.energy = float(eevee_sun_energy)
            sun_data.angle = math.radians(1.5)
            sun_data.color = (1.0, 0.96, 0.90)
            sun_data.use_shadow = True
            sun_obj = bpy.data.objects.new("EeveeDirectSun", sun_data)
            sun_obj.rotation_euler = (
                math.radians(90.0 - float(wp["sun_elevation_deg"])),
                0.0,
                math.radians(float(wp["sun_rotation_deg"])),
            )
            scene.collection.objects.link(sun_obj)
    else:
        # Cool overcast subtropical Sichuan diffuse dome + soft directional sun fill
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.0
        ramp.color_ramp.elements[0].color = (*wp["sky_color_low"], 1.0)
        ramp.color_ramp.elements[-1].position = 0.65
        ramp.color_ramp.elements[-1].color = (*wp["sky_color_high"], 1.0)
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], bg_n.inputs["Color"])

        sun_data = bpy.data.lights.new("SoftSun", type="SUN")
        sun_data.energy = float(wp["sun_energy"])
        sun_data.angle = math.radians(float(wp["sun_angle_deg"]))
        sun_data.color = (0.98, 0.99, 1.0)
        sun_obj = bpy.data.objects.new("SoftSun", sun_data)
        sun_obj.rotation_euler = (math.radians(90.0 - wp["sun_elevation_deg"]), 0.0, math.radians(wp["sun_rotation_deg"]))
        scene.collection.objects.link(sun_obj)

    nt.links.new(bg_n.outputs["Background"], out_n.inputs["Surface"])

    # Compositor: Mist Pass blue-grey mountain aerial perspective!
    scene.view_layers[0].use_pass_mist = True
    world.mist_settings.start = float(wp["mist_start"])
    world.mist_settings.depth = float(wp["mist_depth"])
    world.mist_settings.falloff = "QUADRATIC"

    scene.use_nodes = True
    cnt = scene.node_tree
    cnt.nodes.clear()
    rl = cnt.nodes.new("CompositorNodeRLayers")
    map_r = cnt.nodes.new("CompositorNodeMapRange")
    map_r.use_clamp = True
    map_r.inputs["From Min"].default_value = 0.0
    map_r.inputs["From Max"].default_value = 1.0
    map_r.inputs["To Min"].default_value = 0.0
    map_r.inputs["To Max"].default_value = float(wp["mist_max"])
    cnt.links.new(rl.outputs["Mist"], map_r.inputs["Value"])

    mix_mist = cnt.nodes.new("CompositorNodeMixRGB")
    mix_mist.blend_type = "MIX"
    mix_mist.inputs[2].default_value = (*wp["mist_color"], 1.0)
    cnt.links.new(map_r.outputs["Value"], mix_mist.inputs["Fac"])
    cnt.links.new(rl.outputs["Image"], mix_mist.inputs[1])

    comp = cnt.nodes.new("CompositorNodeComposite")
    cnt.links.new(mix_mist.outputs["Image"], comp.inputs["Image"])

    # Color management: AgX (authentic DSLR dynamic range & rich emerald shadows!)
    try:
        scene.view_settings.view_transform = "AgX"
        try:
            scene.view_settings.look = "AgX - Medium High Contrast"
        except Exception:
            scene.view_settings.look = "None"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
        scene.view_settings.look = "Medium High Contrast"
    scene.view_settings.exposure = float(eevee_exposure if (is_eevee and wp["sky_mode"] == "nishita") else wp["exposure"])

    # Camera 1: Forward FPV (DJI Agras wide-angle front gimbal)
    fwd_data = bpy.data.cameras.new("ForwardFPV")
    fwd_data.lens = 14.5
    fwd_data.sensor_width = 36.0
    fwd_data.clip_start = 0.25
    fwd_data.clip_end = 3500.0
    cam_fwd = bpy.data.objects.new("ForwardFPV", fwd_data)
    scene.collection.objects.link(cam_fwd)

    # Camera 2: Nadir Belly Hook Cam (DJI straight-down cargo cam)
    nad_data = bpy.data.cameras.new("NadirBelly")
    nad_data.lens = 16.5
    nad_data.sensor_width = 36.0
    nad_data.clip_start = 0.25
    nad_data.clip_end = 3500.0
    cam_nad = bpy.data.objects.new("NadirBelly", nad_data)
    scene.collection.objects.link(cam_nad)

    scene.camera = cam_fwd
    return cam_fwd, cam_nad, render_info


def camera_intrinsics(cam_obj, width: int, height: int):
    lens = float(cam_obj.data.lens)
    sw = float(cam_obj.data.sensor_width)
    fx = width * lens / sw
    fy = fx  # square pixels
    cx = width * 0.5
    cy = height * 0.5
    sh = sw * float(height) / float(width)
    return {
        "fx": round(fx, 3),
        "fy": round(fy, 3),
        "cx": round(cx, 3),
        "cy": round(cy, 3),
        "K": [
            [round(fx, 6), 0.0, round(cx, 6)],
            [0.0, round(fy, 6), round(cy, 6)],
            [0.0, 0.0, 1.0],
        ],
        "distortion_model": "pinhole_zero_distortion",
        "distortion_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
        "lens_mm": lens,
        "sensor_width_mm": sw,
        "sensor_height_mm": round(sh, 4),
        "hfov_deg": round(math.degrees(2.0 * math.atan(sw / (2.0 * lens))), 2),
        "vfov_deg": round(math.degrees(2.0 * math.atan(sh / (2.0 * lens))), 2),
        "width": int(width),
        "height": int(height),
    }


def compute_nadir_euler(yaw_rad: float):
    """Gimbal-lock-free explicit rotation matrix for straight-down Nadir camera.
      -Z_cam = (0, 0, -1)  -> Z_cam = (0, 0, +1)
      +Y_cam (image top)   = (cos(yaw), sin(yaw), 0)
      +X_cam (image right) = cross(Y_cam, Z_cam) = (sin(yaw), -cos(yaw), 0)
    """
    x_cam = mathutils.Vector((math.sin(yaw_rad), -math.cos(yaw_rad), 0.0))
    y_cam = mathutils.Vector((math.cos(yaw_rad), math.sin(yaw_rad), 0.0))
    z_cam = mathutils.Vector((0.0, 0.0, 1.0))
    rot_m = mathutils.Matrix((x_cam, y_cam, z_cam)).transposed()
    return rot_m.to_euler(), rot_m


def update_frame_pose(cam_fwd, cam_nad, airframe_obj, bundle_obj, cable_obj, rec: dict):
    uav = mathutils.Vector(rec["uav_pos"])
    load = mathutils.Vector(rec["load_pos"])
    yaw_rad = math.radians(float(rec.get("yaw_deg", 0.0)))
    is_loaded = bool(rec.get("is_loaded", False))

    # Forward FPV gimbal: horizon-stabilized, slightly steeper tilt when loaded so cargo corridor stays framed
    fwd = mathutils.Vector((math.cos(yaw_rad), math.sin(yaw_rad), 0.0))
    cam_fwd.location = uav + 0.90 * fwd + mathutils.Vector((0.0, 0.0, -0.32))
    pitch_deg = float(rec.get("fwd_pitch_deg", -29.0 if is_loaded else -23.0))
    pitch_rad = math.radians(pitch_deg)
    look_dir = mathutils.Vector((
        math.cos(pitch_rad) * math.cos(yaw_rad),
        math.cos(pitch_rad) * math.sin(yaw_rad),
        math.sin(pitch_rad),
    ))
    cam_fwd.rotation_euler = look_dir.to_track_quat("-Z", "Y").to_euler()

    # Nadir belly hook camera: offset ahead of rope attachment so the thin braided rope streams cleanly downward into frame
    cam_nad.location = uav + 0.36 * fwd + mathutils.Vector((0.0, 0.0, -0.35))
    nad_euler, _ = compute_nadir_euler(yaw_rad)
    cam_nad.rotation_euler = nad_euler

    if airframe_obj is not None:
        airframe_obj.location = uav
        airframe_obj.rotation_euler = (0.0, 0.0, yaw_rad)

    # Slung bamboo bundle (aligned perpendicular to flight direction for horizontal poles).
    # When unloaded, bundle stays parked at rec["bundle_pos"] on Pad B / Pad A ground — never floats in mid-air.
    bun = mathutils.Vector(rec.get("bundle_pos", rec["load_pos"]))
    bundle_obj.location = bun
    bundle_obj.rotation_euler = (0.0, 0.0, yaw_rad + math.pi * 0.5)

    # Braided sling rope from UAV belly winch (below camera plane!) to load anchor / empty hook
    belly = uav + mathutils.Vector((0.0, 0.0, -0.78))
    vec = load - belly
    L = max(0.20, vec.length)
    cable_obj.location = (belly + load) * 0.5
    cable_obj.scale = (1.0, 1.0, L)
    cable_obj.rotation_euler = vec.to_track_quat("Z", "Y").to_euler()


def mat4_to_list(m: mathutils.Matrix):
    return [[round(float(m[r][c]), 6) for c in range(4)] for r in range(4)]


_BLENDER_TO_OPENCV = mathutils.Matrix.Diagonal((1.0, -1.0, -1.0, 1.0))


def c2w_blender_to_opencv(m: mathutils.Matrix):
    """Convert Blender/OpenGL camera-to-world (+X right, +Y up, -Z forward)
    to OpenCV camera-to-world (+X right, +Y down, +Z forward)."""
    return mat4_to_list(m @ _BLENDER_TO_OPENCV)


def _open_ffmpeg_bmp_pipe(out_mp4: Path, fps: float, codec: str, crf: int):
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "image2pipe", "-vcodec", "bmp", "-framerate", str(fps), "-i", "-",
    ]
    if codec == "h264_nvenc":
        cmd += ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", str(crf), "-b:v", "0", "-pix_fmt", "yuv420p"]
    elif codec == "libx265":
        cmd += ["-c:v", "libx265", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p", "-x265-params", "log-level=error"]
    else:
        cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p"]
    cmd += ["-movflags", "+faststart", str(out_mp4)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def main():
    t_proc0 = time.time()
    args = parse_args()
    scene_dir = Path(args.scenes_root) / args.site
    meta = json.loads((scene_dir / "scene_meta.json").read_text())
    traj_doc = json.loads(Path(args.traj).read_text())
    traj = traj_doc["trajectory"]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fwd_dir = out_dir / "frames_forward"
    nad_dir = out_dir / "frames_nadir"
    ref_dir = out_dir / "reference_frames"
    ref_set = set(int(x.strip()) for x in args.save_ref_frames.split(",") if x.strip().isdigit())
    if args.output_mode == "png":
        if args.cameras in ("both", "forward"):
            fwd_dir.mkdir(exist_ok=True)
        if args.cameras in ("both", "nadir"):
            nad_dir.mkdir(exist_ok=True)
    elif ref_set:
        ref_dir.mkdir(exist_ok=True)

    batch_forest = (args.engine == "EEVEE") if args.batch_forest is None else bool(args.batch_forest)

    clear_scene()
    _terrain, z_grid = build_terrain_mesh(scene_dir, meta)
    build_distant_mountain_skirt(meta, z_grid)
    populate_meta_chm_forest(scene_dir, meta, z_grid, seed=args.seed, traj_doc=traj_doc, batch_forest=batch_forest)
    bundle_obj, cable_obj = build_pads_props_and_payload(meta, z_grid, args.bundle_style, traj_doc=traj_doc)
    airframe_obj = build_airframe_corner_arms(args.show_airframe_corners)
    cam_fwd, cam_nad, render_info = setup_world_and_cameras(
        args.width, args.height, args.samples, args.threads, args.weather,
        engine=args.engine, device=args.device, use_denoising=(not args.no_denoising),
        png_compression=args.png_compression, persistent_data=(not args.no_persistent_data),
        gpu_id=args.gpu_id, eevee_sun_energy=args.eevee_sun_energy,
        eevee_bg_strength=args.eevee_bg_strength, eevee_exposure=args.eevee_exposure,
    )
    render_info["batch_forest"] = batch_forest
    render_info["output_mode"] = args.output_mode
    if args.output_mode == "mp4":
        render_info["mp4_codec"] = args.mp4_codec
        render_info["mp4_crf"] = int(args.mp4_crf)
    wall_s_scene_build = round(time.time() - t_proc0, 3)
    print(f"RENDER_CONFIG: {json.dumps(render_info)} scene_build_s={wall_s_scene_build}", flush=True)

    scene = bpy.context.scene
    if args.preview_only:
        idxs = [int(len(traj) * 0.16), int(len(traj) * 0.45), int(len(traj) * 0.72)]
        for k, idx in enumerate(idxs):
            rec = traj[min(idx, len(traj) - 1)]
            update_frame_pose(cam_fwd, cam_nad, airframe_obj, bundle_obj, cable_obj, rec)
            if args.cameras in ("both", "forward"):
                if airframe_obj is not None:
                    airframe_obj.hide_render = False
                scene.camera = cam_fwd
                p_fwd = out_dir / f"preview_{args.site}_{k}_fwd_f{idx:04d}.png"
                scene.render.filepath = str(p_fwd)
                bpy.ops.render.render(write_still=True)
                print(f"PREVIEW_FWD: {p_fwd} (phase={rec['phase']}, t={rec['t_s']}s)", flush=True)
            if args.cameras in ("both", "nadir"):
                if airframe_obj is not None:
                    airframe_obj.hide_render = True
                scene.camera = cam_nad
                p_nad = out_dir / f"preview_{args.site}_{k}_nad_f{idx:04d}.png"
                scene.render.filepath = str(p_nad)
                bpy.ops.render.render(write_still=True)
                print(f"PREVIEW_NAD: {p_nad} (phase={rec['phase']}, t={rec['t_s']}s)", flush=True)
        return

    sel_idxs_all = list(range(0, len(traj), max(1, args.frame_stride)))
    s0 = max(0, int(args.frame_start))
    s1 = len(sel_idxs_all) if int(args.frame_end) < 0 else min(len(sel_idxs_all), int(args.frame_end))
    shard_records = []

    intr_fwd = camera_intrinsics(cam_fwd, args.width, args.height)
    intr_nad = camera_intrinsics(cam_nad, args.width, args.height)

    t_render0 = time.time()
    n_shard = max(0, s1 - s0)
    fwd_times = [0.0] * n_shard
    nad_times = [0.0] * n_shard
    for out_i in range(s0, s1):
        idx = sel_idxs_all[out_i]
        rec = traj[idx]
        shard_records.append({
            "frame_idx": out_i,
            "traj_idx": idx,
            "rec": rec,
            "file_forward": None,
            "file_nadir": None,
            "extrinsic_forward_c2w": None,
            "extrinsic_nadir_c2w": None,
            "extrinsic_forward_c2w_opencv": None,
            "extrinsic_nadir_c2w_opencv": None,
            "intrinsic_forward": intr_fwd,
            "intrinsic_nadir": intr_nad,
            "wall_s_frame": 0.0,
        })

    # Pass-separated rendering avoids toggling airframe_obj.hide_render every half-frame,
    # eliminating repeated scene/BVH rebuilds across static terrain & forest.
    shm_root = Path("/dev/shm") if Path("/dev/shm").is_dir() else out_dir
    tmp_bmp = shm_root / f"wm_frame_{os.getpid()}.bmp"
    has_split_rates = bool(n_shard > 0 and "is_master_10hz" in shard_records[0]["rec"] and "is_train_4hz" in shard_records[0]["rec"])
    video_outputs = {}

    def _run_camera_pass(cam_name: str, cam_obj, hide_airframe: bool, times_arr: list):
        if airframe_obj is not None:
            airframe_obj.hide_render = hide_airframe
        scene.camera = cam_obj
        is_mp4 = (args.output_mode == "mp4")
        p_main = p_4hz = None
        if is_mp4:
            scene.render.image_settings.file_format = "BMP"
            scene.render.image_settings.color_mode = "RGB"
            if has_split_rates:
                out_10 = out_dir / f"{cam_name}_10hz.mp4"
                out_4 = out_dir / f"{cam_name}_4hz.mp4"
                p_main = _open_ffmpeg_bmp_pipe(out_10, 10.0, args.mp4_codec, args.mp4_crf)
                p_4hz = _open_ffmpeg_bmp_pipe(out_4, 4.0, args.mp4_codec, args.mp4_crf)
                video_outputs[f"{cam_name}_10hz"] = str(out_10)
                video_outputs[f"{cam_name}_4hz"] = str(out_4)
            else:
                out_v = out_dir / f"{cam_name}.mp4"
                p_main = _open_ffmpeg_bmp_pipe(out_v, args.mp4_fps, args.mp4_codec, args.mp4_crf)
                video_outputs[cam_name] = str(out_v)

        try:
            for li, out_i in enumerate(range(s0, s1)):
                t_fi = time.time()
                rec = shard_records[li]["rec"]
                update_frame_pose(cam_fwd, cam_nad, airframe_obj, bundle_obj, cable_obj, rec)
                bpy.context.view_layer.update()
                shard_records[li][f"extrinsic_{cam_name}_c2w"] = mat4_to_list(cam_obj.matrix_world)
                shard_records[li][f"extrinsic_{cam_name}_c2w_opencv"] = c2w_blender_to_opencv(cam_obj.matrix_world)

                if is_mp4:
                    scene.render.image_settings.file_format = "BMP"
                    scene.render.filepath = str(tmp_bmp)
                    bpy.ops.render.render(write_still=True)
                    raw_bytes = tmp_bmp.read_bytes()
                    if has_split_rates:
                        if rec.get("is_master_10hz"):
                            p_main.stdin.write(raw_bytes)
                        if rec.get("is_train_4hz"):
                            p_4hz.stdin.write(raw_bytes)
                    else:
                        p_main.stdin.write(raw_bytes)
                    shard_records[li][f"file_{cam_name}"] = video_outputs.get(f"{cam_name}_10hz", video_outputs.get(cam_name))
                    if out_i in ref_set:
                        ref_png = ref_dir / f"frame_{out_i:04d}_{cam_name}.png"
                        subprocess.check_call([
                            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                            "-i", str(tmp_bmp), str(ref_png),
                        ])
                else:
                    dst_dir = fwd_dir if cam_name == "forward" else nad_dir
                    fp = dst_dir / f"frame_{out_i:04d}.png"
                    scene.render.filepath = str(fp)
                    bpy.ops.render.render(write_still=True)
                    shard_records[li][f"file_{cam_name}"] = str(fp)

                dt_i = time.time() - t_fi
                times_arr[li] = dt_i
                if li % 15 == 0 or li == n_shard - 1:
                    avg_s = sum(times_arr[:li + 1]) / (li + 1)
                    tag = "FWD" if cam_name == "forward" else "NAD"
                    print(f"WM_FRAME_{tag} {out_i}/{len(sel_idxs_all)} (shard {s0}:{s1}, t={rec['t_s']}s, dt={dt_i:.3f}s, avg={avg_s:.3f}s)", flush=True)
        finally:
            if tmp_bmp.exists():
                try:
                    tmp_bmp.unlink()
                except OSError:
                    pass
            for proc in (p_main, p_4hz):
                if proc is not None:
                    try:
                        proc.stdin.close()
                    except Exception:
                        pass
                    rc = proc.wait()
                    if rc != 0:
                        raise RuntimeError(f"ffmpeg pipe exited with code {rc} for {cam_name}")

    def _run_anim_mp4_pass(cam_name: str, cam_obj, hide_airframe: bool, subset_indices: list, fps_val: float, out_mp4: Path):
        """Fastest native Blender render(animation=True) H.264 pass (eliminates per-frame pipeline teardown)."""
        if not subset_indices:
            return 0.0
        for obj in (cam_fwd, cam_nad, airframe_obj, bundle_obj, cable_obj):
            if obj is not None and obj.animation_data is not None:
                obj.animation_data_clear()
        scene.frame_start = 1
        scene.frame_end = len(subset_indices)
        for kf, li in enumerate(subset_indices, 1):
            rec = shard_records[li]["rec"]
            update_frame_pose(cam_fwd, cam_nad, airframe_obj, bundle_obj, cable_obj, rec)
            bpy.context.view_layer.update()
            if shard_records[li][f"extrinsic_{cam_name}_c2w"] is None:
                shard_records[li][f"extrinsic_{cam_name}_c2w"] = mat4_to_list(cam_obj.matrix_world)
                shard_records[li][f"extrinsic_{cam_name}_c2w_opencv"] = c2w_blender_to_opencv(cam_obj.matrix_world)
            for obj in (cam_fwd, cam_nad, airframe_obj, bundle_obj, cable_obj):
                if obj is not None:
                    obj.keyframe_insert(data_path="location", frame=kf)
                    obj.keyframe_insert(data_path="rotation_euler", frame=kf)
            cable_obj.keyframe_insert(data_path="scale", frame=kf)
            shard_records[li][f"file_{cam_name}"] = str(out_mp4)

        if airframe_obj is not None:
            airframe_obj.hide_render = hide_airframe
        scene.camera = cam_obj
        scene.render.image_settings.file_format = "FFMPEG"
        scene.render.ffmpeg.format = "MPEG4"
        scene.render.ffmpeg.codec = "H264"
        scene.render.ffmpeg.constant_rate_factor = "HIGH"
        scene.render.ffmpeg.ffmpeg_preset = args.mp4_preset
        scene.render.fps = int(round(fps_val))
        scene.render.filepath = str(out_mp4)
        t_a0 = time.time()
        bpy.ops.render.render(animation=True)
        return time.time() - t_a0

    if args.output_mode == "anim_mp4":
        idx_10 = [li for li in range(n_shard) if shard_records[li]["rec"].get("is_master_10hz", True)] if has_split_rates else list(range(n_shard))
        idx_4 = [li for li in range(n_shard) if shard_records[li]["rec"].get("is_train_4hz", False)] if has_split_rates else []
        if args.cameras in ("both", "forward"):
            out_f10 = out_dir / ("forward_10hz.mp4" if has_split_rates else "forward.mp4")
            dt_f = _run_anim_mp4_pass("forward", cam_fwd, False, idx_10, 10.0 if has_split_rates else args.mp4_fps, out_f10)
            video_outputs["forward_10hz" if has_split_rates else "forward"] = str(out_f10)
            if idx_4:
                out_f4 = out_dir / "forward_4hz.mp4"
                dt_f += _run_anim_mp4_pass("forward", cam_fwd, False, idx_4, 4.0, out_f4)
                video_outputs["forward_4hz"] = str(out_f4)
            per_f = dt_f / max(1, n_shard)
            fwd_times = [per_f] * n_shard
        if args.cameras in ("both", "nadir"):
            out_n10 = out_dir / ("nadir_10hz.mp4" if has_split_rates else "nadir.mp4")
            dt_n = _run_anim_mp4_pass("nadir", cam_nad, True, idx_10, 10.0 if has_split_rates else args.mp4_fps, out_n10)
            video_outputs["nadir_10hz" if has_split_rates else "nadir"] = str(out_n10)
            if idx_4:
                out_n4 = out_dir / "nadir_4hz.mp4"
                dt_n += _run_anim_mp4_pass("nadir", cam_nad, True, idx_4, 4.0, out_n4)
                video_outputs["nadir_4hz"] = str(out_n4)
            per_n = dt_n / max(1, n_shard)
            nad_times = [per_n] * n_shard
    else:
        if args.cameras in ("both", "forward"):
            _run_camera_pass("forward", cam_fwd, False, fwd_times)
        if args.cameras in ("both", "nadir"):
            _run_camera_pass("nadir", cam_nad, True, nad_times)

    frame_times = []
    for li in range(n_shard):
        dt_tot = fwd_times[li] + nad_times[li]
        shard_records[li]["wall_s_frame"] = round(dt_tot, 4)
        frame_times.append(dt_tot)

    wall_s_render_total = round(time.time() - t_render0, 3)
    st_f = (sum(fwd_times[2:]) / len(fwd_times[2:])) if (args.cameras in ("both", "forward") and n_shard > 3) else (sum(fwd_times) / max(1, n_shard))
    st_n = (sum(nad_times[2:]) / len(nad_times[2:])) if (args.cameras in ("both", "nadir") and n_shard > 3) else (sum(nad_times) / max(1, n_shard))
    wall_s_steady = round(st_f + st_n, 4)

    manifest_name = f"manifest_shard_{s0:04d}_{s1:04d}.json" if (s0 != 0 or s1 != len(sel_idxs_all)) else "render_manifest.json"
    (out_dir / manifest_name).write_text(json.dumps({
        "site_id": args.site,
        "weather": args.weather,
        "bundle_style": args.bundle_style,
        "width": args.width,
        "height": args.height,
        "samples": args.samples,
        "cameras": args.cameras,
        "coordinate_convention": {
            "world": "local_ENU_aligned_to_AB_right_handed_Z_up",
            "c2w_blender": "OpenGL_Blender_camera_X_right_Y_up_minusZ_forward",
            "c2w_opencv": "OpenCV_camera_X_right_Y_down_plusZ_forward",
        },
        "render_engine": render_info["engine"],
        "device": render_info["device"],
        "video_outputs": video_outputs,
        "render_meta": {
            **render_info,
            "wall_s_scene_build": wall_s_scene_build,
            "wall_s_render_total": wall_s_render_total,
            "wall_s_per_dual_frame": round(wall_s_render_total / max(1, len(shard_records)), 4),
            "wall_s_per_dual_frame_steady": wall_s_steady,
            "frame_start": s0,
            "frame_end": s1,
        },
        "records": shard_records,
    }))
    print(f"WM_SHARD_DONE: {len(shard_records)} frames in {wall_s_render_total:.2f}s (steady={wall_s_steady:.3f}s/dual) -> {out_dir / manifest_name}", flush=True)


if __name__ == "__main__":
    main()
