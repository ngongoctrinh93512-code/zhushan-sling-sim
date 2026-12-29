#!/usr/bin/env python3
"""
Photorealistic 3D Bamboo Mountain First-Person View (FPV) Renderer in Blender 4.2 LTS (Headless CPU Cycles).

Inputs (all real, geo-aligned):
  - FABDEM bare-earth terrain (z_grid.npy)
  - Meta 1m High-Resolution Canopy Height Map (chm_grid_1m.npy)
  - Pingshan 10m bamboo forest mask (bamboo_mask_1m.npy)
  - Esri World Imagery z17 true-color aerial texture (texture_esri_z17.png)
  - 500 Hz MuJoCo physics trajectory + swinging slung bamboo bundle (traj_<site>_chm_aware.json)

Usage:
  /data/tools/blender/blender -b --python blender_fpv_bamboo.py -- \
      --site A0048_S0036 --traj /path/to/traj.json --out-dir /path/to/out [--preview-only]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

import bmesh
import bpy
import mathutils
import numpy as np


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="A0048_S0036")
    ap.add_argument("--traj", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--threads", type=int, default=64)
    ap.add_argument("--frame-stride", type=int, default=2)
    ap.add_argument("--preview-only", action="store_true")
    return ap.parse_args(argv)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_pbr_mat(name: str, color, roughness=0.78, subsurface=0.0, metallic=0.0, spec=0.14):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = spec
    if subsurface > 0.0 and "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = subsurface
    return mat


def build_terrain_mesh(scene_dir: Path, meta: dict):
    z_grid = np.load(scene_dir / "z_grid.npy").astype(np.float64)
    x_min, x_max = float(meta["x_min"]), float(meta["x_max"])
    y_min, y_max = float(meta["y_min"]), float(meta["y_max"])
    ny, nx = z_grid.shape

    # Upsample 2x for smoother mountain slopes using bilinear interpolation
    ny2, nx2 = (ny - 1) * 2 + 1, (nx - 1) * 2 + 1
    xs_o = np.linspace(x_min, x_max, nx)
    ys_o = np.linspace(y_min, y_max, ny)
    xs = np.linspace(x_min, x_max, nx2)
    ys = np.linspace(y_min, y_max, ny2)

    # Fast separable bilinear upsampling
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
            # Blender image UV v=0 is bottom (-Y), v=1 is top (+Y); our texture row0=+Y matches directly!
            uvs = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
            for loop, uv in zip(f.loops, uvs):
                loop[uv_layer].uv = uv

    mesh = bpy.data.meshes.new("TerrainMesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("ZhushanTerrain", mesh)
    bpy.context.collection.objects.link(obj)

    # Terrain material with Esri z17 true-color aerial texture + subtle micro-bump
    mat = bpy.data.materials.new("TerrainPBR")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = 0.90
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.15

    tex_path = scene_dir / "texture_esri_z17.png"
    if not tex_path.exists():
        tex_path = scene_dir / "texture.png"
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.image = bpy.data.images.load(str(tex_path))
    tex_node.extension = "EXTEND"

    # Slight saturation/richness boost for sunlit subtropical forest floor
    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.inputs["Saturation"].default_value = 1.12
    hsv.inputs["Value"].default_value = 0.88
    nt.links.new(tex_node.outputs["Color"], hsv.inputs["Color"])
    nt.links.new(hsv.outputs["Color"], bsdf.inputs["Base Color"])

    # Fine ground roughness bump
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 0.25
    noise.inputs["Detail"].default_value = 6.0
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.22
    bump.inputs["Distance"].default_value = 0.5
    nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    obj.data.materials.append(mat)
    return obj, z_grid


def create_bamboo_clump_mesh(variant_idx: int, mat_culm, mat_leaf_a, mat_leaf_b):
    """Build a unit-height (1.0m tall) photorealistic arched Mao-bamboo clump mesh (multi-culm + feathery foliage)."""
    rng = random.Random(1000 + variant_idx * 97)
    bm = bmesh.new()

    n_culms = 6
    for c in range(n_culms):
        ang = (2.0 * math.pi * c / n_culms) + rng.uniform(-0.35, 0.35)
        base_r = rng.uniform(0.03, 0.12)
        bx = base_r * math.cos(ang)
        by = base_r * math.sin(ang)
        h_culm = rng.uniform(0.84, 1.04)
        bend = rng.uniform(0.14, 0.30)

        # 6 segments along gently arching culm
        n_seg = 6
        pts = []
        for s in range(n_seg + 1):
            t = s / float(n_seg)
            # Quadratic outward arch typical of tall Phyllostachys edulis (Mao-bamboo)
            arch = bend * (t ** 2.1)
            px = bx + arch * math.cos(ang)
            py = by + arch * math.sin(ang)
            pz = t * h_culm
            pts.append(mathutils.Vector((px, py, pz)))

        # Build slender tapered tube (5 sides for speed)
        sides = 5
        rings = []
        for s, p in enumerate(pts):
            t = s / float(n_seg)
            rad = 0.011 * (1.0 - 0.65 * t)
            ring = []
            for k in range(sides):
                a = 2.0 * math.pi * k / sides
                v = bm.verts.new((p.x + rad * math.cos(a), p.y + rad * math.sin(a), p.z))
                ring.append(v)
            rings.append(ring)
        for s in range(n_seg):
            for k in range(sides):
                k2 = (k + 1) % sides
                f = bm.faces.new((rings[s][k], rings[s][k2], rings[s + 1][k2], rings[s + 1][k]))
                f.material_index = 0
                f.smooth = True

        # Add delicate multi-blade feathery bamboo foliage sprays along upper 55% of culm
        for leaf_t in (0.46, 0.56, 0.65, 0.73, 0.81, 0.88, 0.94, 0.99):
            idx = min(n_seg - 1, int(leaf_t * n_seg))
            frac = leaf_t * n_seg - idx
            origin = pts[idx].lerp(pts[idx + 1], frac)
            # Slender twig + 4 narrow lance-shaped bamboo leaf blades per node
            n_blades = 5 if leaf_t > 0.62 else 3
            for sp in range(n_blades):
                s_ang = ang + rng.uniform(-2.6, 2.6) + sp * 1.25
                s_len = rng.uniform(0.065, 0.135) * (1.15 - 0.30 * abs(leaf_t - 0.80))
                s_wid = s_len * rng.uniform(0.18, 0.28)  # narrow, authentic lance-shaped bamboo leaf!
                droop = -s_len * rng.uniform(0.22, 0.52)
                dx = math.cos(s_ang)
                dy = math.sin(s_ang)
                px_n, py_n = -dy, dx
                twig = origin + mathutils.Vector((dx * 0.03, dy * 0.03, rng.uniform(-0.01, 0.02)))

                v0 = bm.verts.new(twig)
                v1 = bm.verts.new(twig + mathutils.Vector((dx * s_len * 0.42 + px_n * s_wid * 0.5, dy * s_len * 0.42 + py_n * s_wid * 0.5, droop * 0.22 + 0.012)))
                v2 = bm.verts.new(twig + mathutils.Vector((dx * s_len, dy * s_len, droop)))
                v3 = bm.verts.new(twig + mathutils.Vector((dx * s_len * 0.42 - px_n * s_wid * 0.5, dy * s_len * 0.42 - py_n * s_wid * 0.5, droop * 0.22 + 0.012)))
                f = bm.faces.new((v0, v1, v2, v3))
                f.material_index = 1 if (rng.random() < 0.55) else 2
                f.smooth = True

    mesh = bpy.data.meshes.new(f"BambooClumpVar{variant_idx}")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat_culm)
    mesh.materials.append(mat_leaf_a)
    mesh.materials.append(mat_leaf_b)
    return mesh


def create_broadleaf_tree_mesh(variant_idx: int, mat_bark, mat_crown_a, mat_crown_b):
    """Build a unit-height (1.0m tall) mountain broadleaf tree mesh for non-bamboo forest pixels."""
    rng = random.Random(3000 + variant_idx * 53)
    bm = bmesh.new()

    # Tapered trunk up to 0.55
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=6,
        radius1=0.042, radius2=0.018, depth=0.60,
        matrix=mathutils.Matrix.Translation((0.0, 0.0, 0.30)),
    )
    for f in bm.faces:
        f.material_index = 0
        f.smooth = True

    # Irregular multi-lobe broadleaf crown spanning z in [0.42, 1.0]
    lobes = [
        (0.0, 0.0, 0.78, 0.25, 0.22),
        (0.14, 0.09, 0.68, 0.21, 0.17),
        (-0.13, 0.11, 0.66, 0.20, 0.16),
        (0.04, -0.15, 0.64, 0.21, 0.17),
        (-0.08, -0.10, 0.84, 0.18, 0.15),
    ]
    for li, (lx, ly, lz, rxy, rz) in enumerate(lobes):
        ret = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1.0)
        for v in ret["verts"]:
            n_jit = rng.uniform(0.84, 1.16)
            v.co.x = lx + v.co.x * rxy * n_jit
            v.co.y = ly + v.co.y * rxy * n_jit
            v.co.z = lz + v.co.z * rz * n_jit
        for v in ret["verts"]:
            for f in v.link_faces:
                f.material_index = 1 if (li % 2 == 0) else 2
                f.smooth = True

    mesh = bpy.data.meshes.new(f"BroadleafVar{variant_idx}")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat_bark)
    mesh.materials.append(mat_crown_a)
    mesh.materials.append(mat_crown_b)
    return mesh


def populate_meta_chm_forest(scene_dir: Path, meta: dict, z_grid: np.ndarray):
    """Scatter ~3,800 true-height instanced 3D Mao-bamboo clumps & broadleaf trees from Meta 1m CHM."""
    chm_1m = np.load(scene_dir / "chm_grid_1m.npy")
    bam_1m = np.load(scene_dir / "bamboo_mask_1m.npy") if (scene_dir / "bamboo_mask_1m.npy").exists() else np.ones_like(chm_1m, dtype=np.uint8)
    x_min, x_max = float(meta["x_min"]), float(meta["x_max"])
    y_min, y_max = float(meta["y_min"]), float(meta["y_max"])
    dx, dy = float(meta["dx"]), float(meta["dy"])
    nx, ny = int(meta["nx"]), int(meta["ny"])
    ny1, nx1 = chm_1m.shape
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

    # Deep authentic subtropical emerald Mao-bamboo & mountain broadleaf PBR colors
    mat_culm = make_pbr_mat("BambooCulm", (0.14, 0.22, 0.06), roughness=0.65, spec=0.16)
    mat_leaf_1 = make_pbr_mat("BambooLeafLight", (0.055, 0.175, 0.032), roughness=0.78, subsurface=0.12, spec=0.10)
    mat_leaf_2 = make_pbr_mat("BambooLeafDeep", (0.028, 0.115, 0.020), roughness=0.82, subsurface=0.08, spec=0.08)
    mat_leaf_3 = make_pbr_mat("BambooLeafSun", (0.095, 0.225, 0.042), roughness=0.74, subsurface=0.14, spec=0.10)
    mat_bark = make_pbr_mat("TreeBark", (0.10, 0.075, 0.055), roughness=0.92, spec=0.08)
    mat_broad_1 = make_pbr_mat("BroadleafDeep", (0.025, 0.095, 0.025), roughness=0.84, subsurface=0.05, spec=0.08)
    mat_broad_2 = make_pbr_mat("BroadleafOlive", (0.048, 0.130, 0.032), roughness=0.82, subsurface=0.06, spec=0.08)

    bam_meshes = [
        create_bamboo_clump_mesh(0, mat_culm, mat_leaf_1, mat_leaf_2),
        create_bamboo_clump_mesh(1, mat_culm, mat_leaf_3, mat_leaf_1),
        create_bamboo_clump_mesh(2, mat_culm, mat_leaf_2, mat_leaf_3),
    ]
    broad_meshes = [
        create_broadleaf_tree_mesh(0, mat_bark, mat_broad_1, mat_broad_2),
        create_broadleaf_tree_mesh(1, mat_bark, mat_broad_2, mat_broad_1),
    ]

    forest_col = bpy.data.collections.new("MetaCHMForest")
    bpy.context.scene.collection.children.link(forest_col)

    rng = np.random.default_rng(20261218)
    count = 0

    # Dense near-corridor scattering (4.8m spacing -> lush continuous bamboo canopy under FPV!)
    # Medium mid-ground scattering (8.5m spacing)
    # Far background ridge scattering (15m spacing)
    zones = [
        (-85.0, dist_ab + 140.0, -90.0, 90.0, 5.2, 2.2),
        (-160.0, min(x_max - 15.0, dist_ab + 210.0), -180.0, 180.0, 10.5, 4.2),
    ]
    placed_xy = []
    for x0, x1, y0, y1, step, jit in zones:
        for gx in np.arange(max(x_min + 8.0, x0), min(x_max - 8.0, x1), step):
            for gy in np.arange(max(y_min + 8.0, y0), min(y_max - 8.0, y1), step):
                # Avoid double-populating inner zone in outer pass
                if step > 8.0 and (-85.0 <= gx <= dist_ab + 140.0) and (-90.0 <= gy <= 90.0):
                    continue
                px = float(gx + rng.uniform(-jit, jit))
                py = float(gy + rng.uniform(-jit, jit))
                if math.hypot(px - pad_a[0], py - pad_a[1]) < 13.5:
                    continue
                if math.hypot(px - pad_b[0], py - pad_b[1]) < 13.5:
                    continue
                ci = int(np.clip(round((px - x_min) / max(x_max - x_min, 1.0) * (nx1 - 1)), 0, nx1 - 1))
                ri = int(np.clip(round((py - y_min) / max(y_max - y_min, 1.0) * (ny1 - 1)), 0, ny1 - 1))
                h_chm = float(chm_1m[ri, ci])
                if h_chm < 2.2:
                    continue
                is_bam = int(bam_1m[ri, ci]) > 0
                zg = z_at(px, py)
                h_use = float(np.clip(h_chm, 3.0, 25.0))
                mesh = bam_meshes[count % len(bam_meshes)] if is_bam else broad_meshes[count % len(broad_meshes)]
                obj = bpy.data.objects.new(f"Tree_{count:04d}", mesh)
                obj.location = (px, py, zg - 0.35)
                xy_scale = h_use * float(rng.uniform(0.75, 1.05))
                obj.scale = (xy_scale, xy_scale, h_use)
                obj.rotation_euler = (float(rng.uniform(-0.04, 0.04)), float(rng.uniform(-0.04, 0.04)), float(rng.uniform(0, 2 * math.pi)))
                forest_col.objects.link(obj)
                count += 1
    print(f"BLENDER_FOREST_INSTANCED: {count} true-height Meta 1m CHM bamboo/tree clumps", flush=True)
    return count


def build_pads_and_payload(meta: dict):
    """Add cleared Pad A / Pad B markers and the animated swinging bamboo bundle + sling cable."""
    mat_pad_a = make_pbr_mat("PadAOrange", (0.85, 0.36, 0.05), roughness=0.7)
    mat_pad_b = make_pbr_mat("PadBTeal", (0.05, 0.62, 0.52), roughness=0.7)
    mat_white = make_pbr_mat("PadRingWhite", (0.92, 0.94, 0.96), roughness=0.6)

    for name, pos, mat in [("PadA", meta["pad_A"], mat_pad_a), ("PadB", meta["pad_B"], mat_pad_b)]:
        bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=4.2, depth=0.18, location=(pos[0], pos[1], pos[2] + 0.08))
        pad = bpy.context.active_object
        pad.name = f"{name}_Marker"
        pad.data.materials.append(mat)
        bpy.ops.mesh.primitive_torus_add(major_radius=4.5, minor_radius=0.18, location=(pos[0], pos[1], pos[2] + 0.16))
        ring = bpy.context.active_object
        ring.name = f"{name}_Ring"
        ring.data.materials.append(mat_white)

    # Slung bamboo bundle (realistic bound cluster of freshly cut green bamboo logs ~2.6m long!)
    mat_cut_bam = make_pbr_mat("CutBambooLogs", (0.28, 0.44, 0.14), roughness=0.58)
    mat_strap = make_pbr_mat("OrangeSlingStrap", (0.95, 0.42, 0.04), roughness=0.55)
    bm = bmesh.new()
    offsets = [(0, 0), (0.14, 0.05), (-0.14, 0.06), (0.07, -0.13), (-0.08, -0.12), (0.0, 0.15), (0.16, -0.08), (-0.16, -0.07)]
    for ox, oy in offsets:
        m_rot = mathutils.Matrix.Rotation(math.pi / 2.0, 4, "Y")
        m_tr = mathutils.Matrix.Translation((0.0, ox, oy))
        ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=0.065, radius2=0.055, depth=2.8, matrix=m_tr @ m_rot)
        for v in ret["verts"]:
            for f in v.link_faces:
                f.material_index = 0
                f.smooth = True
    # Two bright orange cargo straps around bundle so it pops clearly against green bamboo canopy below!
    for sx in (-0.55, 0.55):
        m_rot = mathutils.Matrix.Rotation(math.pi / 2.0, 4, "Y")
        m_tr = mathutils.Matrix.Translation((sx, 0.0, 0.0))
        ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=16, radius1=0.25, radius2=0.25, depth=0.12, matrix=m_tr @ m_rot)
        for v in ret["verts"]:
            for f in v.link_faces:
                f.material_index = 1
                f.smooth = True
    bmesh_mesh = bpy.data.meshes.new("SlungBambooBundleMesh")
    bm.to_mesh(bmesh_mesh)
    bm.free()
    bmesh_mesh.materials.append(mat_cut_bam)
    bmesh_mesh.materials.append(mat_strap)
    bundle_obj = bpy.data.objects.new("SlungBambooBundle", bmesh_mesh)
    bpy.context.collection.objects.link(bundle_obj)

    # Taut steel sling cable connecting UAV belly to bundle
    mat_cable = make_pbr_mat("SteelCable", (0.88, 0.90, 0.94), roughness=0.35, metallic=0.8)
    bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.025, depth=1.0, location=(0, 0, 0))
    cable_obj = bpy.context.active_object
    cable_obj.name = "SlingCable"
    cable_obj.data.materials.append(mat_cable)

    return bundle_obj, cable_obj


def setup_world_and_render(width: int, height: int, samples: int, threads: int):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 1
    scene.cycles.transmission_bounces = 1
    scene.cycles.transparent_max_bounces = 2
    scene.render.threads_mode = "FIXED"
    scene.render.threads = threads
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    # AgX cinematic color management tuned for Nishita physical sun & deep blue sky
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except Exception:
        pass
    scene.view_settings.exposure = -1.05

    # Nishita physical bright morning mountain sky
    world = bpy.data.worlds.new("ZhushanSky")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 0.36
    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "NISHITA"
    sky.sun_disc = True
    sky.sun_size = math.radians(1.0)
    sky.sun_intensity = 1.0
    sky.sun_elevation = math.radians(36.0)
    sky.sun_rotation = math.radians(135.0)
    sky.altitude = 850.0
    sky.air_density = 1.15
    sky.dust_density = 0.65
    sky.ozone_density = 2.4
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Camera: DJI Mavic/T100 wide-angle gimbal camera (18mm on 36mm full frame ≈ 90 deg HFOV)
    cam_data = bpy.data.cameras.new("FPVCam")
    cam_data.lens = 17.5
    cam_data.clip_start = 0.2
    cam_data.clip_end = 2000.0
    cam_obj = bpy.data.objects.new("FPVCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    return cam_obj


def update_frame_pose(cam_obj, bundle_obj, cable_obj, rec: dict):
    uav = mathutils.Vector(rec["uav_pos"])
    load = mathutils.Vector(rec["load_pos"])
    yaw_rad = math.radians(float(rec["cam_yaw_deg"]))
    # Camera mounted 0.9m forward & 0.35m beneath UAV center; pitch -24 deg empty, -31 deg loaded so swinging bundle shows in lower frame!
    fwd = mathutils.Vector((math.cos(yaw_rad), math.sin(yaw_rad), 0.0))
    cam_pos = uav + 0.9 * fwd + mathutils.Vector((0.0, 0.0, -0.35))
    pitch_deg = -31.0 if rec.get("is_loaded", False) else -23.0
    pitch_rad = math.radians(pitch_deg)
    look_dir = mathutils.Vector((
        math.cos(pitch_rad) * math.cos(yaw_rad),
        math.cos(pitch_rad) * math.sin(yaw_rad),
        math.sin(pitch_rad),
    ))
    cam_obj.location = cam_pos
    cam_obj.rotation_euler = look_dir.to_track_quat("-Z", "Y").to_euler()

    # Position slung bamboo bundle (hide below ground when empty? No, show bundle at Pad B when empty, under UAV when loaded!)
    bun = mathutils.Vector(rec["bundle_pos"])
    bundle_obj.location = bun
    bundle_obj.rotation_euler = (0.0, 0.0, yaw_rad + math.pi / 2.0)

    # Stretch steel cable from UAV belly to load_pos
    belly = uav + mathutils.Vector((0.0, 0.0, -0.45))
    vec = load - belly
    L = max(0.2, vec.length)
    cable_obj.location = (belly + load) * 0.5
    cable_obj.scale = (1.0, 1.0, L)
    cable_obj.rotation_euler = vec.to_track_quat("Z", "Y").to_euler()


def main():
    args = parse_args()
    scene_dir = Path("/data/bamboo_mujoco_sim/zhushan_env/scenes_20") / args.site
    meta = json.loads((scene_dir / "scene_meta.json").read_text())
    traj_doc = json.loads(Path(args.traj).read_text())
    traj = traj_doc["trajectory"]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(exist_ok=True)

    clear_scene()
    _terrain, z_grid = build_terrain_mesh(scene_dir, meta)
    populate_meta_chm_forest(scene_dir, meta, z_grid)
    bundle_obj, cable_obj = build_pads_and_payload(meta)
    cam_obj = setup_world_and_render(args.width, args.height, args.samples, args.threads)

    if args.preview_only:
        # Render 3 representative keyframes: outbound over bamboo, hovering over Pad B, loaded return over canopy!
        idxs = [int(len(traj) * 0.18), int(len(traj) * 0.42), int(len(traj) * 0.72)]
        for k, idx in enumerate(idxs):
            rec = traj[min(idx, len(traj) - 1)]
            update_frame_pose(cam_obj, bundle_obj, cable_obj, rec)
            out_p = out_dir / f"preview_{args.site}_{k}_f{idx:04d}.png"
            bpy.context.scene.render.filepath = str(out_p)
            bpy.ops.render.render(write_still=True)
            print(f"PREVIEW_RENDERED: {out_p} (phase={rec['phase']}, t={rec['t_s']}s, chm_clr={rec['canopy_clr_m']}m)", flush=True)
        return

    # Full sequence render
    sel_idxs = list(range(0, len(traj), max(1, args.frame_stride)))
    manifest = []
    for out_i, idx in enumerate(sel_idxs):
        rec = traj[idx]
        update_frame_pose(cam_obj, bundle_obj, cable_obj, rec)
        fp = frames_dir / f"frame_{out_i:04d}.png"
        bpy.context.scene.render.filepath = str(fp)
        bpy.ops.render.render(write_still=True)
        manifest.append({"frame_idx": out_i, "traj_idx": idx, "file": str(fp), "rec": rec})
        if out_i % 20 == 0 or out_i == len(sel_idxs) - 1:
            print(f"BLENDER_FRAME {out_i + 1}/{len(sel_idxs)} (t={rec['t_s']}s, phase={rec['phase']})", flush=True)
    (out_dir / "render_manifest.json").write_text(json.dumps(manifest))
    print(f"BLENDER_SEQUENCE_DONE: {len(sel_idxs)} frames in {frames_dir}", flush=True)


if __name__ == "__main__":
    main()
