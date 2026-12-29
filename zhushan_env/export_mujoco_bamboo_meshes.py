#!/usr/bin/env python3
"""
Export 2 lightweight realistic unit-height (1.0 m) bamboo clump .obj meshes
for real-time MuJoCo 3.x rendering (zhushan_env v2.3 photoreal_visuals=True).

Usage:
  /data/tools/blender/blender -b --python export_mujoco_bamboo_meshes.py -- --out-dir /data/bamboo_mujoco_sim/zhushan_env/assets/meshes
"""
from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

import bmesh
import bpy
import mathutils


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    return ap.parse_args(argv)


def build_lowpoly_bamboo_clump(variant_idx: int, out_obj: Path):
    """Build <= 350-face realistic arched multi-culm bamboo clump centered at (0,0,0), height ~1.0 m."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    rng = random.Random(2026 + variant_idx * 131)
    bm = bmesh.new()

    n_culms = 5
    for c in range(n_culms):
        ang = 2.0 * math.pi * c / n_culms + rng.uniform(-0.32, 0.32)
        base_r = rng.uniform(0.03, 0.11)
        bx, by = base_r * math.cos(ang), base_r * math.sin(ang)
        h_culm = rng.uniform(0.86, 1.02)
        bend = rng.uniform(0.14, 0.28)

        # 3-segment slim tapered culm (triangle prism = minimal faces!)
        n_seg = 3
        sides = 3
        pts = [
            mathutils.Vector((bx + bend * (s / n_seg) ** 2.0 * math.cos(ang),
                              by + bend * (s / n_seg) ** 2.0 * math.sin(ang),
                              (s / n_seg) * h_culm))
            for s in range(n_seg + 1)
        ]
        rings = []
        for s, p in enumerate(pts):
            t = s / float(n_seg)
            r = 0.015 * (1.0 - 0.60 * t)
            rings.append([bm.verts.new((p.x + r * math.cos(2 * math.pi * k / sides),
                                        p.y + r * math.sin(2 * math.pi * k / sides), p.z))
                          for k in range(sides)])
        for s in range(n_seg):
            for k in range(sides):
                k2 = (k + 1) % sides
                bm.faces.new((rings[s][k], rings[s][k2], rings[s + 1][k2], rings[s + 1][k]))

        # Broad feathery diamond leaf cards along upper 55% of culm (gives rich silhouette from aerial & FPV views)
        for lt in (0.48, 0.66, 0.82, 0.96):
            idx = min(n_seg - 1, int(lt * n_seg))
            frac = lt * n_seg - idx
            origin = pts[idx].lerp(pts[idx + 1], frac)
            for sp in range(3):
                s_ang = ang + rng.uniform(-2.6, 2.6) + sp * 2.09
                dx, dy = math.cos(s_ang), math.sin(s_ang)
                px, py = -dy, dx
                slen = rng.uniform(0.18, 0.30)
                swid = slen * rng.uniform(0.32, 0.48)
                droop = rng.uniform(-0.10, 0.05)
                v0 = bm.verts.new(origin)
                v1 = bm.verts.new(origin + mathutils.Vector((dx * slen * 0.45 + px * swid, dy * slen * 0.45 + py * swid, droop * 0.25 + 0.02)))
                v2 = bm.verts.new(origin + mathutils.Vector((dx * slen, dy * slen, droop)))
                v3 = bm.verts.new(origin + mathutils.Vector((dx * slen * 0.45 - px * swid, dy * slen * 0.45 - py * swid, droop * 0.25 + 0.02)))
                bm.faces.new((v0, v1, v2, v3))

    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    n_faces = len(bm.faces)
    mesh = bpy.data.meshes.new(f"BambooClump_{variant_idx}")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(f"BambooClump_{variant_idx}", mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)

    # Export Y-up/Z-up preserving Blender Z-up for MuJoCo!
    bpy.ops.wm.obj_export(
        filepath=str(out_obj),
        export_selected_objects=True,
        export_materials=False,
        export_normals=True,
        export_uv=False,
        forward_axis="Y",
        up_axis="Z",
    )
    print(f"EXPORTED {out_obj} faces={n_faces}", flush=True)


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    build_lowpoly_bamboo_clump(0, out_dir / "bamboo_clump_0.obj")
    build_lowpoly_bamboo_clump(1, out_dir / "bamboo_clump_1.obj")


if __name__ == "__main__":
    main()
