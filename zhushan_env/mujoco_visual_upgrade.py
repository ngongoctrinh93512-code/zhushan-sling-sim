"""
Real-time MuJoCo v2.3 Visual Upgrade (photoreal_visuals=True).

Post-processes the generated MJCF XML WITHOUT touching v5_irl/ or any physics properties:
  - Replaces cartoon bright-green ellipsoid canopy geoms (contype=0 conaffinity=0) with
    lightweight Blender-exported realistic Mao-bamboo clump meshes scaled to exact Meta 1m CHM heights;
  - Mutes specular plastic sheen into authentic subtropical Sichuan emerald/olive matte foliage;
  - Adds natural aerial haze, realistic skybox, and dual warm-sun + cool-sky fill lighting.

Zero physics impact: mass, inertia, joints, actuators, terrain heightfield, and contact geoms are untouched.
"""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

MESH_DIR = Path(__file__).resolve().parent / "assets" / "meshes"
_CLUMP_OBJ_NAMES = ("bamboo_clump_0.obj", "bamboo_clump_1.obj")


def has_bamboo_meshes() -> bool:
    return all((MESH_DIR / nm).exists() for nm in _CLUMP_OBJ_NAMES)


def _quat_from_z_yaw(yaw_rad: float) -> str:
    return f"{math.cos(0.5 * yaw_rad):.5f} 0 0 {math.sin(0.5 * yaw_rad):.5f}"


def upgrade_mjcf_visuals(xml_path: str | Path) -> Dict[str, int]:
    """Rewrite purely visual attributes in an MJCF XML file in-place. Returns stats dict."""
    p = Path(xml_path)
    tree = ET.parse(p)
    root = tree.getroot()

    stats = {"replaced_ellipsoids": 0, "removed_poles": 0, "updated_lights": 0, "used_meshes": 0}
    meshes_ok = has_bamboo_meshes()

    # 1. Atmospheric haze, soft skybox, and shadows
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    map_el = visual.find("map")
    if map_el is None:
        map_el = ET.SubElement(visual, "map")
    map_el.set("fogstart", "2.2")   # scaled by statistic.extent (~60-120 m -> crisp near, hazy horizon)
    map_el.set("fogend", "8.5")
    map_el.set("znear", "0.001")
    map_el.set("zfar", "60.0")
    rgba_el = visual.find("rgba")
    if rgba_el is None:
        rgba_el = ET.SubElement(visual, "rgba")
    rgba_el.set("haze", "0.62 0.72 0.82 1")
    hl_el = visual.find("headlight")
    if hl_el is None:
        hl_el = ET.SubElement(visual, "headlight")
    hl_el.set("ambient", "0.30 0.34 0.36")
    hl_el.set("diffuse", "0.32 0.34 0.32")
    hl_el.set("specular", "0.05 0.05 0.05")
    qual_el = visual.find("quality")
    if qual_el is None:
        qual_el = ET.SubElement(visual, "quality")
    qual_el.set("shadowsize", "4096")

    # 2. Asset: natural Sichuan skybox + muted matte foliage materials + mesh templates
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")

    for tex in asset.findall("texture"):
        if tex.get("type") == "skybox":
            tex.set("rgb1", "0.42 0.62 0.84")
            tex.set("rgb2", "0.78 0.84 0.90")
            tex.set("builtin", "gradient")

    # Muted authentic Sichuan bamboo / forest materials
    foliage_mats = [
        ("mj_bam_emerald", "0.14 0.27 0.08 1", "0.04", "0.08"),
        ("mj_bam_olive", "0.20 0.31 0.10 1", "0.05", "0.10"),
        ("mj_bam_deep", "0.10 0.21 0.06 1", "0.03", "0.06"),
    ]
    existing_mats = {m.get("name"): m for m in asset.findall("material")}
    for mname, rgba, spec, shin in foliage_mats:
        if mname in existing_mats:
            m = existing_mats[mname]
        else:
            m = ET.SubElement(asset, "material", {"name": mname})
        m.set("rgba", rgba)
        m.set("specular", spec)
        m.set("shininess", shin)
        m.set("reflectance", "0.0")

    # Tone down terrain plastic shine & orange sling rope brightness
    if "terrain_mat" in existing_mats:
        tm = existing_mats["terrain_mat"]
        tm.set("specular", "0.02")
        tm.set("shininess", "0.05")
        tm.set("reflectance", "0.0")
    if "sling_rope_mat" in existing_mats:
        existing_mats["sling_rope_mat"].set("rgba", "0.84 0.78 0.56 1.0")
    if "bamboo_culm_mat" in existing_mats:
        existing_mats["bamboo_culm_mat"].set("rgba", "0.34 0.42 0.16 1.0")
        existing_mats["bamboo_culm_mat"].set("specular", "0.08")

    worldbody = root.find("worldbody")
    if worldbody is None:
        tree.write(p, encoding="utf-8")
        return stats

    # 3. Natural warm sun + cool sky fill lights
    for lt in worldbody.findall("light"):
        lt_name = (lt.get("name") or "").lower()
        if "sun" in lt_name or lt.get("directional") == "true":
            lt.set("diffuse", "0.92 0.89 0.82")
            lt.set("ambient", "0.18 0.22 0.26")
            lt.set("specular", "0.12 0.12 0.10")
            lt.set("dir", "-0.45 -0.35 -0.82")
            stats["updated_lights"] += 1

    # 4. Replace cartoon ellipsoid canopy geoms with realistic bamboo clump meshes!
    if meshes_ok:
        # Group canopy ellipsoids by cluster prefix & keep track of culm positions so we drop cartoon sticks too
        geoms = list(worldbody.findall("geom"))
        ellipsoid_items: List[Tuple[ET.Element, Tuple[float, float, float], float, float]] = []
        pole_elems: List[ET.Element] = []

        for g in geoms:
            gname = (g.get("name") or "")
            gtype = (g.get("type") or "")
            contype = g.get("contype", "1")
            conaff = g.get("conaffinity", "1")
            if contype != "0" or conaff != "0":
                continue  # strictly skip ALL collision geoms!
            if gname.startswith(("chm_", "bam_", "veg_", "tree_", "canopy_", "clump_")):
                if gtype == "ellipsoid" or gtype == "sphere":
                    pos_vals = [float(v) for v in (g.get("pos") or "0 0 0").split()]
                    sz_vals = [float(v) for v in (g.get("size") or "1 1 1").split()]
                    r_xy = float(max(sz_vals[0], sz_vals[1] if len(sz_vals) > 1 else sz_vals[0]))
                    r_z = float(sz_vals[2] if len(sz_vals) > 2 else sz_vals[0])
                    if len(pos_vals) == 3:
                        ellipsoid_items.append((g, (pos_vals[0], pos_vals[1], pos_vals[2]), r_xy, r_z))
                elif gtype in ("capsule", "cylinder"):
                    pole_elems.append(g)

        # Estimate ground base below each canopy ellipsoid using matching pole bottom or pos_z - 2.4*r_z
        pole_tops: List[Tuple[float, float, float]] = []
        for pg in pole_elems:
            ft = pg.get("fromto")
            if ft:
                vs = [float(v) for v in ft.split()]
                if len(vs) == 6:
                    pole_tops.append((0.5 * (vs[0] + vs[3]), 0.5 * (vs[1] + vs[4]), min(vs[2], vs[5])))

        # Register 20 discrete height-bucketed mesh assets (fast GPU/OSMesa instancing, zero bloat!)
        scale_buckets = [round(h, 1) for h in np.linspace(4.0, 20.0, 17)]
        mesh_map: Dict[Tuple[int, float], str] = {}
        for vi, obj_nm in enumerate(_CLUMP_OBJ_NAMES):
            obj_path = str((MESH_DIR / obj_nm).resolve())
            for hb in scale_buckets:
                mname = f"mj_bam_v{vi}_h{int(round(hb*10))}"
                xy_s = hb * 0.92
                ET.SubElement(asset, "mesh", {
                    "name": mname,
                    "file": obj_path,
                    "scale": f"{xy_s:.3f} {xy_s:.3f} {hb:.3f}",
                })
                mesh_map[(vi, hb)] = mname

        for idx, (g, (px, py, pz), r_xy, r_z) in enumerate(ellipsoid_items):
            # Find nearest culm base if available to seat mesh cleanly on terrain!
            base_z = pz - max(r_z * 2.4, 4.0)
            best_d2 = 9.0
            for tx, ty, tz in pole_tops:
                d2 = (tx - px) ** 2 + (ty - py) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    base_z = tz - 0.15
            est_h = float(np.clip((pz + r_z) - base_z, 4.0, 20.0))
            hb = min(scale_buckets, key=lambda b: abs(b - est_h))
            vi = idx % 2
            m_idx = idx % 3
            yaw = ((idx * 137.508) % 360.0) * math.pi / 180.0
            g.set("type", "mesh")
            g.set("mesh", mesh_map[(vi, hb)])
            g.set("material", foliage_mats[m_idx][0])
            g.set("pos", f"{px:.3f} {py:.3f} {base_z:.3f}")
            g.set("quat", _quat_from_z_yaw(yaw))
            # Clear ellipsoid-specific and conflicting orientation attributes
            for attr in ("size", "rgba", "fromto", "euler", "axisangle", "xyaxes", "zaxis"):
                if attr in g.attrib:
                    del g.attrib[attr]
            stats["replaced_ellipsoids"] += 1

        for pg in pole_elems:
            # Only remove cartoon yellow culm sticks if we actually replaced ellipsoids
            if stats["replaced_ellipsoids"] > 0:
                worldbody.remove(pg)
                stats["removed_poles"] += 1
        stats["used_meshes"] = 1 if stats["replaced_ellipsoids"] > 0 else 0

    tree.write(p, encoding="utf-8")
    return stats
