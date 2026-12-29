"""Mesh conversion and asset generation for DJI Agras T100 airframe and bamboo bundle."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import trimesh

logger = logging.getLogger(__name__)

DEFAULT_T100_GLB = Path(
    "/data/bamboo_econ_20261103/haotian_site/public/models/refined/T100_airframe.glb"
)
DEFAULT_MOSO_GLB = Path(
    "/data/bamboo_econ_20261103/haotian_site/public/models/refined/living_moso.glb"
)
UAV_ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets" / "uav"


def _area_weighted_centroid(mesh: trimesh.Trimesh) -> np.ndarray:
    """Compute area-weighted surface centroid (robust for non-watertight CAD meshes)."""
    areas = np.maximum(mesh.area_faces, 1e-12)
    return np.average(mesh.triangles_center, axis=0, weights=areas)


def _clean_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Merge duplicate vertices and drop degenerate/duplicate faces without networkx."""
    cleaned = mesh.copy()
    cleaned.merge_vertices(merge_tex=False, merge_norm=False)
    cleaned.update_faces(cleaned.nondegenerate_faces())
    cleaned.update_faces(cleaned.unique_faces())
    cleaned.remove_unreferenced_vertices()
    return cleaned


def quadric_vertex_clustering(
    mesh: trimesh.Trimesh,
    max_faces: int = 19000,
    min_voxel_m: float = 0.005,
    max_voxel_m: float = 0.08,
) -> trimesh.Trimesh:
    """Decimate a triangle mesh below `max_faces` using Garland-Heckbert quadric clustering.

    Pure NumPy implementation that avoids external C++/networkx dependencies while
    preserving sharp corners, planar features, and original triangle winding.
    """
    if len(mesh.faces) <= max_faces:
        return mesh.copy()

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)

    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    double_area = np.linalg.norm(cross, axis=1)
    valid_f = double_area > 1e-12
    faces_v = faces[valid_f]
    normals_orig = np.zeros_like(cross)
    normals_orig[valid_f] = cross[valid_f] / double_area[valid_f, None]
    weights = 0.5 * double_area[valid_f]
    d = -np.einsum("ij,ij->i", normals_orig[valid_f], verts[faces_v[:, 0]])

    A_f = weights[:, None, None] * (
        normals_orig[valid_f, :, None] * normals_orig[valid_f, None, :]
    )
    b_f = (weights * d)[:, None] * normals_orig[valid_f]

    n_verts = len(verts)
    A_v = np.zeros((n_verts, 3, 3), dtype=np.float64)
    b_v = np.zeros((n_verts, 3), dtype=np.float64)
    w_v = np.zeros(n_verts, dtype=np.float64)

    for col in range(3):
        idx = faces_v[:, col]
        np.add.at(A_v, idx, A_f)
        np.add.at(b_v, idx, b_f)
        np.add.at(w_v, idx, weights)

    def _cluster_at_voxel(voxel: float) -> trimesh.Trimesh:
        grid = np.floor(verts / voxel).astype(np.int64)
        _, inv, counts = np.unique(grid, axis=0, return_inverse=True, return_counts=True)
        n_c = len(counts)

        v_mean = np.zeros((n_c, 3), dtype=np.float64)
        np.add.at(v_mean, inv, verts)
        v_mean /= counts[:, None]

        A_c = np.zeros((n_c, 3, 3), dtype=np.float64)
        b_c = np.zeros((n_c, 3), dtype=np.float64)
        w_c = np.zeros(n_c, dtype=np.float64)
        np.add.at(A_c, inv, A_v)
        np.add.at(b_c, inv, b_v)
        np.add.at(w_c, inv, w_v)

        reg = np.maximum(w_c * 1e-3, 1e-8)[:, None, None] * np.eye(3)[None, :, :]
        rhs = -b_c + np.maximum(w_c * 1e-3, 1e-8)[:, None] * v_mean
        new_verts = np.linalg.solve(A_c + reg, rhs[:, :, None])[:, :, 0]

        drift = np.linalg.norm(new_verts - v_mean, axis=1)
        bad = (~np.isfinite(drift)) | (drift > 1.25 * voxel)
        new_verts[bad] = v_mean[bad]

        new_faces = inv[faces]
        nondeg = (
            (new_faces[:, 0] != new_faces[:, 1])
            & (new_faces[:, 1] != new_faces[:, 2])
            & (new_faces[:, 2] != new_faces[:, 0])
        )
        new_faces = new_faces[nondeg]
        kept_orig_normals = normals_orig[nondeg]
        if len(new_faces) == 0:
            return trimesh.Trimesh(vertices=new_verts, faces=new_faces, process=False)

        # Preserve original winding direction for each clustered triangle
        nv0 = new_verts[new_faces[:, 0]]
        nv1 = new_verts[new_faces[:, 1]]
        nv2 = new_verts[new_faces[:, 2]]
        ncross = np.cross(nv1 - nv0, nv2 - nv0)
        ndot = np.einsum("ij,ij->i", ncross, kept_orig_normals)
        flip = ndot < 0.0
        if np.any(flip):
            new_faces[flip, 1], new_faces[flip, 2] = new_faces[flip, 2], new_faces[flip, 1]

        sorted_f = np.sort(new_faces, axis=1)
        _, uniq_idx = np.unique(sorted_f, axis=0, return_index=True)
        new_faces = new_faces[np.sort(uniq_idx)]
        out = trimesh.Trimesh(vertices=new_verts, faces=new_faces, process=False)
        out.update_faces(out.nondegenerate_faces())
        out.remove_unreferenced_vertices()
        return out

    lo, hi = min_voxel_m, max_voxel_m
    best = _cluster_at_voxel(hi)
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        cand = _cluster_at_voxel(mid)
        if 500 < len(cand.faces) <= max_faces:
            best = cand
            hi = mid
        else:
            lo = mid
        if hi - lo < 1e-4:
            break
    return best


def build_procedural_t100_fallback(
    target_span_m: float = 2.60,
    target_height_m: float = 0.85,
) -> trimesh.Trimesh:
    """Create a clean procedural DJI Agras T100 airframe mesh (+X nose, +Z up)."""
    parts = []
    fuselage = trimesh.creation.box(extents=[0.76, 0.52, 0.34])
    fuselage.apply_translation([0.0, 0.0, 0.02])
    parts.append(fuselage)

    nose_pod = trimesh.creation.box(extents=[0.18, 0.22, 0.14])
    nose_pod.apply_translation([0.42, 0.0, 0.02])
    parts.append(nose_pod)

    battery = trimesh.creation.box(extents=[0.30, 0.28, 0.22])
    battery.apply_translation([-0.10, 0.0, 0.24])
    parts.append(battery)

    arm_offset = target_span_m * 0.26
    arm_len = arm_offset * 2.0 * np.sqrt(2.0) * 0.5
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            ang = np.arctan2(sy, sx)
            arm = trimesh.creation.cylinder(radius=0.032, height=arm_len, sections=10)
            rot_y = trimesh.transformations.rotation_matrix(np.pi / 2.0, [0, 1, 0])
            rot_z = trimesh.transformations.rotation_matrix(ang, [0, 0, 1])
            arm.apply_transform(rot_z @ rot_y)
            arm.apply_translation([sx * arm_offset * 0.5, sy * arm_offset * 0.5, 0.08])
            parts.append(arm)

            pod = trimesh.creation.cylinder(radius=0.075, height=0.22, sections=12)
            pod.apply_translation([sx * arm_offset, sy * arm_offset, 0.11])
            parts.append(pod)

            hub = trimesh.creation.cylinder(radius=0.62, height=0.015, sections=20)
            hub.apply_translation([sx * arm_offset, sy * arm_offset, 0.22])
            parts.append(hub)

    z_skid = -target_height_m * 0.48
    for sy in (-1.0, 1.0):
        skid = trimesh.creation.cylinder(radius=0.024, height=0.72, sections=10)
        skid.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2.0, [0, 1, 0]))
        skid.apply_translation([0.0, sy * 0.37, z_skid])
        parts.append(skid)
        for sx in (-0.24, 0.24):
            strut = trimesh.creation.cylinder(radius=0.018, height=0.40, sections=8)
            strut.apply_translation([sx, sy * 0.33, z_skid + 0.20])
            parts.append(strut)

    combined = trimesh.util.concatenate(parts)
    ext = combined.extents
    combined.apply_scale([target_span_m / ext[0], target_span_m / ext[1], target_height_m / ext[2]])
    c = _area_weighted_centroid(combined)
    combined.apply_translation(-c)
    return _clean_mesh(combined)


def convert_t100_airframe(
    glb_path: str | Path = DEFAULT_T100_GLB,
    out_obj_path: str | Path = UAV_ASSETS_DIR / "t100_airframe.obj",
    target_span_m: float = 2.60,
    target_height_m: float = 0.85,
    max_faces: int = 19500,
) -> Dict[str, Any]:
    """Convert T100_airframe.glb to a clean MuJoCo-ready OBJ (+X nose, +Z up, CoM origin)."""
    glb_path = Path(glb_path)
    out_obj_path = Path(out_obj_path)
    out_obj_path.parent.mkdir(parents=True, exist_ok=True)

    used_fallback = False
    try:
        loaded = trimesh.load(str(glb_path))
        mesh = loaded.to_geometry() if isinstance(loaded, trimesh.Scene) else loaded.copy()

        # Right-handed rotation from glTF (nose=-Z, left=-X, up=+Y) -> MuJoCo (+X nose, +Y left, +Z up)
        rot_4x4 = np.array(
            [
                [0.0, 0.0, -1.0, 0.0],
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        mesh.apply_transform(rot_4x4)

        extents = mesh.extents
        horiz_span = max(float(extents[0]), float(extents[1]))
        scale_xy = target_span_m / max(horiz_span, 1e-6)
        scale_z = target_height_m / max(float(extents[2]), 1e-6)
        mesh.apply_scale([scale_xy, scale_xy, scale_z])

        com = _area_weighted_centroid(mesh)
        mesh.apply_translation(-com)
        mesh = _clean_mesh(mesh)

        if len(mesh.faces) > max_faces:
            logger.info("Decimating T100 mesh from %d faces to <= %d", len(mesh.faces), max_faces)
            mesh = quadric_vertex_clustering(mesh, max_faces=max_faces)
            mesh = _clean_mesh(mesh)

        # Re-center CoM precisely after decimation
        com2 = _area_weighted_centroid(mesh)
        mesh.apply_translation(-com2)

        if len(mesh.faces) > max_faces or len(mesh.faces) < 200:
            raise RuntimeError(
                f"Simplified mesh face count out of bounds: {len(mesh.faces)}"
            )
    except Exception as exc:
        logger.warning("Falling back to procedural T100 mesh due to: %s", exc)
        mesh = build_procedural_t100_fallback(target_span_m, target_height_m)
        used_fallback = True

    mesh.export(str(out_obj_path), file_type="obj")
    final_com = _area_weighted_centroid(mesh)
    return {
        "out_obj_path": str(out_obj_path),
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "bounds": mesh.bounds.tolist(),
        "extents": mesh.extents.tolist(),
        "center_of_mass": final_com.tolist(),
        "used_fallback": used_fallback,
    }


def generate_bamboo_bundle_obj(
    out_obj_path: str | Path = UAV_ASSETS_DIR / "bamboo_bundle.obj",
    length_m: float = 4.5,
    bundle_radius_m: float = 0.26,
    moso_glb_path: Optional[str | Path] = DEFAULT_MOSO_GLB,
) -> Dict[str, Any]:
    """Generate a 4.5 m bundled Moso bamboo culms OBJ aligned along +X and centered at [0,0,0]."""
    out_obj_path = Path(out_obj_path)
    out_obj_path.parent.mkdir(parents=True, exist_ok=True)

    culm_r = 0.056
    if moso_glb_path is not None and Path(moso_glb_path).exists():
        try:
            ms = trimesh.load(str(moso_glb_path))
            for k, g in ms.geometry.items():
                if "culm" in k.lower():
                    ext = sorted(g.extents)
                    culm_r = float(np.clip(0.5 * ext[0], 0.045, 0.068))
                    break
        except Exception:
            pass

    ring1_r = culm_r * 2.02
    ring2_r = culm_r * 3.55
    centers_yz = [(0.0, 0.0)]
    for k in range(6):
        ang = np.deg2rad(30.0 + 60.0 * k)
        centers_yz.append((ring1_r * np.cos(ang), ring1_r * np.sin(ang)))
    for k in range(5):
        ang = np.deg2rad(15.0 + 72.0 * k)
        centers_yz.append((ring2_r * np.cos(ang), ring2_r * np.sin(ang)))

    max_center_r = max(np.hypot(y, z) for y, z in centers_yz)
    scale_yz = (bundle_radius_m - culm_r) / max(max_center_r, 1e-6)
    centers_yz = [(y * scale_yz, z * scale_yz) for y, z in centers_yz]

    parts = []
    rot_to_x = trimesh.transformations.rotation_matrix(np.pi / 2.0, [0, 1, 0])
    node_xs = np.linspace(-0.42 * length_m, 0.42 * length_m, 9)

    for idx, (cy, cz) in enumerate(centers_yz):
        l_i = length_m - 0.06 * (idx % 3)
        culm = trimesh.creation.cylinder(radius=culm_r, height=l_i, sections=10)
        culm.apply_transform(rot_to_x)
        culm.apply_translation([0.0, cy, cz])
        parts.append(culm)

        for nx in node_xs[::2] if idx >= 7 else node_xs[1::2]:
            ring = trimesh.creation.cylinder(radius=culm_r * 1.07, height=0.025, sections=10)
            ring.apply_transform(rot_to_x)
            ring.apply_translation([float(nx), cy, cz])
            parts.append(ring)

    for sx in (-0.30 * length_m, 0.0, 0.30 * length_m):
        strap = trimesh.creation.cylinder(
            radius=bundle_radius_m * 0.99, height=0.075, sections=18
        )
        strap.apply_transform(rot_to_x)
        strap.apply_translation([float(sx), 0.0, 0.0])
        parts.append(strap)

    bundle = trimesh.util.concatenate(parts)
    bundle = _clean_mesh(bundle)
    bundle.apply_translation(-bundle.bounds.mean(axis=0))
    bundle.export(str(out_obj_path), file_type="obj")

    return {
        "out_obj_path": str(out_obj_path),
        "vertices": int(len(bundle.vertices)),
        "faces": int(len(bundle.faces)),
        "bounds": bundle.bounds.tolist(),
        "extents": bundle.extents.tolist(),
    }


def ensure_uav_assets(force: bool = False) -> Dict[str, Any]:
    """Ensure t100_airframe.obj and bamboo_bundle.obj exist in assets/uav."""
    t100_obj = UAV_ASSETS_DIR / "t100_airframe.obj"
    bundle_obj = UAV_ASSETS_DIR / "bamboo_bundle.obj"

    if force or not t100_obj.exists():
        t100_info = convert_t100_airframe(out_obj_path=t100_obj)
    else:
        m = trimesh.load(str(t100_obj), force="mesh")
        t100_info = {
            "out_obj_path": str(t100_obj),
            "vertices": int(len(m.vertices)),
            "faces": int(len(m.faces)),
            "bounds": m.bounds.tolist(),
            "extents": m.extents.tolist(),
            "used_fallback": False,
        }

    if force or not bundle_obj.exists():
        bundle_info = generate_bamboo_bundle_obj(out_obj_path=bundle_obj)
    else:
        m = trimesh.load(str(bundle_obj), force="mesh")
        bundle_info = {
            "out_obj_path": str(bundle_obj),
            "vertices": int(len(m.vertices)),
            "faces": int(len(m.faces)),
            "bounds": m.bounds.tolist(),
            "extents": m.extents.tolist(),
        }

    return {"t100": t100_info, "bamboo_bundle": bundle_info}


if __name__ == "__main__":
    import json

    logging.basicConfig(level=logging.INFO)
    res = ensure_uav_assets(force=True)
    print(json.dumps(res, indent=2))
