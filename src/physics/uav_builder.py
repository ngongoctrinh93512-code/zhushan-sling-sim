"""MJCF world assembler combining terrain, DJI Agras T100 UAV, flexible sling, and bamboo bundle."""
from __future__ import annotations

import copy
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from contracts.schema import MJCF_NAMES, SimConfig
from src.physics.mesh_converter import UAV_ASSETS_DIR, ensure_uav_assets

_PATH_ATTRS = (
    "file",
    "fileright",
    "fileleft",
    "fileup",
    "filedown",
    "filefront",
    "fileback",
)


def _fmt_vec(vals: Iterable[float]) -> str:
    return " ".join(f"{float(v):.6f}" for v in vals)


def _mat_to_mj_quat(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to MuJoCo [w, x, y, z] quaternion."""
    q_xyzw = Rotation.from_matrix(R).as_quat()
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=float)


def _frame_with_neg_z_along(direction: np.ndarray) -> np.ndarray:
    """Construct orthonormal 3x3 frame whose local -Z points along `direction`."""
    u = np.asarray(direction, dtype=float)
    u /= max(float(np.linalg.norm(u)), 1e-12)
    z_ax = -u
    ref = np.array([0.0, 0.0, 1.0]) if abs(z_ax[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x_ax = np.cross(ref, z_ax)
    x_ax /= max(float(np.linalg.norm(x_ax)), 1e-12)
    y_ax = np.cross(z_ax, x_ax)
    return np.column_stack([x_ax, y_ax, z_ax])


def _look_at_xyaxes(cam_pos: Sequence[float], target_pos: Sequence[float]) -> List[float]:
    """Compute MuJoCo camera `xyaxes` looking from `cam_pos` toward `target_pos` (+Z world up)."""
    p_c = np.asarray(cam_pos, dtype=float)
    p_t = np.asarray(target_pos, dtype=float)
    forward = p_t - p_c
    norm_f = float(np.linalg.norm(forward))
    if norm_f < 1e-9:
        return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    forward /= norm_f
    world_up = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(forward, world_up))) > 0.995:
        right = np.array([1.0, 0.0, 0.0])
    else:
        right = np.cross(forward, world_up)
        right /= float(np.linalg.norm(right))
    up = np.cross(right, forward)
    up /= max(float(np.linalg.norm(up)), 1e-12)
    return [
        float(right[0]),
        float(right[1]),
        float(right[2]),
        float(up[0]),
        float(up[1]),
        float(up[2]),
    ]


def _parse_vec3(attr_val: Optional[str]) -> Optional[List[float]]:
    if not attr_val:
        return None
    parts = [float(x) for x in attr_val.strip().split()]
    return parts[:3] if len(parts) >= 3 else None


def _resolve_asset_paths(
    terrain_root: ET.Element, terrain_dir: Path
) -> Tuple[List[ET.Element], List[ET.Element], List[ET.Element], Dict[str, List[float]]]:
    """Extract <asset>, <worldbody> children, and <default> from terrain XML with absolute file paths."""
    compiler = terrain_root.find("compiler")
    asset_dir = terrain_dir
    mesh_dir = terrain_dir
    tex_dir = terrain_dir
    if compiler is not None:
        if compiler.get("assetdir"):
            asset_dir = (terrain_dir / compiler.get("assetdir", "")).resolve()
            mesh_dir = asset_dir
            tex_dir = asset_dir
        if compiler.get("meshdir"):
            mesh_dir = (terrain_dir / compiler.get("meshdir", "")).resolve()
        if compiler.get("texturedir"):
            tex_dir = (terrain_dir / compiler.get("texturedir", "")).resolve()

    assets: List[ET.Element] = []
    asset_el = terrain_root.find("asset")
    if asset_el is not None:
        for child in asset_el:
            c = copy.deepcopy(child)
            base_dir = asset_dir
            if c.tag == "mesh":
                base_dir = mesh_dir
            elif c.tag == "texture":
                base_dir = tex_dir
            for attr in _PATH_ATTRS:
                val = c.get(attr)
                if val:
                    p = Path(val)
                    if not p.is_absolute():
                        c.set(attr, str((base_dir / p).resolve()))
            assets.append(c)

    world_children: List[ET.Element] = []
    sites_found: Dict[str, List[float]] = {}
    wb = terrain_root.find("worldbody")
    if wb is not None:
        for child in wb:
            if child.tag == "camera" and child.get("name") in MJCF_NAMES["cameras"]:
                continue
            if child.tag == "site" and child.get("name") in (
                MJCF_NAMES["site_A"],
                MJCF_NAMES["site_B"],
            ):
                pos = _parse_vec3(child.get("pos"))
                if pos is not None:
                    sites_found[child.get("name", "")] = pos
            world_children.append(copy.deepcopy(child))

    defaults: List[ET.Element] = []
    for child in terrain_root.findall("default"):
        defaults.append(copy.deepcopy(child))

    return assets, world_children, defaults, sites_found


def _query_terrain_height_fn(terrain_root: Optional[ET.Element], assets: List[ET.Element], world_children: List[ET.Element]):
    """Build a fast raycast height query function z_ground(x, y) against terrain geoms."""
    if terrain_root is None:
        return lambda x, y: 0.0

    probe_root = ET.Element("mujoco", {"model": "terrain_probe"})
    probe_asset = ET.SubElement(probe_root, "asset")
    for a in assets:
        probe_asset.append(copy.deepcopy(a))
    probe_wb = ET.SubElement(probe_root, "worldbody")
    for w in world_children:
        probe_wb.append(copy.deepcopy(w))

    try:
        xml_str = ET.tostring(probe_root, encoding="unicode")
        m_probe = mujoco.MjModel.from_xml_string(xml_str)
        d_probe = mujoco.MjData(m_probe)
        mujoco.mj_forward(m_probe, d_probe)

        def _ray_z(x: float, y: float) -> float:
            pnt = np.array([x, y, 5000.0], dtype=np.float64)
            vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            geomid = np.zeros(1, dtype=np.int32)
            dist = mujoco.mj_ray(m_probe, d_probe, pnt, vec, None, 1, -1, geomid)
            if dist >= 0.0:
                return float(5000.0 - dist)
            return 0.0

        return _ray_z
    except Exception:
        return lambda x, y: 0.0


def _compute_folded_sling_waypoints(
    hook_top_world: np.ndarray,
    pad_a: np.ndarray,
    n_seg: int,
    seg_len: float,
    ground_z_fn,
) -> List[np.ndarray]:
    """Plan non-penetrating folded 3D waypoints on pad_A for initial sling resting state."""
    # Evaluate 8 azimuths to fold toward the flattest/lowest ground direction
    best_az = math.pi  # default: rear (-X)
    best_score = float("inf")
    for k in range(8):
        az = k * (2.0 * math.pi / 8.0)
        px = pad_a[0] + seg_len * math.cos(az)
        py = pad_a[1] + seg_len * math.sin(az)
        gz = ground_z_fn(px, py)
        if gz < best_score:
            best_score = gz
            best_az = az

    fwd = np.array([math.cos(best_az), math.sin(best_az)], dtype=float)
    lat = np.array([-math.sin(best_az), math.cos(best_az)], dtype=float)

    pts = [hook_top_world.copy()]
    base_z = max(float(pad_a[2]) + 0.14, float(hook_top_world[2]))
    for i in range(n_seg):
        prev = pts[-1]
        sign_fwd = 1.0 if (i % 2 == 0) else -1.0
        lat_step = 0.08 if i < (n_seg // 2) else -0.08
        # Keep exact segment length seg_len in 3D
        horz_step = sign_fwd * math.sqrt(max(seg_len * seg_len - lat_step * lat_step, 1e-4))
        nx = prev[0] + horz_step * fwd[0] + lat_step * lat[0]
        ny = prev[1] + horz_step * fwd[1] + lat_step * lat[1]
        gz = ground_z_fn(nx, ny)
        nz = max(base_z, gz + 0.08)
        dz = nz - prev[2]
        if abs(dz) >= 0.9 * seg_len:
            dz = math.copysign(0.9 * seg_len, dz)
            nz = prev[2] + dz
        # Re-normalize xy distance so 3D length equals seg_len exactly
        xy_target = math.sqrt(max(seg_len * seg_len - dz * dz, 1e-4))
        dxy = np.array([nx - prev[0], ny - prev[1]], dtype=float)
        dxy_n = float(np.linalg.norm(dxy))
        if dxy_n > 1e-6:
            dxy = dxy * (xy_target / dxy_n)
        pts.append(np.array([prev[0] + dxy[0], prev[1] + dxy[1], nz], dtype=float))
    return pts


def build_world_mjcf(
    terrain_xml_path: Optional[str],
    scene_meta: dict,
    config: SimConfig,
    out_xml_path: str,
    start_attached: bool = False,
    uav_spawn_pos: Optional[Sequence[float]] = None,
) -> str:
    """Assemble a complete runnable MuJoCo world XML with terrain, T100 UAV, flexible sling, and payload.

    Args:
        terrain_xml_path: Path to terrain MJCF XML (if None, builds a flat test plane at z=0).
        scene_meta: Scene metadata dictionary containing pad_A / pad_B coordinates etc.
        config: SimConfig specifying masses, sling length/segments, and timestep.
        out_xml_path: Output file path for generated MJCF XML.
        start_attached: If True, spawns UAV at altitude with straight sling and hook_weld active.
        uav_spawn_pos: Optional explicit [x, y, z] spawn override for uav_t100.

    Returns:
        Absolute string path to `out_xml_path`.
    """
    assets_info = ensure_uav_assets(force=False)
    t100_obj_path = Path(assets_info["t100"]["out_obj_path"]).resolve()
    bundle_obj_path = Path(assets_info["bamboo_bundle"]["out_obj_path"]).resolve()

    out_path = Path(out_xml_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    terrain_assets: List[ET.Element] = []
    terrain_world: List[ET.Element] = []
    terrain_defaults: List[ET.Element] = []
    sites_found: Dict[str, List[float]] = {}
    terrain_root: Optional[ET.Element] = None

    if terrain_xml_path is not None:
        t_path = Path(terrain_xml_path).resolve()
        tree = ET.parse(str(t_path))
        terrain_root = tree.getroot()
        terrain_assets, terrain_world, terrain_defaults, sites_found = _resolve_asset_paths(
            terrain_root, t_path.parent
        )

    def _pick_pad(keys: Tuple[str, ...], site_name: str, default: List[float]) -> np.ndarray:
        for k in keys:
            if k in scene_meta and scene_meta[k] is not None:
                return np.asarray(scene_meta[k], dtype=float)[:3]
        if site_name in sites_found:
            return np.asarray(sites_found[site_name], dtype=float)
        return np.asarray(default, dtype=float)

    pad_a = _pick_pad(("pad_A", "A_xyz", "pad_A_pos"), MJCF_NAMES["site_A"], [0.0, 0.0, 0.0])
    pad_b = _pick_pad(
        ("pad_B", "B_xyz", "pad_B_pos"), MJCF_NAMES["site_B"], [255.08772, 0.0, 0.0]
    )

    ground_z_fn = _query_terrain_height_fn(terrain_root, terrain_assets, terrain_world)

    # Compute spawn coordinates
    if uav_spawn_pos is not None:
        uav_pos = np.asarray(uav_spawn_pos, dtype=float)[:3]
    elif start_attached:
        uav_z = float(pad_a[2]) + max(float(config.cruise_clearance_m), float(config.sling_length_m) + 3.0)
        uav_pos = np.array([pad_a[0], pad_a[1], uav_z], dtype=float)
    else:
        z_pad_a_max = max(
            float(ground_z_fn(float(pad_a[0]) + dx, float(pad_a[1]) + dy))
            for dx in (-1.5, 0.0, 1.5)
            for dy in (-1.5, 0.0, 1.5)
        )
        uav_pos = np.array([pad_a[0], pad_a[1], max(float(pad_a[2]), z_pad_a_max) + 0.65], dtype=float)

    hook_top_local = np.array([0.0, 0.0, -0.38], dtype=float)
    hook_top_world = uav_pos + hook_top_local
    hook_tip_local = np.array([0.0, 0.0, -0.04], dtype=float)
    n_seg = max(1, int(config.sling_segments))
    seg_len = max(0.1, (float(config.sling_length_m) - abs(float(hook_tip_local[2]))) / n_seg)

    # Determine whether sling hangs straight down or lies folded on pad_A
    uav_ground_z = ground_z_fn(float(uav_pos[0]), float(uav_pos[1]))
    hang_straight = start_attached or (
        float(uav_pos[2]) - uav_ground_z >= float(config.sling_length_m) + 1.0
    )

    # Root MJCF
    mj = ET.Element("mujoco", {"model": "bamboo_uav_world"})
    ET.SubElement(
        mj,
        "compiler",
        {"angle": "degree", "coordinate": "local", "inertiafromgeom": "auto"},
    )
    ET.SubElement(
        mj,
        "option",
        {
            "timestep": f"{float(config.dt):.6f}",
            "gravity": "0 0 -9.81",
            "integrator": "implicitfast",
            "solver": "Newton",
            "iterations": "60",
            "noslip_iterations": "4",
        },
    )
    ET.SubElement(mj, "size", {"njmax": "2000", "nconmax": "500"})

    visual = ET.SubElement(mj, "visual")
    ET.SubElement(visual, "global", {"offwidth": "1920", "offheight": "1080"})
    ET.SubElement(visual, "quality", {"shadowsize": "4096"})
    ET.SubElement(visual, "map", {"znear": "0.001", "zfar": "50.0"})
    ET.SubElement(
        visual,
        "headlight",
        {"ambient": "0.35 0.35 0.35", "diffuse": "0.65 0.65 0.65", "specular": "0.2 0.2 0.2"},
    )

    for d_el in terrain_defaults:
        mj.append(d_el)

    asset = ET.SubElement(mj, "asset")
    for a_el in terrain_assets:
        asset.append(a_el)

    has_skybox = any(a.tag == "texture" and a.get("type") == "skybox" for a in terrain_assets)
    if not has_skybox:
        ET.SubElement(
            asset,
            "texture",
            {
                "name": "valley_skybox",
                "type": "skybox",
                "builtin": "gradient",
                "rgb1": "0.48 0.68 0.90",
                "rgb2": "0.86 0.92 0.98",
                "width": "512",
                "height": "512",
            },
        )

    if terrain_xml_path is None:
        ET.SubElement(
            asset,
            "texture",
            {
                "name": "ground_grid_tex",
                "type": "2d",
                "builtin": "checker",
                "rgb1": "0.28 0.36 0.24",
                "rgb2": "0.23 0.31 0.20",
                "width": "512",
                "height": "512",
            },
        )
        ET.SubElement(
            asset,
            "material",
            {
                "name": "ground_mat",
                "texture": "ground_grid_tex",
                "texrepeat": "60 60",
                "reflectance": "0.0",
                "roughness": "0.9",
            },
        )

    ET.SubElement(asset, "mesh", {"name": "t100_airframe_mesh", "file": str(t100_obj_path)})
    ET.SubElement(asset, "mesh", {"name": "bamboo_bundle_mesh", "file": str(bundle_obj_path)})
    ET.SubElement(
        asset,
        "material",
        {
            "name": "uav_carbon_mat",
            "rgba": "0.18 0.20 0.22 1.0",
            "specular": "0.35",
            "shininess": "0.4",
        },
    )
    ET.SubElement(
        asset,
        "material",
        {
            "name": "rotor_disc_mat",
            "rgba": "0.12 0.14 0.17 0.24",
            "specular": "0.1",
        },
    )
    ET.SubElement(
        asset,
        "material",
        {
            "name": "sling_rope_mat",
            "rgba": "0.86 0.72 0.22 1.0",
            "roughness": "0.7",
        },
    )
    ET.SubElement(
        asset,
        "material",
        {
            "name": "hook_steel_mat",
            "rgba": "0.85 0.25 0.15 1.0",
            "specular": "0.6",
        },
    )
    ET.SubElement(
        asset,
        "material",
        {
            "name": "bamboo_culm_mat",
            "rgba": "0.48 0.57 0.24 1.0",
            "roughness": "0.65",
        },
    )

    world = ET.SubElement(mj, "worldbody")
    if terrain_xml_path is None:
        ET.SubElement(
            world,
            "light",
            {
                "name": "sun_light",
                "pos": "120 -80 260",
                "dir": "-0.3 0.2 -0.9",
                "directional": "true",
                "diffuse": "0.95 0.92 0.85",
                "specular": "0.3 0.3 0.3",
                "castshadow": "true",
            },
        )
        ET.SubElement(
            world,
            "geom",
            {
                "name": MJCF_NAMES["terrain_geom"],
                "type": "plane",
                "size": "600 600 0.1",
                "pos": "0 0 0",
                "material": "ground_mat",
                "contype": "1",
                "conaffinity": "1",
                "friction": "0.9 0.05 0.02",
            },
        )
    else:
        for w_el in terrain_world:
            world.append(w_el)
        if not any(w.tag == "light" for w in terrain_world):
            mid_x = 0.5 * (pad_a[0] + pad_b[0])
            mid_y = 0.5 * (pad_a[1] + pad_b[1])
            top_l = max(float(pad_a[2]), float(pad_b[2])) + 280.0
            ET.SubElement(
                world,
                "light",
                {
                    "name": "sun_light",
                    "pos": f"{mid_x - 80.0:.2f} {mid_y - 120.0:.2f} {top_l:.2f}",
                    "dir": "0.25 0.35 -0.90",
                    "directional": "true",
                    "diffuse": "0.95 0.93 0.88",
                    "specular": "0.25 0.25 0.25",
                    "castshadow": "true",
                },
            )
            ET.SubElement(
                world,
                "light",
                {
                    "name": "fill_light",
                    "pos": f"{mid_x + 120.0:.2f} {mid_y + 140.0:.2f} {top_l:.2f}",
                    "dir": "-0.3 -0.4 -0.85",
                    "directional": "true",
                    "diffuse": "0.42 0.45 0.50",
                    "specular": "0.05 0.05 0.05",
                    "castshadow": "false",
                },
            )

    if MJCF_NAMES["site_A"] not in sites_found:
        ET.SubElement(
            world,
            "site",
            {
                "name": MJCF_NAMES["site_A"],
                "pos": _fmt_vec(pad_a),
                "type": "cylinder",
                "size": "1.8 0.02",
                "rgba": "0.18 0.75 0.35 0.55",
            },
        )
    if MJCF_NAMES["site_B"] not in sites_found:
        ET.SubElement(
            world,
            "site",
            {
                "name": MJCF_NAMES["site_B"],
                "pos": _fmt_vec(pad_b),
                "type": "cylinder",
                "size": "1.8 0.02",
                "rgba": "0.90 0.52 0.12 0.55",
            },
        )

    # Cameras
    mid = 0.5 * (pad_a + pad_b)
    dist_ab = max(float(np.linalg.norm(pad_b[:2] - pad_a[:2])), 60.0)
    cam_ov_pos = [
        float(mid[0]),
        float(mid[1] - 0.82 * dist_ab),
        float(max(pad_a[2], pad_b[2]) + 0.38 * dist_ab),
    ]
    cam_ov_axes = _look_at_xyaxes(cam_ov_pos, [mid[0], mid[1], mid[2] + 8.0])
    ET.SubElement(
        world,
        "camera",
        {
            "name": "cam_overview",
            "pos": _fmt_vec(cam_ov_pos),
            "xyaxes": _fmt_vec(cam_ov_axes),
            "fovy": "46",
        },
    )

    gz_chase_a = ground_z_fn(float(pad_a[0] - 5.5), float(pad_a[1] - 8.5))
    chase_z = max(5.2, gz_chase_a - float(uav_pos[2]) + 3.5)
    chase_off = [-5.5, -8.5, chase_z]
    ET.SubElement(
        world,
        "camera",
        {
            "name": "cam_chase",
            "mode": "track",
            "target": MJCF_NAMES["uav_body"],
            "pos": _fmt_vec(chase_off),
            "xyaxes": _fmt_vec(_look_at_xyaxes(chase_off, [0.0, 0.0, -0.8])),
            "fovy": "52",
        },
    )

    gz_sling_a = ground_z_fn(float(pad_a[0] - 3.5), float(pad_a[1] - 7.5))
    sling_z = max(2.8, gz_sling_a - float(pad_a[2]) + 2.5)
    sling_off = [-3.5, -7.5, sling_z]
    ET.SubElement(
        world,
        "camera",
        {
            "name": "cam_sling",
            "mode": "track",
            "target": MJCF_NAMES["hook_body"],
            "pos": _fmt_vec(sling_off),
            "xyaxes": _fmt_vec(_look_at_xyaxes(sling_off, [0.0, 0.0, -0.3])),
            "fovy": "50",
        },
    )

    top_z = float(max(pad_a[2], pad_b[2]) + max(240.0, 1.15 * dist_ab))
    ET.SubElement(
        world,
        "camera",
        {
            "name": "cam_topdown",
            "pos": _fmt_vec([mid[0], mid[1], top_z]),
            "xyaxes": "1 0 0 0 1 0",
            "fovy": "54",
        },
    )

    # UAV body
    uav_body = ET.SubElement(
        world,
        "body",
        {"name": MJCF_NAMES["uav_body"], "pos": _fmt_vec(uav_pos)},
    )
    ET.SubElement(uav_body, "freejoint", {"name": MJCF_NAMES["uav_joint"]})
    ET.SubElement(
        uav_body,
        "inertial",
        {
            "pos": "0 0 0",
            "mass": f"{float(config.m_uav_kg):.4f}",
            "diaginertia": "16.5 16.5 29.0",
        },
    )
    ET.SubElement(
        uav_body,
        "site",
        {"name": MJCF_NAMES["uav_center"], "pos": "0 0 0", "size": "0.05", "rgba": "1 0 0 0"},
    )
    ET.SubElement(
        uav_body,
        "site",
        {"name": MJCF_NAMES["hook_top"], "pos": _fmt_vec(hook_top_local), "size": "0.035", "rgba": "1 0.8 0 0.8"},
    )
    ET.SubElement(
        uav_body,
        "geom",
        {
            "name": "uav_visual_mesh",
            "type": "mesh",
            "mesh": "t100_airframe_mesh",
            "material": "uav_carbon_mat",
            "contype": "0",
            "conaffinity": "0",
        },
    )

    # Landing gear collision skids (aligned with visual skids bottom ~ -0.437 m)
    for skid_name, sy in (("skid_left", 0.37), ("skid_right", -0.37)):
        ET.SubElement(
            uav_body,
            "geom",
            {
                "name": skid_name,
                "type": "capsule",
                "fromto": f"-0.32 {sy:.3f} -0.415 0.32 {sy:.3f} -0.415",
                "size": "0.022",
                "group": "3",
                "contype": "2",
                "conaffinity": "1",
                "friction": "1.10 0.04 0.02",
                "solref": "0.02 1.0",
                "solimp": "0.9 0.95 0.001",
            },
        )

    # 4 visual rotor discs at coaxial hub coordinates
    rotor_xy = ((0.672, 0.672), (0.672, -0.672), (-0.672, -0.672), (-0.672, 0.672))
    for r_idx, (rx, ry) in enumerate(rotor_xy):
        ET.SubElement(
            uav_body,
            "geom",
            {
                "name": f"rotor_disc_{r_idx}",
                "type": "cylinder",
                "pos": f"{rx:.3f} {ry:.3f} 0.232",
                "size": "0.52 0.006",
                "material": "rotor_disc_mat",
                "contype": "0",
                "conaffinity": "0",
            },
        )

    # Flexible multi-segment sling chain
    if hang_straight:
        parent_el = uav_body
        for i in range(n_seg):
            pos_str = _fmt_vec(hook_top_local) if i == 0 else f"0 0 -{seg_len:.6f}"
            seg_body = ET.SubElement(
                parent_el,
                "body",
                {"name": f"{MJCF_NAMES['sling_prefix']}{i}", "pos": pos_str},
            )
            ET.SubElement(
                seg_body,
                "joint",
                {
                    "name": f"{MJCF_NAMES['sling_joint_prefix']}{i}",
                    "type": "ball",
                    "pos": "0 0 0",
                    "damping": "0.4",
                    "stiffness": "0.05",
                },
            )
            ET.SubElement(
                seg_body,
                "geom",
                {
                    "name": f"{MJCF_NAMES['sling_prefix']}geom_{i}",
                    "type": "capsule",
                    "fromto": f"0 0 0 0 0 -{seg_len:.6f}",
                    "size": "0.014",
                    "mass": "0.05",
                    "material": "sling_rope_mat",
                    "contype": "0",
                    "conaffinity": "1",
                    "solref": "0.02 1.0",
                    "solimp": "0.9 0.95 0.001",
                },
            )
            parent_el = seg_body

        hook_body = ET.SubElement(
            parent_el,
            "body",
            {"name": MJCF_NAMES["hook_body"], "pos": f"0 0 -{seg_len:.6f}"},
        )
    else:
        waypoints = _compute_folded_sling_waypoints(
            hook_top_world, pad_a, n_seg, seg_len, ground_z_fn
        )
        parent_el = uav_body
        R_prev = np.eye(3)
        for i in range(n_seg):
            R_w = _frame_with_neg_z_along(waypoints[i + 1] - waypoints[i])
            q_loc = _mat_to_mj_quat(R_prev.T @ R_w)
            pos_str = _fmt_vec(hook_top_local) if i == 0 else f"0 0 -{seg_len:.6f}"
            seg_body = ET.SubElement(
                parent_el,
                "body",
                {
                    "name": f"{MJCF_NAMES['sling_prefix']}{i}",
                    "pos": pos_str,
                    "quat": _fmt_vec(q_loc),
                },
            )
            ET.SubElement(
                seg_body,
                "joint",
                {
                    "name": f"{MJCF_NAMES['sling_joint_prefix']}{i}",
                    "type": "ball",
                    "pos": "0 0 0",
                    "damping": "0.4",
                    "stiffness": "0.05",
                },
            )
            ET.SubElement(
                seg_body,
                "geom",
                {
                    "name": f"{MJCF_NAMES['sling_prefix']}geom_{i}",
                    "type": "capsule",
                    "fromto": f"0 0 0 0 0 -{seg_len:.6f}",
                    "size": "0.014",
                    "mass": "0.05",
                    "material": "sling_rope_mat",
                    "contype": "0",
                    "conaffinity": "1",
                    "solref": "0.02 1.0",
                    "solimp": "0.9 0.95 0.001",
                },
            )
            parent_el = seg_body
            R_prev = R_w

        q_hook = _mat_to_mj_quat(R_prev.T @ np.eye(3))
        hook_body = ET.SubElement(
            parent_el,
            "body",
            {
                "name": MJCF_NAMES["hook_body"],
                "pos": f"0 0 -{seg_len:.6f}",
                "quat": _fmt_vec(q_hook),
            },
        )

    ET.SubElement(
        hook_body,
        "joint",
        {
            "name": f"{MJCF_NAMES['sling_joint_prefix']}{n_seg}",
            "type": "ball",
            "pos": "0 0 0",
            "damping": "0.4",
            "stiffness": "0.05",
        },
    )
    ET.SubElement(
        hook_body,
        "inertial",
        {"pos": "0 0 -0.04", "mass": "1.2", "diaginertia": "0.003 0.003 0.002"},
    )
    ET.SubElement(
        hook_body,
        "geom",
        {
            "name": "sling_hook_geom",
            "type": "sphere",
            "pos": "0 0 -0.04",
            "size": "0.045",
            "material": "hook_steel_mat",
            "contype": "4",
            "conaffinity": "1",
            "friction": "0.8 0.02 0.01",
        },
    )
    ET.SubElement(
        hook_body,
        "site",
        {
            "name": MJCF_NAMES["hook_site"],
            "pos": _fmt_vec(hook_tip_local),
            "size": "0.035",
            "rgba": "1 0.2 0.1 0.9",
        },
    )

    # Bamboo bundle payload body
    if start_attached:
        hook_world_z = float(hook_top_world[2]) - n_seg * seg_len
        bundle_pos = np.array([uav_pos[0], uav_pos[1], hook_world_z - 0.30], dtype=float)
    else:
        z_pad_b_max = max(
            float(ground_z_fn(float(pad_b[0]) + dx, float(pad_b[1]) + dy))
            for dx in (-2.4, -1.2, 0.0, 1.2, 2.4)
            for dy in (-0.4, 0.0, 0.4)
        )
        bundle_pos = np.array([pad_b[0], pad_b[1], max(float(pad_b[2]), z_pad_b_max) + 0.35], dtype=float)

    m_pay = float(config.m_payload_kg)
    r_pay = 0.26
    l_pay = 4.5
    ixx_pay = 0.5 * m_pay * r_pay * r_pay
    iyz_pay = (m_pay / 12.0) * (3.0 * r_pay * r_pay + l_pay * l_pay)

    bundle_body = ET.SubElement(
        world,
        "body",
        {"name": MJCF_NAMES["payload_body"], "pos": _fmt_vec(bundle_pos)},
    )
    ET.SubElement(bundle_body, "freejoint", {"name": MJCF_NAMES["payload_joint"]})
    ET.SubElement(
        bundle_body,
        "inertial",
        {
            "pos": "0 0 0",
            "mass": f"{m_pay:.4f}",
            "diaginertia": f"{ixx_pay:.4f} {iyz_pay:.4f} {iyz_pay:.4f}",
        },
    )
    ET.SubElement(
        bundle_body,
        "site",
        {
            "name": MJCF_NAMES["payload_attach"],
            "pos": "0 0 0.26",
            "size": "0.04",
            "rgba": "0.95 0.85 0.15 0.9",
        },
    )
    ET.SubElement(
        bundle_body,
        "geom",
        {
            "name": "bamboo_bundle_visual",
            "type": "mesh",
            "mesh": "bamboo_bundle_mesh",
            "material": "bamboo_culm_mat",
            "contype": "0",
            "conaffinity": "0",
        },
    )

    # Hexagonal 7-capsule collision proxy (flat base prevents rolling on slopes)
    col_coords = [(0.0, 0.0)]
    for k in range(6):
        ang = math.radians(30.0 + 60.0 * k)
        col_coords.append((0.172 * math.cos(ang), 0.172 * math.sin(ang)))
    for c_idx, (cy, cz) in enumerate(col_coords):
        ET.SubElement(
            bundle_body,
            "geom",
            {
                "name": f"bundle_col_{c_idx}",
                "type": "capsule",
                "fromto": f"-2.16 {cy:.4f} {cz:.4f} 2.16 {cy:.4f} {cz:.4f}",
                "size": "0.086",
                "group": "3",
                "contype": "8",
                "conaffinity": "1",
                "friction": "1.5 0.05 0.05",
                "solref": "0.02 1.0",
                "solimp": "0.9 0.95 0.001",
            },
        )

    # Equality weld between sling_hook and bamboo_bundle
    equality = ET.SubElement(mj, "equality")
    ET.SubElement(
        equality,
        "connect",
        {
            "name": MJCF_NAMES["hook_weld"],
            "site1": MJCF_NAMES["hook_site"],
            "site2": MJCF_NAMES["payload_attach"],
            "active": "true" if start_attached else "false",
            "solref": "0.03 1.0",
            "solimp": "0.9 0.95 0.001",
        },
    )
    ET.SubElement(
        equality,
        "weld",
        {
            "name": "ground_rest_weld",
            "body1": MJCF_NAMES["payload_body"],
            "active": "false" if start_attached else "true",
            "solref": "0.02 1.0",
            "solimp": "0.9 0.95 0.001",
        },
    )

    # Actuators on uav_center
    actuator = ET.SubElement(mj, "actuator")
    ET.SubElement(
        actuator,
        "general",
        {
            "name": "act_fz",
            "site": MJCF_NAMES["uav_center"],
            "gear": "0 0 1 0 0 0",
            "ctrllimited": "true",
            "ctrlrange": "0 3200",
        },
    )
    ET.SubElement(
        actuator,
        "general",
        {
            "name": "act_tx",
            "site": MJCF_NAMES["uav_center"],
            "gear": "0 0 0 1 0 0",
            "ctrllimited": "true",
            "ctrlrange": "-600 600",
        },
    )
    ET.SubElement(
        actuator,
        "general",
        {
            "name": "act_ty",
            "site": MJCF_NAMES["uav_center"],
            "gear": "0 0 0 0 1 0",
            "ctrllimited": "true",
            "ctrlrange": "-600 600",
        },
    )
    ET.SubElement(
        actuator,
        "general",
        {
            "name": "act_tz",
            "site": MJCF_NAMES["uav_center"],
            "gear": "0 0 0 0 0 1",
            "ctrllimited": "true",
            "ctrlrange": "-600 600",
        },
    )

    ET.indent(mj, space="  ")
    xml_bytes = ET.tostring(mj, encoding="utf-8", xml_declaration=True)
    out_path.write_bytes(xml_bytes)
    return str(out_path)
