#!/usr/bin/env python3
"""
3D FPV Game-Grade Interactive Flight Simulator Server v2.3 (FastAPI + WebSocket)
Powered by Real 500 Hz MuJoCo Multibody Physics (ZhushanSlingEnv)
=================================================================================
Features:
  - Serves real FABDEM 3D mountain mesh + Esri z17 1m satellite orthoimagery +
    Meta-WRI 1m CHM bamboo forest instances + Blender-exported bamboo clump .obj meshes
    (converted to vertex-colored JSON arrays for 60 FPS Three.js InstancedMesh rendering).
  - Real-time 500 Hz MuJoCo physics stepped at 20 Hz game tick (25 substeps/tick),
    streaming full 3D UAV pose/quaternion, all 8 flexible sling segments, hook, swinging
    bamboo bundle, live 8-sector canopy obstacle radar, GNSS/RTK/RC link state, SOC,
    power, tension, canopy clearance, lap history, and profit/hour.
  - Smooth velocity-filtered Manual flight (WASD / Space / Shift / Q / E / Virtual Sticks /
    Gamepad) + [H] Hook/Drop + emergency [弃绳] Jettison + [R] Reset Sortie + instant
    switch to AeroLift RL v2.2 or V5 Structural IRL autopilot.

Endpoints:
  GET  /                           -> 60 FPS Three.js v2.3 1:1 DJI Agras RC Plus Game Cockpit
  GET  /legacy                     -> Legacy 2D Canvas Telemetry Monitor
  GET  /static/{filename}          -> Local Three.js & static assets (0 CDN)
  GET  /api/health                 -> Health & backend status
  GET  /api/sites                  -> 20 real Pingshan corridors + specs + benchmarks
  GET  /api/assets/bamboo_meshes.json -> Blender-exported Mao-bamboo clump meshes (vertex-colored)
  GET  /api/site/{site_id}/scene3d -> 3D heightfield, CHM, pads, z_origin, up to 2,600 plants, benchmarks
  GET  /api/site/{site_id}/texture.jpg -> Real Esri z17 satellite orthoimagery
  WS   /ws/sim                     -> Bidirectional 20 Hz 3D telemetry + manual / autopilot control
"""
from __future__ import annotations

import argparse
import asyncio
import functools
import hashlib
import io
import json
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import mujoco
import numpy as np
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from PIL import Image
import uvicorn

SIM_ROOT = Path(os.environ.get("ZHUSHAN_SIM_ROOT", "/data/bamboo_mujoco_sim")).resolve()
ENV_DIR = SIM_ROOT / "zhushan_env"
SCENES_DIR = ENV_DIR / "scenes_20"
STATIC_DIR = ENV_DIR / "static"
MESH_DIR = ENV_DIR / "assets" / "meshes"
DEPLOY_DIR = ENV_DIR / "deploy_real_flight"
V22_DIR = ENV_DIR / "experiments" / "aerolift_v22_final" / "track2_foundation_rl_v22"
EXP3_DIR = ENV_DIR / "experiments" / "icml2027_benchmark" / "exp3_universal_rl_baselines"
REAL_IDX_PATH = ENV_DIR / "datasets" / "real_10hz_scenes20_index.parquet"
AI_DYNAMIC_SCENES_DIR = SIM_ROOT / "outputs" / "ai_dynamic_scenes"
UNIVERSAL_SCENES_DIR = SIM_ROOT / "outputs" / "universal_region_scenes"


def _resolve_base_site_dir(site_id: str) -> Path:
    sid = str(site_id).strip()
    if not sid or "/" in sid or "\\" in sid or ".." in sid:
        raise ValueError(f"非法的场景 site_id: {site_id!r}")
    p20 = (SCENES_DIR / sid).resolve()
    if p20.parent == SCENES_DIR.resolve() and (p20 / "scene_meta.json").is_file():
        return p20
    pu = (UNIVERSAL_SCENES_DIR / sid).resolve()
    if pu.parent == UNIVERSAL_SCENES_DIR.resolve() and (pu / "scene_meta.json").is_file():
        return pu
    raise ValueError(f"未知或非法的场景 site_id: {site_id!r}")


for _p in (str(SIM_ROOT), str(SIM_ROOT / "v5_irl"), str(DEPLOY_DIR), str(V22_DIR), str(EXP3_DIR)):
    if _p not in sys.path and Path(_p).exists():
        sys.path.insert(0, _p)

from zhushan_env.env_gym import ZhushanSlingEnv
from zhushan_env.policy_api import V5BaselinePolicy
from zhushan_env.spaces import quat_wxyz_to_euler_zyx

try:
    from aerolift_v22_policy import AeroLiftV22Policy
    _HAS_V22 = True
except Exception:
    _HAS_V22 = False

_V22_WEIGHTS = DEPLOY_DIR / "aerolift_v22_final_ensemble.npz"
if not _V22_WEIGHTS.exists():
    _V22_WEIGHTS = V22_DIR / "aerolift_v22_final_ensemble.npz"

app = FastAPI(title="Zhushan v2.6 — 1:1 DJI RC Plus 3D FPV Simulator")

_SITES_CACHE: Optional[List[Dict[str, Any]]] = None
_SCENE3D_CACHE: Dict[str, Dict[str, Any]] = {}
_DYN_SCENE3D_CACHE: Dict[str, Dict[str, Any]] = {}
_TEX_CACHE: Dict[str, bytes] = {}
_BAMBOO_MESH_CACHE: Optional[Dict[str, Any]] = None
_BENCH_CACHE: Optional[Dict[str, Dict[str, Any]]] = None
_ROAD_HIST_CACHE_LOCK = threading.Lock()
_ROAD_HIST_CACHE: Dict[str, Tuple[int, Dict[str, Any]]] = {}
_ROAD_HIST_CACHE_MAX = 64
_SAFE_SITE_ID_RE = re.compile(r"^[A-Za-z0-9_]+$")
_ALLOWED_PREFER = ("balanced", "flat", "economy", "signal", "road", "history")

_DYN_TOKEN_RE = re.compile(r"^dyn_[0-9a-f]{16}$")
_DYN_LOCKS_GUARD = threading.Lock()
_DYN_TOKEN_LOCKS: Dict[str, threading.Lock] = {}
_DYN_EXTRA_SYMLINKS = (
    "chm_grid.npy",
    "chm_grid_1m.npy",
    "bamboo_mask_1m.npy",
    "bamboo_plants.npy",
    "bamboo_chm_plants.npy",
    "radar_offset_3m.npy",
    "radar_weight_3m.npy",
    "radar_surface_meta.json",
    "cop30_z_grid.npy",
    "texture_esri_z17.png",
)
_RECOMMEND_PADS_FN: Any = None
_RECOMMEND_PADS_LOCK = threading.Lock()


def _get_recommend_pads_fn() -> Any:
    """Lazy-import zhushan_env.ai_pad_selector.recommend_pads without crashing at startup."""
    global _RECOMMEND_PADS_FN
    if _RECOMMEND_PADS_FN is not None:
        return _RECOMMEND_PADS_FN
    with _RECOMMEND_PADS_LOCK:
        if _RECOMMEND_PADS_FN is not None:
            return _RECOMMEND_PADS_FN
        try:
            from zhushan_env.ai_pad_selector import recommend_pads as _fn
            _RECOMMEND_PADS_FN = _fn
            return _RECOMMEND_PADS_FN
        except Exception:
            return None


def _has_ai_pad_selector() -> bool:
    return _get_recommend_pads_fn() is not None


def _get_dyn_lock(token: str) -> threading.Lock:
    with _DYN_LOCKS_GUARD:
        lk = _DYN_TOKEN_LOCKS.get(token)
        if lk is None:
            lk = threading.Lock()
            _DYN_TOKEN_LOCKS[token] = lk
        return lk


def _valid_site_ids() -> set[str]:
    return {str(s["site_id"]) for s in load_sites_manifest()}


def _validate_site_id(site_id: Any) -> str:
    if not isinstance(site_id, str) or not site_id.strip():
        raise ValueError("site_id 必须是非空字符串")
    sid = site_id.strip()
    if "/" in sid or "\\" in sid or ".." in sid or sid not in _valid_site_ids():
        raise ValueError(f"未知或非法的场景 site_id: {site_id!r}")
    return sid


def _validate_xy(val: Any, name: str) -> Tuple[float, float]:
    if not isinstance(val, (list, tuple)) or len(val) != 2:
        raise ValueError(f"{name} 必须是长度为 2 的坐标数组 [x, y]")
    out: List[float] = []
    for item in val:
        if isinstance(item, bool):
            raise ValueError(f"{name} 坐标元素不能为布尔值")
        try:
            fv = float(item)
        except (TypeError, ValueError):
            raise ValueError(f"{name} 坐标元素必须是有限数值")
        if not math.isfinite(fv):
            raise ValueError(f"{name} 坐标包含非有限数值 (NaN/Inf)")
        out.append(fv)
    return (out[0], out[1])


def _validate_scene_token(token: Any) -> str:
    if not isinstance(token, str) or not _DYN_TOKEN_RE.match(token):
        raise ValueError(f"非法的 scene_token 格式: {token!r}")
    return token


def _is_dyn_dir_ready(out_dir: Path) -> bool:
    done_p = out_dir / ".done"
    meta_p = out_dir / "scene_meta.json"
    xml_p = out_dir / "terrain.xml"
    if not (done_p.is_file() and meta_p.is_file() and xml_p.is_file()):
        return False
    try:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            return False
        tpath = meta.get("terrain_xml_path")
        if tpath and Path(tpath).resolve() != xml_p.resolve():
            return False
        return True
    except Exception:
        return False


def _resolve_dyn_dir(scene_token: str) -> Path:
    token = _validate_scene_token(scene_token)
    root = AI_DYNAMIC_SCENES_DIR.resolve()
    dyn_dir = (root / token).resolve()
    if dyn_dir.parent != root:
        raise ValueError(f"非法的 scene_token 路径: {scene_token!r}")
    if not (dyn_dir / "scene_meta.json").is_file() or not (dyn_dir / "terrain.xml").is_file():
        raise FileNotFoundError(f"动态场景不存在或未就绪: {token}")
    return dyn_dir


def _rewrite_meta_paths(meta: Dict[str, Any], tmp_dir: Path, out_dir: Path, scene_token: str, base_site_id: str) -> Dict[str, Any]:
    """Rewrite any absolute paths inside dyn scene_meta.json from tmp_dir -> final out_dir."""
    tmp_str = str(tmp_dir.resolve())
    tmp_raw = str(tmp_dir)
    out_resolved = out_dir.resolve()
    out_str = str(out_resolved)
    updated: Dict[str, Any] = {}
    for k, v in meta.items():
        if isinstance(v, str):
            if v.startswith(tmp_str):
                v = out_str + v[len(tmp_str):]
            elif v.startswith(tmp_raw):
                v = out_str + v[len(tmp_raw):]
        updated[k] = v

    # Explicitly pin standard scene asset paths to out_dir
    for key, fname in (
        ("z_grid_path", "z_grid.npy"),
        ("hfield_png_path", "hfield.png"),
        ("hfield_bin_path", "hfield.bin"),
        ("texture_path", "texture.png"),
        ("terrain_xml_path", "terrain.xml"),
    ):
        updated[key] = str(out_resolved / fname)

    if (tmp_dir / "bamboo_plants.npy").exists() or (tmp_dir / "bamboo_plants.npy").is_symlink():
        updated["bamboo_plants_path"] = str(out_resolved / "bamboo_plants.npy")
    updated["scene_token"] = scene_token
    updated["base_site_id"] = base_site_id
    return updated


def _empty_road_hist_meta() -> Dict[str, Any]:
    return {
        "roads_local": [],
        "hist_yards": [],
        "hist_loading_spots": [],
        "default_padA_road_dist_m": None,
    }


def _load_road_hist_meta(site_id: str) -> Dict[str, Any]:
    """Read-only mtime-cached loader for precomputed road vectors and historical yards."""
    if not isinstance(site_id, str) or not _SAFE_SITE_ID_RE.fullmatch(site_id):
        return _empty_road_hist_meta()

    base_dir = Path(SIM_ROOT) / "outputs" / "ai_pad_road_hist"
    meta_path = base_dir / f"{site_id}.json"
    cache_key = f"{str(base_dir)}::{site_id}"

    try:
        st = meta_path.stat()
    except OSError:
        with _ROAD_HIST_CACHE_LOCK:
            _ROAD_HIST_CACHE.pop(cache_key, None)
        return _empty_road_hist_meta()

    mtime_ns = int(st.st_mtime_ns)
    with _ROAD_HIST_CACHE_LOCK:
        cached = _ROAD_HIST_CACHE.get(cache_key)
        if cached is not None and cached[0] == mtime_ns:
            return dict(cached[1])

    try:
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return _empty_road_hist_meta()
    except Exception:
        return _empty_road_hist_meta()

    roads_local = raw.get("roads_local")
    hist_yards = raw.get("hist_yards")
    hist_loading_spots = raw.get("hist_loading_spots")
    default_dist = raw.get("default_padA_road_dist_m")
    if isinstance(default_dist, bool):
        default_dist = None
    elif isinstance(default_dist, (int, float)):
        default_dist = float(default_dist) if math.isfinite(float(default_dist)) else None
    else:
        default_dist = None

    parsed: Dict[str, Any] = {
        "roads_local": roads_local if isinstance(roads_local, list) else [],
        "hist_yards": hist_yards if isinstance(hist_yards, list) else [],
        "hist_loading_spots": hist_loading_spots if isinstance(hist_loading_spots, list) else [],
        "default_padA_road_dist_m": default_dist,
    }

    with _ROAD_HIST_CACHE_LOCK:
        if cache_key in _ROAD_HIST_CACHE:
            _ROAD_HIST_CACHE.pop(cache_key, None)
        elif len(_ROAD_HIST_CACHE) >= _ROAD_HIST_CACHE_MAX:
            oldest_k = next(iter(_ROAD_HIST_CACHE))
            _ROAD_HIST_CACHE.pop(oldest_k, None)
        _ROAD_HIST_CACHE[cache_key] = (mtime_ns, parsed)

    return dict(parsed)


def _dyn_result_from_meta(scene_token: str, out_dir: Path, site_id: str, meta: Dict[str, Any]) -> Dict[str, Any]:
    pad_a = [float(v) for v in meta["pad_A"]]
    pad_b = [float(v) for v in meta["pad_B"]]
    dist = float(meta.get("distance_m", math.hypot(pad_b[0] - pad_a[0], pad_b[1] - pad_a[1])))
    dz = float(meta.get("dz_m", pad_b[2] - pad_a[2]))
    base_sid = str(meta.get("base_site_id", site_id))
    rh = _load_road_hist_meta(base_sid)
    return {
        "ok": True,
        "scene_token": scene_token,
        "scene_dir": str(out_dir.resolve()),
        "base_site_id": base_sid,
        "pad_A": pad_a,
        "pad_B": pad_b,
        "distance_m": dist,
        "dz_m": dz,
        "pad_a_slope_deg": float(meta.get("pad_a_slope_deg", 0.0)),
        "pad_b_slope_deg": float(meta.get("pad_b_slope_deg", 0.0)),
        "pad_a_flatness_m": float(meta.get("pad_a_flatness_m", 0.0)),
        "in_bounds": bool(meta.get("in_bounds", True)),
        "pad_a_slope_ok": bool(meta.get("pad_a_slope_ok", True)),
        "pad_clearance_ok": bool(meta.get("pad_clearance_ok", True)),
        "roads_local": rh["roads_local"],
        "hist_yards": rh["hist_yards"],
        "hist_loading_spots": rh["hist_loading_spots"],
    }


def prepare_dynamic_scene(
    site_id: str,
    pad_a_xy: Optional[Sequence[Any]],
    pad_b_xy: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Validate custom Pad A/B coordinates and atomically build/reuse a dynamic MuJoCo scene dir."""
    sid = _validate_site_id(site_id)
    base_dir = _resolve_base_site_dir(sid)
    base_meta_p = base_dir / "scene_meta.json"
    if not base_meta_p.is_file():
        raise ValueError(f"基础场景元数据缺失: {sid}")
    base_meta = json.loads(base_meta_p.read_text(encoding="utf-8"))

    if pad_a_xy is None:
        ax, ay = float(base_meta["pad_A"][0]), float(base_meta["pad_A"][1])
    else:
        ax, ay = _validate_xy(pad_a_xy, "pad_a_xy")

    if pad_b_xy is None:
        bx, by = float(base_meta["pad_B"][0]), float(base_meta["pad_B"][1])
    else:
        bx, by = _validate_xy(pad_b_xy, "pad_b_xy")

    x_min = float(base_meta["x_min"])
    x_max = float(base_meta["x_max"])
    y_min = float(base_meta["y_min"])
    y_max = float(base_meta["y_max"])
    edge_margin = 12.0

    if not (x_min + edge_margin <= ax <= x_max - edge_margin and y_min + edge_margin <= ay <= y_max - edge_margin):
        raise ValueError(
            f"起降坪 A 坐标 ({ax:.1f}, {ay:.1f}) 超出场景安全边界 "
            f"(x∈[{x_min + edge_margin:.1f}, {x_max - edge_margin:.1f}], "
            f"y∈[{y_min + edge_margin:.1f}, {y_max - edge_margin:.1f}])"
        )
    if not (x_min + edge_margin <= bx <= x_max - edge_margin and y_min + edge_margin <= by <= y_max - edge_margin):
        raise ValueError(
            f"装载点 B 坐标 ({bx:.1f}, {by:.1f}) 超出场景安全边界 "
            f"(x∈[{x_min + edge_margin:.1f}, {x_max - edge_margin:.1f}], "
            f"y∈[{y_min + edge_margin:.1f}, {y_max - edge_margin:.1f}])"
        )

    dist_m = float(math.hypot(bx - ax, by - ay))
    if dist_m < 20.0:
        raise ValueError(f"起降坪 A 与装载点 B 距离过近 ({dist_m:.1f}m < 20.0m)")

    token_key = f"{sid}|{ax:.2f}|{ay:.2f}|{bx:.2f}|{by:.2f}"
    scene_token = "dyn_" + hashlib.sha256(token_key.encode("utf-8")).hexdigest()[:16]

    AI_DYNAMIC_SCENES_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = (AI_DYNAMIC_SCENES_DIR / scene_token).resolve()

    with _get_dyn_lock(scene_token):
        if _is_dyn_dir_ready(out_dir):
            cached_meta = json.loads((out_dir / "scene_meta.json").read_text(encoding="utf-8"))
            return _dyn_result_from_meta(scene_token, out_dir, sid, cached_meta)

        from zhushan_env.site_library import build_dynamic_pad_scene

        tmp_dir = Path(tempfile.mkdtemp(prefix=f".tmp_{scene_token}_", dir=str(AI_DYNAMIC_SCENES_DIR))).resolve()
        try:
            dyn_res = build_dynamic_pad_scene(
                site_id=sid,
                pad_a_xy=(ax, ay),
                pad_b_xy=(bx, by),
                out_dir=tmp_dir,
                manifest_path=SCENES_DIR / "manifest_20sites.json",
            )

            # Symlink extra CHM / bamboo / radar / cop30 / high-res texture assets from base scene
            for fname in _DYN_EXTRA_SYMLINKS:
                src_p = base_dir / fname
                dst_p = tmp_dir / fname
                if src_p.exists() and not (dst_p.exists() or dst_p.is_symlink()):
                    try:
                        dst_p.symlink_to(src_p.resolve())
                    except OSError:
                        shutil.copy2(src_p, dst_p)

            # Guard against any absolute temp-dir path inside terrain.xml
            xml_p = tmp_dir / "terrain.xml"
            if xml_p.is_file():
                xml_txt = xml_p.read_text(encoding="utf-8")
                tmp_str = str(tmp_dir)
                if tmp_str in xml_txt:
                    xml_p.write_text(xml_txt.replace(tmp_str, str(out_dir)), encoding="utf-8")

            # Rewrite absolute paths inside scene_meta.json to final out_dir before atomic swap
            dyn_meta = dict(dyn_res.get("scene_meta") or json.loads((tmp_dir / "scene_meta.json").read_text(encoding="utf-8")))
            dyn_meta = _rewrite_meta_paths(dyn_meta, tmp_dir, out_dir, scene_token, sid)
            (tmp_dir / "scene_meta.json").write_text(
                json.dumps(dyn_meta, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            (tmp_dir / ".done").write_text(scene_token + "\n", encoding="utf-8")

            # Clean stale incomplete directory if one existed from an interrupted prior run
            if out_dir.exists() and not _is_dyn_dir_ready(out_dir):
                shutil.rmtree(out_dir, ignore_errors=True)

            try:
                os.rename(str(tmp_dir), str(out_dir))
            except OSError:
                # Another concurrent worker/process published out_dir first
                shutil.rmtree(tmp_dir, ignore_errors=True)
                if not _is_dyn_dir_ready(out_dir):
                    raise
                dyn_meta = json.loads((out_dir / "scene_meta.json").read_text(encoding="utf-8"))

            return _dyn_result_from_meta(scene_token, out_dir, sid, dyn_meta)
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise


def _load_benchmarks() -> Dict[str, Dict[str, Any]]:
    """Precompute real Yibin pilot reference stats per scene from real_10hz_scenes20_index.parquet."""
    global _BENCH_CACHE
    if _BENCH_CACHE is not None:
        return _BENCH_CACHE
    out: Dict[str, Dict[str, Any]] = {}
    if REAL_IDX_PATH.exists():
        try:
            import pandas as pd
            df = pd.read_parquet(REAL_IDX_PATH)
            for sid, g in df.groupby("site_id"):
                laps_med = float(np.nanmedian(g["n_load_laps"])) if "n_load_laps" in g else 3.0
                dur_med = float(np.nanmedian(g["duration_s"])) if "duration_s" in g else 480.0
                kg_med = float(np.nanmedian(g["loaded_kg_median"])) if "loaded_kg_median" in g else 75.0
                per_lap_s = max(45.0, dur_med / max(laps_med, 1.0))
                rev_lap = 164.48 * (kg_med / 1000.0)
                out[str(sid)] = {
                    "n_real_flights": int(len(g)),
                    "real_lap_s_med": round(per_lap_s, 1),
                    "real_load_kg_med": round(kg_med, 1),
                    "real_pph_est": round(rev_lap / max(per_lap_s / 3600.0, 1e-3), 1),
                    "rl_target_swing_deg": 15.0,
                    "rl_target_clr_m": 8.0,
                }
        except Exception:
            pass
    _BENCH_CACHE = out
    return out


def _parse_obj_to_three_json(obj_path: Path, variant_idx: int) -> Dict[str, Any]:
    """Parse Blender unit-height bamboo clump .obj -> flat Three.js positions/normals/colors."""
    verts: List[List[float]] = []
    faces: List[List[int]] = []
    for line in obj_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        ls = line.strip()
        if not ls or ls.startswith("#"):
            continue
        if ls.startswith("v "):
            p = ls.split()
            # Convert Blender Z-up (x, y, z) -> Three.js Y-up (x, z, -y)
            verts.append([float(p[1]), float(p[3]), -float(p[2])])
        elif ls.startswith("f "):
            idxs = [int(tok.split("/")[0]) - 1 for tok in ls.split()[1:]]
            # Fan-triangulate quads / polygons
            for k in range(1, len(idxs) - 1):
                faces.append([idxs[0], idxs[k], idxs[k + 1]])

    positions: List[float] = []
    normals: List[float] = []
    colors: List[float] = []
    v_arr = np.asarray(verts, dtype=np.float32)

    for fi, (i0, i1, i2) in enumerate(faces):
        p0, p1, p2 = v_arr[i0], v_arr[i1], v_arr[i2]
        e1 = p1 - p0
        e2 = p2 - p0
        n = np.cross(e1, e2)
        nlen = float(np.linalg.norm(n))
        if nlen < 1e-8:
            continue
        n /= nlen
        area = 0.5 * nlen
        z_avg = float((p0[1] + p1[1] + p2[1]) / 3.0)  # Three.js Y is height [0..1]
        # Classify culm vs feathery bamboo leaf blade using normal verticality & height
        is_culm = (abs(float(n[1])) < 0.30 and z_avg < 0.86 and area < 0.015)
        jitter = ((fi * 37 + variant_idx * 17) % 11) / 10.0 - 0.5
        if is_culm:
            # Muted olive-tan Mao-bamboo culm
            r = 0.34 + 0.06 * z_avg + 0.03 * jitter
            g = 0.44 + 0.07 * z_avg + 0.03 * jitter
            b = 0.16 + 0.03 * z_avg
        else:
            # Multi-tone Sichuan emerald bamboo foliage (brighter near sunlit crown tops)
            shade = float(np.clip(0.55 + 0.60 * z_avg + 0.12 * float(n[1]) + 0.14 * jitter, 0.38, 1.22))
            r = 0.14 * shade
            g = 0.32 * shade
            b = 0.08 * shade

        for p in (p0, p1, p2):
            positions.extend([round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4)])
            normals.extend([round(float(n[0]), 4), round(float(n[1]), 4), round(float(n[2]), 4)])
            colors.extend([
                round(float(np.clip(r, 0.0, 1.0)), 3),
                round(float(np.clip(g, 0.0, 1.0)), 3),
                round(float(np.clip(b, 0.0, 1.0)), 3),
            ])
    return {"positions": positions, "normals": normals, "colors": colors, "n_tris": len(positions) // 9}


def get_bamboo_meshes() -> Dict[str, Any]:
    global _BAMBOO_MESH_CACHE
    if _BAMBOO_MESH_CACHE is not None:
        return _BAMBOO_MESH_CACHE
    variants = []
    for vi, name in enumerate(("bamboo_clump_0.obj", "bamboo_clump_1.obj")):
        p = MESH_DIR / name
        if p.exists():
            variants.append(_parse_obj_to_three_json(p, vi))
    _BAMBOO_MESH_CACHE = {"variants": variants}
    return _BAMBOO_MESH_CACHE


def load_sites_manifest() -> List[Dict[str, Any]]:
    global _SITES_CACHE
    if _SITES_CACHE is not None:
        return _SITES_CACHE
    mp = SCENES_DIR / "manifest_20sites.json"
    raw = json.loads(mp.read_text(encoding="utf-8"))
    sites = raw["sites"] if isinstance(raw, dict) and "sites" in raw else raw
    benches = _load_benchmarks()
    out = []
    for sc in sites:
        sid = str(sc.get("site_id", sc.get("scene_id")))
        meta_p = SCENES_DIR / sid / "scene_meta.json"
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
        chm_st = meta.get("chm_stats", {})
        max_h = float(chm_st.get("corridor_max_m", sc.get("max_canopy_h_m", meta.get("max_canopy_h_m", 18.0))))
        out.append({
            "site_id": sid,
            "d_m": round(float(sc.get("d_m", meta.get("distance_m", 220.0))), 1),
            "dh_m": round(float(sc.get("dh_m", meta.get("dz_m", 20.0))), 1),
            "slope_deg": round(float(sc.get("slope_far_deg", meta.get("slope_deg_mean", 18.0))), 1),
            "max_canopy_h_m": round(max_h, 1),
            "slope_bin": str(sc.get("slope_bin", "")),
            "z_origin": round(float(meta.get("z_origin", 750.0)), 1),
            "n_real_flights": int(benches.get(sid, {}).get("n_real_flights", 0)),
        })
    try:
        from zhushan_env.universal_region_builder import load_universal_manifest
        seen_ids = {s["site_id"] for s in out}
        reg_items = []
        for sc in load_universal_manifest():
            sid = str(sc.get("site_id", ""))
            if not sid or sid in seen_ids:
                continue
            seen_ids.add(sid)
            meta_p = UNIVERSAL_SCENES_DIR / sid / "scene_meta.json"
            meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
            chm_st = meta.get("chm_stats", {})
            max_h = float(chm_st.get("corridor_max_m", meta.get("max_canopy_h_m", 16.0)))
            reg_items.append({
                "site_id": sid,
                "display_name": str(sc.get("display_name", meta.get("display_name", sid))),
                "county_name": str(sc.get("county_name", meta.get("county_name", "南平通用区域"))),
                "is_regional": True,
                "d_m": round(float(sc.get("d_m", meta.get("distance_m", 220.0))), 1),
                "dh_m": round(float(sc.get("dh_m", meta.get("dz_m", 20.0))), 1),
                "slope_deg": round(float(sc.get("slope_far_deg", meta.get("slope_deg_mean", 18.0))), 1),
                "max_canopy_h_m": round(max_h, 1),
                "slope_bin": str(sc.get("slope_bin", "通用区域")),
                "z_origin": round(float(meta.get("z_origin", 750.0)), 1),
                "n_real_flights": int(sc.get("n_real_flights", 0)),
                "terrain_tiers": meta.get("terrain_tiers", [meta.get("source", "Copernicus_30m_DEM")]),
                "chm_source": meta.get("chm_source", ""),
                "texture_source": meta.get("texture_source", ""),
                "radar_update": meta.get("radar_update", {}),
                "hd_dsm_used": meta.get("hd_dsm_used"),
                "empirical_field_data": meta.get("empirical_field_data"),
                "lon_lat_A": meta.get("lon_lat_A"),
                "lon_lat_B": meta.get("lon_lat_B"),
            })
        out = reg_items + out
    except Exception:
        pass
    _SITES_CACHE = out
    return out


def _bilinear_grid(grid: np.ndarray, x: float, y: float, x_min: float, x_max: float, y_min: float, y_max: float) -> float:
    ny, nx = grid.shape
    fx = float(np.clip((x - x_min) / max(x_max - x_min, 1e-6) * (nx - 1), 0.0, nx - 1.0001))
    fy = float(np.clip((y - y_min) / max(y_max - y_min, 1e-6) * (ny - 1), 0.0, ny - 1.0001))
    ix, iy = int(fx), int(fy)
    tx, ty = fx - ix, fy - iy
    v00 = float(grid[iy, ix])
    v10 = float(grid[iy, ix + 1])
    v01 = float(grid[iy + 1, ix])
    v11 = float(grid[iy + 1, ix + 1])
    return (1.0 - ty) * ((1.0 - tx) * v00 + tx * v10) + ty * ((1.0 - tx) * v01 + tx * v11)


def _build_scene3d_for_dir(
    sdir: Path,
    cache_key: str,
    bench_site_id: str,
    cache_store: Optional[Dict[str, Dict[str, Any]]] = None,
    extra_fields: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    store = _SCENE3D_CACHE if cache_store is None else cache_store
    if cache_key in store:
        return store[cache_key]
    meta = json.loads((sdir / "scene_meta.json").read_text(encoding="utf-8"))
    z_grid = np.load(sdir / "z_grid.npy").astype(np.float32)  # (ny, nx)
    chm_p = sdir / "chm_grid.npy"
    chm_grid = np.load(chm_p).astype(np.float32) if chm_p.exists() else np.zeros_like(z_grid)
    chm_1m_p = sdir / "chm_grid_1m.npy"
    bam_1m_p = sdir / "bamboo_mask_1m.npy"
    has_1m = chm_1m_p.exists()
    chm_1m = np.load(chm_1m_p).astype(np.float32) if has_1m else None
    bam_1m = np.load(bam_1m_p).astype(np.uint8) if bam_1m_p.exists() else None

    ny, nx = z_grid.shape
    x_min, x_max = float(meta["x_min"]), float(meta["x_max"])
    y_min, y_max = float(meta["y_min"]), float(meta["y_max"])
    pad_a = [float(v) for v in meta["pad_A"]]
    pad_b = [float(v) for v in meta["pad_B"]]
    z_origin = float(meta.get("z_origin", 750.0))

    # Populate up to 2,600 lush Meta-1m-CHM bamboo / broadleaf clumps, clearing Pad A/B & road corridor
    plants_list: List[List[float]] = []
    rng = np.random.default_rng(int(hashlib.sha256(bench_site_id.encode()).hexdigest()[:8], 16))

    def _keep_pt(px: float, py: float) -> bool:
        # Match the simulated pad clearing. There is no synthetic road at A.
        if min(math.dist((px, py), p[:2]) for p in (pad_a, pad_b)) <= 14.0:
            return False
        return True

    if has_1m and chm_1m is not None:
        ny1, nx1 = chm_1m.shape
        in_x0 = min(pad_a[0], pad_b[0]) - 75.0
        in_x1 = max(pad_a[0], pad_b[0]) + 95.0
        in_y0 = min(pad_a[1], pad_b[1]) - 78.0
        in_y1 = max(pad_a[1], pad_b[1]) + 78.0
        # Tiered jittered grid: ultra-dense around A-B corridor, medium mid-field, sparser border
        tiers = [
            (in_x0, in_x1, in_y0, in_y1, 5.2, 2.1, True),
            (x_min + 12.0, x_max - 12.0, y_min + 12.0, y_max - 12.0, 11.5, 4.6, False),
        ]
        for x0, x1, y0, y1, step, jit, is_inner in tiers:
            xs = np.arange(max(x_min + 8.0, x0), min(x_max - 8.0, x1), step)
            ys = np.arange(max(y_min + 8.0, y0), min(y_max - 8.0, y1), step)
            for gx in xs:
                for gy in ys:
                    if not is_inner and (in_x0 <= gx <= in_x1) and (in_y0 <= gy <= in_y1):
                        continue
                    px = float(gx + rng.uniform(-jit, jit))
                    py = float(gy + rng.uniform(-jit, jit))
                    if not _keep_pt(px, py):
                        continue
                    ci = int(np.clip(round((px - x_min) / max(x_max - x_min, 1.0) * (nx1 - 1)), 0, nx1 - 1))
                    ri = int(np.clip(round((py - y_min) / max(y_max - y_min, 1.0) * (ny1 - 1)), 0, ny1 - 1))
                    chm_h = float(chm_1m[ri, ci])
                    if chm_h < 2.6:
                        continue
                    is_bam = 1 if (bam_1m is None or int(bam_1m[ri, ci]) > 0 or rng.random() < 0.72) else 0
                    pz = _bilinear_grid(z_grid, px, py, x_min, x_max, y_min, y_max)
                    d_pad = min(math.dist((px, py), p[:2]) for p in (pad_a, pad_b))
                    ph = chm_h * min(1.0, (d_pad - 14.0) / 10.0)
                    if ph < 1.0:
                        continue
                    pr = round(ph * float(rng.uniform(0.62, 0.90)), 2)
                    # [x, y, z_ground, height_m, xy_scale_m, variant_idx]
                    plants_list.append([round(px, 2), round(py, 2), round(pz - 0.15, 2), round(ph, 2), pr, int(0 if is_bam and rng.random() < 0.55 else (1 if is_bam else 2))])
        if len(plants_list) > 2600:
            idx_sel = rng.choice(len(plants_list), size=2600, replace=False)
            plants_list = [plants_list[int(i)] for i in idx_sel]
    else:
        # Fallback to 5m chm_grid
        xs_g = np.linspace(x_min, x_max, nx)
        ys_g = np.linspace(y_min, y_max, ny)
        cand = np.argwhere(chm_grid > 3.0)
        if len(cand) > 0:
            rng.shuffle(cand)
            for iy, ix in cand[:1800]:
                px = float(xs_g[ix] + rng.uniform(-2.2, 2.2))
                py = float(ys_g[iy] + rng.uniform(-2.2, 2.2))
                if not _keep_pt(px, py):
                    continue
                pz = float(z_grid[iy, ix])
                ph = float(np.clip(chm_grid[iy, ix], 3.5, 22.5))
                plants_list.append([round(px, 2), round(py, 2), round(pz - 0.15, 2), round(ph, 2), round(ph * 0.76, 2), int(rng.integers(0, 2))])

    # 2D valley corridor cross-section (Pad A -> Pad B) for mini-HUD profile
    # Display the raw canopy in planning mode, before virtual pad clearing.
    profile_chm = chm_1m if has_1m else chm_grid
    n_prof = max(80, int(math.ceil(math.dist(pad_a[:2], pad_b[:2]))) + 1)
    prof_s, prof_z, prof_chm = [], [], []
    dist = math.hypot(pad_b[0] - pad_a[0], pad_b[1] - pad_a[1])
    for i in range(n_prof):
        u = i / float(n_prof - 1)
        px = pad_a[0] + u * (pad_b[0] - pad_a[0])
        py = pad_a[1] + u * (pad_b[1] - pad_a[1])
        prof_s.append(round(u * dist, 1))
        prof_z.append(round(_bilinear_grid(z_grid, px, py, x_min, x_max, y_min, y_max), 2))
        prof_chm.append(round(_bilinear_grid(profile_chm, px, py, x_min, x_max, y_min, y_max), 2))

    benches = _load_benchmarks()
    data: Dict[str, Any] = {
        "site_id": bench_site_id,
        "x_min": x_min, "x_max": x_max,
        "y_min": y_min, "y_max": y_max,
        "nx": int(nx), "ny": int(ny),
        "z_origin": round(z_origin, 2),
        "pad_A": [round(v, 2) for v in pad_a],
        "pad_B": [round(v, 2) for v in pad_b],
        "distance_m": round(float(meta.get("distance_m", dist)), 1),
        "dz_m": round(float(meta.get("dz_m", pad_b[2] - pad_a[2])), 1),
        "slope_deg": round(float(meta.get("slope_deg_mean", 18.0)), 1),
        "z_grid": [round(float(v), 2) for v in z_grid.ravel()],
        "chm_grid": [round(float(v), 1) for v in chm_grid.ravel()],
        "plants": plants_list,
        "profile": {"resolution_m": 1 if has_1m else 5, "s": prof_s, "z": prof_z, "chm": prof_chm},
        "benchmarks": benches.get(bench_site_id, {
            "n_real_flights": 0, "real_lap_s_med": 135.0, "real_load_kg_med": 78.0,
            "real_pph_est": 342.0, "rl_target_swing_deg": 15.0, "rl_target_clr_m": 8.0,
        }),
    }
    if extra_fields:
        data.update(extra_fields)
    store[cache_key] = data
    return data


def build_scene3d(site_id: str) -> Dict[str, Any]:
    if site_id in _SCENE3D_CACHE:
        return _SCENE3D_CACHE[site_id]
    try:
        sdir = _resolve_base_site_dir(site_id)
    except ValueError:
        site_id = "A0009_S0026"
        if site_id in _SCENE3D_CACHE:
            return _SCENE3D_CACHE[site_id]
        sdir = (SCENES_DIR / site_id).resolve()
    return _build_scene3d_for_dir(sdir, site_id, site_id)


def build_dynamic_scene3d(scene_token: str) -> Dict[str, Any]:
    token = _validate_scene_token(scene_token)
    cache_key = f"dyn:{token}"
    if cache_key in _DYN_SCENE3D_CACHE:
        cached = _DYN_SCENE3D_CACHE[cache_key]
        base_sid = str(cached.get("base_site_id") or cached.get("site_id") or "")
        rh = _load_road_hist_meta(base_sid)
        out = dict(cached)
        out["roads_local"] = rh["roads_local"]
        out["hist_yards"] = rh["hist_yards"]
        out["hist_loading_spots"] = rh["hist_loading_spots"]
        return out
    dyn_dir = _resolve_dyn_dir(token)
    meta = json.loads((dyn_dir / "scene_meta.json").read_text(encoding="utf-8"))
    base_site_id = str(meta.get("base_site_id") or meta.get("site_id") or "")
    if not base_site_id:
        raise ValueError(f"动态场景缺少 base_site_id: {token}")
    data = _build_scene3d_for_dir(
        dyn_dir,
        cache_key,
        base_site_id,
        cache_store=_DYN_SCENE3D_CACHE,
        extra_fields={
            "base_site_id": base_site_id,
            "scene_token": token,
            "texture_url": f"/api/site/{base_site_id}/texture.jpg",
        },
    )
    if len(_DYN_SCENE3D_CACHE) > 64:
        oldest_k = next(iter(_DYN_SCENE3D_CACHE))
        if oldest_k != cache_key:
            _DYN_SCENE3D_CACHE.pop(oldest_k, None)
    rh = _load_road_hist_meta(base_site_id)
    out = dict(data)
    out["roads_local"] = rh["roads_local"]
    out["hist_yards"] = rh["hist_yards"]
    out["hist_loading_spots"] = rh["hist_loading_spots"]
    return out


def get_texture_jpg(site_id: str) -> bytes:
    if site_id in _TEX_CACHE:
        return _TEX_CACHE[site_id]
    sid = _validate_site_id(site_id)
    sdir = _resolve_base_site_dir(sid)
    tp = sdir / "texture_esri_z17.png"
    if not tp.exists():
        tp = sdir / "texture.png"
    im = Image.open(tp).convert("RGB")
    if im.width > 1280:
        im = im.resize((1280, int(im.height * 1280 / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=86, optimize=True)
    b = buf.getvalue()
    _TEX_CACHE[sid] = b
    return b


def _compute_radar_8sec(env: ZhushanSlingEnv, uav_pos: np.ndarray, yaw_deg: float) -> List[float]:
    """Compute 8-sector horizontal obstacle distance (relative to yaw) to nearby terrain/canopy."""
    out: List[float] = []
    tq = getattr(env, "_terrain_query", None)
    uz = float(uav_pos[2])
    if tq is None:
        return [30.0] * 8
    # Sector 0 = straight ahead, clockwise in top-down view (angle decreases by 45 deg)
    for k in range(8):
        ang_rad = math.radians(yaw_deg - k * 45.0)
        ca, sa = math.cos(ang_rad), math.sin(ang_rad)
        best = 30.0
        for r in (4.0, 8.0, 12.0, 17.0, 23.0, 29.0):
            qx = float(uav_pos[0]) + r * ca
            qy = float(uav_pos[1]) + r * sa
            try:
                ctop = float(tq.get_canopy_top_elevation(qx, qy))
            except Exception:
                ctop = -1e9
            if ctop > uz - 2.2:
                best = r
                break
        out.append(round(best, 1))
    return out


# ------------------------------------------------------------------ Live 500 Hz MuJoCo Game Session
class GameSimSession:
    """Runs a real 500 Hz MuJoCo ZhushanSlingEnv supporting Manual + AeroLift v2.2 RL + V5."""

    def __init__(self, loop: asyncio.AbstractEventLoop, out_q: asyncio.Queue):
        self.loop = loop
        self.out_q = out_q
        self._lock = threading.Lock()
        self._stop_ev = threading.Event()
        self._pause_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.control_mode: str = "manual"  # "manual" | "rl_v22" | "v5"
        self.manual_vel = [0.0, 0.0, 0.0]
        self.manual_yaw_deg = 0.0
        self.pending_hook_toggle = False
        self.pending_jettison = False
        self.pending_reset_sortie = False
        self.wind_ms = 3.0
        self.gust_amp_ms = 0.85
        self.payload_kg = 85.0
        self.anti_swing = True
        self.sim_speed = 1.0

    def _send(self, msg: Dict[str, Any]) -> None:
        def _put():
            try:
                if self.out_q.full():
                    try:
                        self.out_q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                self.out_q.put_nowait(msg)
            except Exception:
                pass
        try:
            self.loop.call_soon_threadsafe(_put)
        except RuntimeError:
            pass

    def stop(self) -> None:
        self._stop_ev.set()
        self._pause_ev.clear()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.5)
        self._thread = None

    def set_manual_input(self, vx: float, vy: float, vz: float, yaw_deg: float) -> None:
        with self._lock:
            self.manual_vel = [float(vx), float(vy), float(vz)]
            self.manual_yaw_deg = float(yaw_deg)

    def trigger_hook(self) -> None:
        with self._lock:
            self.pending_hook_toggle = True

    def trigger_jettison(self) -> None:
        with self._lock:
            self.pending_jettison = True

    def trigger_reset_sortie(self) -> None:
        with self._lock:
            self.pending_reset_sortie = True

    def set_mode(self, mode: str) -> None:
        if mode in ("manual", "rl_v22", "v5"):
            with self._lock:
                self.control_mode = mode

    def update_params(self, d: Dict[str, Any]) -> None:
        with self._lock:
            if "wind_ms" in d:
                self.wind_ms = float(np.clip(float(d["wind_ms"]), 0.0, 14.0))
                self.gust_amp_ms = round(0.28 * self.wind_ms, 2)
            if "payload_kg" in d:
                self.payload_kg = float(np.clip(float(d["payload_kg"]), 25.0, 130.0))
            if "anti_swing" in d:
                self.anti_swing = bool(d["anti_swing"])
            if "sim_speed" in d:
                self.sim_speed = float(np.clip(float(d["sim_speed"]), 0.25, 3.0))
            if "control_mode" in d and d["control_mode"] in ("manual", "rl_v22", "v5"):
                self.control_mode = str(d["control_mode"])

    def start(self, cfg: Dict[str, Any]) -> None:
        self.stop()
        self._stop_ev.clear()
        self._pause_ev.clear()
        raw_site_id = cfg.get("site_id")
        site_id = str(raw_site_id if raw_site_id is not None else "A0009_S0026")
        airframe = str(cfg.get("airframe", "T100S"))
        if airframe not in ("T70", "T100", "T100S", "Future120"):
            airframe = "T100S"
        raw_pad_a = cfg.get("pad_a_xy")
        raw_pad_b = cfg.get("pad_b_xy")
        raw_scene_token = cfg.get("scene_token")
        has_custom = (
            raw_pad_a is not None
            or raw_pad_b is not None
            or (raw_scene_token is not None and str(raw_scene_token) != "")
        )
        with self._lock:
            self.control_mode = str(cfg.get("control_mode", "manual"))
            self.wind_ms = float(cfg.get("wind_ms", 3.0))
            self.gust_amp_ms = round(0.28 * self.wind_ms, 2)
            self.payload_kg = float(cfg.get("payload_kg", 85.0))
            self.anti_swing = bool(cfg.get("anti_swing", True))
            self.manual_vel = [0.0, 0.0, 0.0]
            self.pending_hook_toggle = False
            self.pending_jettison = False
            self.pending_reset_sortie = False

        def _worker():
            env = None
            try:
                eff_site_id = site_id
                dyn_scene_dir: Optional[Path] = None
                dyn_scene_token: Optional[str] = None

                if has_custom:
                    if raw_scene_token is not None and str(raw_scene_token) != "":
                        dyn_scene_token = _validate_scene_token(raw_scene_token)
                        if raw_site_id is not None:
                            eff_site_id = _validate_site_id(raw_site_id)
                        dyn_scene_dir = _resolve_dyn_dir(dyn_scene_token)
                        dyn_meta = json.loads((dyn_scene_dir / "scene_meta.json").read_text(encoding="utf-8"))
                        if raw_site_id is not None and dyn_meta.get("base_site_id") != eff_site_id:
                            raise ValueError("场景与林班不一致，请重新选择")
                        if raw_site_id is None and dyn_meta.get("base_site_id"):
                            eff_site_id = str(dyn_meta["base_site_id"])
                        self._send({
                            "type": "status",
                            "state": "loading",
                            "message": f"正在加载 {eff_site_id} ({dyn_scene_token}) 500 Hz MuJoCo 物理引擎...",
                        })
                    else:
                        eff_site_id = _validate_site_id(eff_site_id)
                        pad_a_arg = _validate_xy(raw_pad_a, "pad_a_xy") if raw_pad_a is not None else None
                        pad_b_arg = _validate_xy(raw_pad_b, "pad_b_xy") if raw_pad_b is not None else None
                        self._send({
                            "type": "status",
                            "state": "loading",
                            "message": f"正在构建 {eff_site_id} 自定义起降点三维地形与 500 Hz MuJoCo 引擎...",
                        })
                        prep = prepare_dynamic_scene(eff_site_id, pad_a_arg, pad_b_arg)
                        dyn_scene_dir = Path(prep["scene_dir"])
                        dyn_scene_token = str(prep["scene_token"])
                else:
                    self._send({
                        "type": "status",
                        "state": "loading",
                        "message": f"正在加载 {eff_site_id} 500 Hz MuJoCo 物理引擎...",
                    })

                practice = cfg.get("practice") is True
                env_kwargs: Dict[str, Any] = dict(
                    backend="mujoco",
                    airframe=airframe,
                    scene_id=eff_site_id,
                    max_laps=8,
                    wind_ms=self.wind_ms,
                    gust_amp_ms=self.gust_amp_ms,
                    env_preset="v2.6_onboard",
                    canopy_aware_clearance=True,
                    strict_canopy_collision=False,
                    swing_violation_deg=35.0,
                    dwell_calibration="empirical_f10_7",
                    calibrate_cable_dynamics=True,
                    enable_signal_occlusion=True,
                    include_signal_obs=True,
                    enable_rc_link_model=True,
                    anti_swing=self.anti_swing,
                    anti_swing_mode="zv2_active",
                    bundle_mass_sigma_kg=0.0 if practice else 7.0,
                    seed=42,
                )
                if dyn_scene_dir is not None:
                    env_kwargs["scene_dir"] = str(dyn_scene_dir)
                else:
                    try:
                        _bdir = _resolve_base_site_dir(eff_site_id)
                        if _bdir.parent == UNIVERSAL_SCENES_DIR.resolve():
                            env_kwargs["scene_dir"] = str(_bdir)
                    except Exception:
                        pass

                if practice:
                    env_kwargs["payload_kg"] = float(np.clip(self.payload_kg, 25, 120))
                env = ZhushanSlingEnv(**env_kwargs)
                if practice and (not math.isfinite(self.payload_kg) or not 25 <= self.payload_kg <= env.cap_kg):
                    raise ValueError("载重超出仿真机型范围")
                env._defer_lap_decision = True
                obs, info = env.reset(seed=42)
                m, d = env._model, env._data
                assert m is not None and d is not None

                cable_body_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"sling_seg_{i}") for i in range(8)]
                hook_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "sling_hook")
                bundle_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "bamboo_bundle")
                uav_bid = env._uav_body_id

                pol_v5 = V5BaselinePolicy()
                pol_v22 = AeroLiftV22Policy(
                    weights_path=_V22_WEIGHTS,
                    enable_shield=True, enable_ctrl_20hz=True,
                ) if (_HAS_V22 and _V22_WEIGHTS.exists()) else pol_v5
                site_info = env.get_site_info()
                pol_v5.reset(site_info)
                try:
                    pol_v22.reset(site_info)
                except Exception:
                    pol_v22 = pol_v5

                pad_a = env._pad_A_pos.copy()
                pad_b = env._pad_B_pos.copy()
                z_origin = float(env.scene_meta.get("z_origin", 750.0))
                x_min = float(env.scene_meta.get("x_min", -220.0)) + 16.0
                x_max = float(env.scene_meta.get("x_max", 410.0)) - 16.0
                y_min = float(env.scene_meta.get("y_min", -220.0)) + 16.0
                y_max = float(env.scene_meta.get("y_max", 220.0)) - 16.0
                heading_ab = math.degrees(math.atan2(pad_b[1] - pad_a[1], pad_b[0] - pad_a[0]))

                with self._lock:
                    self.manual_yaw_deg = heading_ab

                def _init_airborne():
                    q_adr = env._uav_qpos_adr
                    d.qpos[q_adr + 0] = pad_a[0]
                    d.qpos[q_adr + 1] = pad_a[1]
                    d.qpos[q_adr + 2] = pad_a[2] + 16.0
                    d.qvel[:] = 0.0
                    mujoco.mj_forward(m, d)
                    # A practice flight starts its clock at the initial hover.
                    env._t_s = 0.0 if practice else 1.2
                    env._phase = "CRUISE_OUT"

                if self.control_mode == "manual":
                    _init_airborne()

                home_xyz = [float(pad_a[0]), float(pad_a[1]), float(pad_a[2] + 16.0)]
                manual_laps = 0
                manual_profit = 0.0
                lap_start_t = float(env._t_s)
                lap_max_swing = 0.0
                lap_min_clr = 99.0
                max_swing_session = 0.0
                min_clr_session = 99.0
                canopy_brush_cnt = 0
                prev_in_brush = False
                lap_history: List[Dict[str, Any]] = []
                smooth_vel = np.zeros(3, dtype=np.float64)
                auto_yaw_deg = heading_ab
                energy_wh = 0.0
                zero_act = np.zeros(4, dtype=np.float32)

                toast_msg = "就绪！WASD 前后左右 · Space/Shift 升降 · Q/E 转向 · H 挂钩/卸货 · P 切 AI 自动飞"
                toast_id = 1

                meta_msg: Dict[str, Any] = {
                    "type": "session_meta",
                    "site_id": eff_site_id,
                    "airframe": airframe,
                    "z_origin": round(z_origin, 1),
                    "pad_A": [round(float(x), 2) for x in pad_a],
                    "pad_B": [round(float(x), 2) for x in pad_b],
                    "home_xyz": [round(v, 2) for v in home_xyz],
                    "physics_hz": round(1.0 / m.opt.timestep),
                    "version": "2.6",
                    "env_preset": getattr(env, "env_preset", "v2.6_onboard"),
                    "payload_physics_regime": getattr(env, "payload_physics_regime", "t100s_v25_real"),
                    "anti_swing_mode": getattr(env, "anti_swing_mode", "zv2_active"),
                    "god_view_lookahead": bool(getattr(env, "god_view_lookahead", False)),
                    "radar_jump_filter": bool(getattr(env, "radar_jump_filter", True)),
                    "alt_limit_regime": getattr(env, "alt_limit_regime", "empirical_t100s_2026_gen3"),
                    "radar_surface": env._radar_surface_mode_active(),
                    "cop30": bool(env._terrain_query.has_cop30_ground),
                    "policy_available": pol_v22 is not pol_v5,
                    "planned_kg": float(env._m_payload_kg),
                    "heading_ab_deg": round(heading_ab, 1),
                    "cap_kg": float(env._spec["cap_kg"]),
                }
                if dyn_scene_token is not None:
                    meta_msg["scene_token"] = dyn_scene_token
                self._send(meta_msg)
                self._send({"type": "status", "state": "running", "message": "500 Hz MuJoCo 实时运行中"})

                last_mode = self.control_mode
                step_dt_wall = 0.05  # 20 Hz game tick

                while not self._stop_ev.is_set():
                    if self._pause_ev.is_set():
                        time.sleep(0.05)
                        continue
                    t_loop = time.perf_counter()

                    with self._lock:
                        mode = self.control_mode
                        mvx, mvy, mvz = self.manual_vel
                        myaw = self.manual_yaw_deg
                        do_hook = self.pending_hook_toggle
                        do_jettison = self.pending_jettison
                        do_reset = self.pending_reset_sortie
                        self.pending_hook_toggle = False
                        self.pending_jettison = False
                        self.pending_reset_sortie = False
                        w_ms = self.wind_ms
                        g_ms = self.gust_amp_ms
                        q_set = self.payload_kg
                        as_on = self.anti_swing
                        spd = self.sim_speed

                    if do_reset:
                        obs, info = env.reset(seed=42)
                        pol_v5.reset(site_info)
                        pol_v22.reset(site_info)
                        if mode == "manual":
                            _init_airborne()
                        manual_laps = 0
                        manual_profit = 0.0
                        lap_start_t = float(env._t_s)
                        lap_max_swing = 0.0
                        lap_min_clr = 99.0
                        max_swing_session = 0.0
                        min_clr_session = 99.0
                        canopy_brush_cnt = 0
                        prev_in_brush = False
                        lap_history.clear()
                        smooth_vel[:] = 0.0
                        energy_wh = 0.0
                        with self._lock:
                            self.manual_yaw_deg = heading_ab
                        toast_id += 1
                        toast_msg = "航次已重置！满电就绪，起飞点 A 悬停 16m"

                    # Apply live hot-params
                    if env._config is not None:
                        env._config.wind_speed_ms = w_ms
                        env._config.gust_amp_ms = g_ms
                        env._config.control_mode = "anti_swing" if as_on else "baseline"
                    env.wind_ms = w_ms
                    env.gust_amp_ms = g_ms
                    env.anti_swing = as_on
                    if env._wind_field is not None:
                        env._wind_field.base_speed_ms = w_ms
                        env._wind_field.gust_amp_ms = g_ms

                    uav_pos, uav_quat, uav_vel, _ = env._get_uav_state()
                    dist_a = float(math.hypot(uav_pos[0] - pad_a[0], uav_pos[1] - pad_a[1]))
                    dist_b = float(math.hypot(uav_pos[0] - pad_b[0], uav_pos[1] - pad_b[1]))
                    alt_a = float(uav_pos[2] - pad_a[2])
                    alt_b = float(uav_pos[2] - pad_b[2])

                    if mode != last_mode:
                        smooth_vel[:] = uav_vel[:3]
                        if mode == "manual":
                            env._phase = "CRUISE_BACK" if env._is_loaded else "CRUISE_OUT"
                            toast_id += 1
                            toast_msg = "已切回手动 RC 控制（WASD + 虚拟摇杆）"
                        else:
                            env._external_ctrl = None
                            # Switching between AI policies must not restart hook/release dwell.
                            if last_mode == "manual":
                                env._phase = "CLIMB_CRUISE_TO_A" if env._is_loaded else "CRUISE_TO_B"
                                if env._is_loaded and env._last_clearance_m < 5.0 and dist_b < dist_a:
                                    # Lift before cruise when taking over immediately after attachment.
                                    env._phase = "LIFT_OFF_B"
                                env._phase_t = 0.0
                                env._ref_pos = uav_pos.copy()
                                env._ref_vel = uav_vel.copy()
                                env._ref_acc[:] = 0.0
                                env._cur_target_pos = (pad_a if env._is_loaded else pad_b).copy()
                                obs = env._get_mujoco_obs()
                                auto_yaw_deg = myaw
                            toast_id += 1
                            toast_msg = "AeroLift v2.2 RL 接管自动飞行！" if mode == "rl_v22" else "V5 理性飞手接管飞行！"
                        last_mode = mode

                    # Emergency Jettison (`弃绳` button)
                    if do_jettison:
                        if env._is_loaded:
                            if env._hook_weld_id >= 0:
                                d.eq_active[env._hook_weld_id] = 0
                            env._is_loaded = False
                            env._m_eff = env._m_unloaded_kg
                            env._stage_next_bundle()
                            toast_id += 1
                            toast_msg = "已执行应急弃绳！载荷已脱离，返航吊点 B 重新挂钩"
                        else:
                            toast_id += 1
                            toast_msg = "当前为空钩状态，无需弃绳"

                    # Hook / Release [H] action
                    if do_hook and mode == "manual":
                        if not env._is_loaded:
                            if dist_b < 24.0 and alt_b < 32.0:
                                hook_pos = d.xpos[hook_bid].copy()
                                q_sl = slice(env._bundle_qpos_adr, env._bundle_qpos_adr + 7)
                                v_sl = slice(env._bundle_dof_adr, env._bundle_dof_adr + 6)
                                cap_kg = float(env._spec["cap_kg"])
                                q_use = float(np.clip(q_set, 25.0, cap_kg))
                                env._apply_payload_mass(q_use)
                                env._m_eff = env._m_loaded_kg
                                d.qpos[q_sl] = np.array([hook_pos[0], hook_pos[1], hook_pos[2] - 0.55, 1.0, 0.0, 0.0, 0.0])
                                d.qvel[v_sl] = 0.0
                                if env._ground_rest_weld_id >= 0:
                                    d.eq_active[env._ground_rest_weld_id] = 0
                                if env._hook_weld_id >= 0:
                                    d.eq_active[env._hook_weld_id] = 1
                                mujoco.mj_forward(m, d)
                                env._is_loaded = True
                                toast_id += 1
                                toast_msg = f"挂钩成功！起吊 {q_use:.0f} kg 毛竹，稳摆飞回装货点 A！"
                            else:
                                toast_id += 1
                                toast_msg = f"距吊点 B {dist_b:.0f} m（需水平 <24m 且高 <32m 才能挂钩）"
                        elif practice and not (dist_a < 26.0 and alt_a < 34.0):
                            # The pilot can move out of range between the HUD prompt and the command.
                            toast_id += 1
                            toast_msg = "请靠近 A 再卸竹，当前仍保持挂钩"
                        else:
                            if env._hook_weld_id >= 0:
                                d.eq_active[env._hook_weld_id] = 0
                            kg_done = float(env._m_payload_kg)
                            env._is_loaded = False
                            env._m_eff = env._m_unloaded_kg
                            if not practice:
                                env._stage_next_bundle()
                            if dist_a < 26.0 and alt_a < 34.0:
                                manual_laps += 1
                                rev = (env.rev_yuan_per_ton if practice else 164.48) * (kg_done / 1000.0)
                                manual_profit += rev
                                dur_lap = max(1.0, float(env._t_s) - lap_start_t)
                                lap_history.append({
                                    "lap": manual_laps,
                                    "dur_s": round(dur_lap, 1),
                                    "payload_kg": round(kg_done, 1),
                                    "max_swing": round(lap_max_swing, 1),
                                    "min_clr": round(lap_min_clr if lap_min_clr < 90 else 0.0, 1),
                                    "rev_yuan": round(rev, 2),
                                })
                                lap_start_t = float(env._t_s)
                                lap_max_swing = 0.0
                                lap_min_clr = 99.0
                                toast_id += 1
                                toast_msg = f"第 {manual_laps} 趟交付成功！+{rev:.1f} 元（{kg_done:.0f} kg，用时 {dur_lap:.0f}s）"
                            else:
                                toast_id += 1
                                toast_msg = f"空中脱钩！未到装货点 A（距 {dist_a:.0f}m），未计入收入"

                    act_step = zero_act
                    if mode == "manual":
                        if env._phase in ("TAKEOFF_A", "DESCEND_B", "HOOK_DWELL", "SETTLE_RELEASE_A", "RETURN_A_SWAP"):
                            env._phase = "CRUISE_BACK" if env._is_loaded else "CRUISE_OUT"
                        # Soft exponential velocity filtering (feels like real DJI GPS/RTK braking!)
                        target_v = np.array([mvx, mvy, mvz], dtype=np.float64)
                        # Soft boundary pushback so player stays cleanly inside FABDEM terrain patch
                        if uav_pos[0] < x_min and target_v[0] < 0:
                            target_v[0] = 0.0
                        if uav_pos[0] > x_max and target_v[0] > 0:
                            target_v[0] = 0.0
                        if uav_pos[1] < y_min and target_v[1] < 0:
                            target_v[1] = 0.0
                        if uav_pos[1] > y_max and target_v[1] > 0:
                            target_v[1] = 0.0
                        # Soft ground floor
                        if float(env._last_clearance_m) < 2.2 and target_v[2] < 0:
                            target_v[2] = 0.8
                        smooth_vel = 0.65 * smooth_vel + 0.35 * target_v
                        env._external_ctrl = {"vel_cmd_xyz": [float(smooth_vel[0]), float(smooth_vel[1]), float(smooth_vel[2])]}
                    else:
                        pol = pol_v22 if mode == "rl_v22" else pol_v5
                        rt_obs = {
                            "obs": obs.copy(), "t_s": float(env._t_s), "lap": int(env._lap_idx),
                            "phase": str(env._phase), "uav_pos": obs[0:3].copy(), "uav_vel": obs[3:6].copy(),
                            "rel_target_xyz": obs[6:9].copy(), "bundle_rel_xyz": obs[9:12].copy(),
                            "swing_deg": float(obs[12]), "tension_N": float(obs[13]),
                            "clearance_m": float(obs[14]), "soc_pct": float(obs[15]),
                            "power_kw": float(obs[16]), "is_loaded": bool(obs[17] >= 0.5),
                            "wind_vec_xyz": obs[19:22].copy(),
                        }
                        ctrl = pol.step_control(rt_obs) if hasattr(pol, "step_control") else None
                        if ctrl is not None and "residual_action" in ctrl:
                            act_step = np.asarray(ctrl["residual_action"], dtype=np.float32).reshape(4)
                            env._external_ctrl = None
                        else:
                            env._external_ctrl = ctrl

                    obs, _, terminated, truncated, info = env.step(act_step)
                    # The final control tick can be shorter than 50 ms. Read actual battery integration.
                    energy_wh = float(info["energy_wh"])
                    total_laps = manual_laps + len(env._laps_summary)
                    practice_done = practice and total_laps >= 1

                    # A one-trip exercise ends on release. Do not start the next climb.
                    if not practice and mode != "manual" and info.get("lap_completed") and env._pending_lap_decision and not (terminated or truncated):
                        pol = pol_v22 if mode == "rl_v22" else pol_v5
                        lo = env._build_lap_obs()
                        lo["wind_ms"] = w_ms
                        lo["gust_amp_ms"] = g_ms
                        plan = pol.plan_next_lap(lo)
                        env._apply_lap_plan(plan)

                    if (terminated or truncated) and not practice_done:
                        if mode == "manual" and not practice:
                            if env._soc_pct < 10.5 and env._propulsion is not None:
                                env._soc_pct = 99.0
                                env._propulsion.soc_pct = 99.0
                                toast_id += 1
                                toast_msg = "电量见底触发紧急换电！已自动满电续航"
                        else:
                            self._send({
                                "laps": manual_laps + len(env._laps_summary),
                                "type": "status", "state": "finished",
                                "message": f"AI 自主仿真结束：{manual_laps + len(env._laps_summary)} 趟，余电 {env._soc_pct:.1f}%，按 [R] 重开或 [P] 切手动继续飞",
                            })
                            break

                    uav_p = d.xpos[uav_bid]
                    # Report distances and action availability at the pose shown by this frame.
                    dist_a = math.hypot(uav_p[0] - pad_a[0], uav_p[1] - pad_a[1])
                    dist_b = math.hypot(uav_p[0] - pad_b[0], uav_p[1] - pad_b[1])
                    alt_a = float(uav_p[2] - pad_a[2])
                    alt_b = float(uav_p[2] - pad_b[2])
                    uav_q = d.xquat[uav_bid]
                    _, _, uav_v, _ = env._get_uav_state()
                    vxy_now = float(math.hypot(uav_v[0], uav_v[1]))

                    # Smooth autonomous heading tracking!
                    if mode == "manual":
                        show_yaw = myaw
                    else:
                        if vxy_now > 1.2:
                            tgt_yaw = math.degrees(math.atan2(uav_v[1], uav_v[0]))
                        else:
                            tgt_yaw = heading_ab if not env._is_loaded else (heading_ab + 180.0) % 360.0
                        diff = (tgt_yaw - auto_yaw_deg + 180.0) % 360.0 - 180.0
                        auto_yaw_deg = (auto_yaw_deg + 0.14 * diff) % 360.0
                        show_yaw = auto_yaw_deg

                    # Session & lap safety tracking
                    swg = float(env._last_swing_deg)
                    c_clr = float(env._last_canopy_clearance_m)
                    lap_max_swing = max(lap_max_swing, swg)
                    max_swing_session = max(max_swing_session, swg)
                    if (not env._is_loaded and dist_b > 16.0 and dist_a > 16.0) or (env._is_loaded and dist_a > 16.0 and dist_b > 16.0):
                        lap_min_clr = min(lap_min_clr, c_clr)
                        min_clr_session = min(min_clr_session, c_clr)
                        in_brush = c_clr < 0.0
                        if in_brush and not prev_in_brush:
                            canopy_brush_cnt += 1
                        prev_in_brush = in_brush
                    else:
                        prev_in_brush = False

                    cable_pts = [[round(float(uav_p[0]), 2), round(float(uav_p[1]), 2), round(float(uav_p[2] - 0.55), 2)]]
                    for bid in cable_body_ids:
                        if bid >= 0:
                            bp = d.xpos[bid]
                            cable_pts.append([round(float(bp[0]), 2), round(float(bp[1]), 2), round(float(bp[2]), 2)])
                    hp = d.xpos[hook_bid]
                    cable_pts.append([round(float(hp[0]), 2), round(float(hp[1]), 2), round(float(hp[2]), 2)])
                    bun_p = d.xpos[bundle_bid]
                    bun_q = d.xquat[bundle_bid]

                    load_anchor = bun_p if env._is_loaded else hp
                    cable_dist = float(np.linalg.norm(np.asarray(load_anchor) - np.asarray(uav_p)))
                    radar_8 = _compute_radar_8sec(env, uav_p, show_yaw)

                    cum_prof = manual_profit + float(env._cum_profit_yuan)
                    if practice_done and manual_laps:
                        # Same single-trip net revenue definition as the environment's automatic release.
                        cum_prof -= env.w_time_yuan_h * (env._t_s / 3600.0)
                        cum_prof -= env.c_elec_yuan_kwh * (energy_wh / 1000.0)
                    pph = cum_prof / max(float(env._t_s) / 3600.0, 1e-3) if cum_prof > 0 else 0.0

                    # Extract signal occlusion metrics cleanly
                    rtk_code = 2 if (obs.size < 26 or obs[22] > 0.7) else (1 if obs[22] > 0.3 else 0)
                    rtk_lbl = "FIX" if rtk_code == 2 else ("FLOAT" if rtk_code == 1 else "SINGLE")
                    sat_cnt = int(round(float(info.get("sat_cnt", obs[23] * 25.0 if obs.size >= 26 else 21))))
                    sky_occ = round(float(info.get("sky_occlusion_frac", obs[24] if obs.size >= 26 else 0.15)), 2)
                    rc_bars = 4 if rtk_code == 2 else (3 if rtk_code == 1 else 2)

                    frame = {
                        "type": "frame",
                        "t": round(float(env._t_s), 2),
                        "mode": mode,
                        "phase": "MANUAL" if mode == "manual" else str(env._phase),
                        "uav_xyz": [round(float(uav_p[0]), 2), round(float(uav_p[1]), 2), round(float(uav_p[2]), 2)],
                        "uav_quat": [round(float(uav_q[0]), 4), round(float(uav_q[1]), 4), round(float(uav_q[2]), 4), round(float(uav_q[3]), 4)],
                        "uav_euler_deg": [round(float(np.degrees(v)), 2) for v in quat_wxyz_to_euler_zyx(uav_q)],
                        "uav_roll_deg": round(float(np.degrees(quat_wxyz_to_euler_zyx(uav_q)[0])), 2),
                        "uav_pitch_deg": round(float(np.degrees(quat_wxyz_to_euler_zyx(uav_q)[1])), 2),
                        "uav_yaw_deg": round(float(np.degrees(quat_wxyz_to_euler_zyx(uav_q)[2])), 2),
                        "uav_vel": [round(float(uav_v[0]), 2), round(float(uav_v[1]), 2), round(float(uav_v[2]), 2)],
                        "yaw_deg": round(show_yaw, 1),
                        "cable_pts": cable_pts,
                        "hook_xyz": [round(float(hp[0]), 2), round(float(hp[1]), 2), round(float(hp[2]), 2)],
                        "bundle_xyz": [round(float(bun_p[0]), 2), round(float(bun_p[1]), 2), round(float(bun_p[2]), 2)],
                        "bundle_quat": [round(float(bun_q[0]), 4), round(float(bun_q[1]), 4), round(float(bun_q[2]), 4), round(float(bun_q[3]), 4)],
                        "is_loaded": bool(env._is_loaded),
                        "payload_kg": round(float(env._m_payload_kg if env._is_loaded else 0.0), 1),
                        "swing_deg": round(swg, 1),
                        "cable_dist_m": round(cable_dist, 1),
                        "tension_N": round(float(env._last_tension_N), 0),
                        "clearance_m": round(float(env._last_clearance_m), 1),
                        "canopy_clr_m": round(c_clr, 1),
                        "canopy_h_m": round(float(env._last_canopy_h_m), 1),
                        "aircraft_agl_m": round(env._last_uav_agl_m, 1),
                        "radar_obs_m": round(env._last_radar_obs_m, 1),
                        "radar_locked": bool(env._last_radar_locked),
                        "cop30_agl_m": round(env._last_uav_agl_cop30_m, 1),
                        "radar_weight": round(env._last_radar_surface_weight, 3),
                        "agl_m": round(max(0.0, float(env._last_clearance_m)), 1),
                        "rel_h_home": round(float(uav_p[2] - home_xyz[2]), 1),
                        "asl_m": round(z_origin + float(uav_p[2]), 1),
                        "soc_pct": round(float(env._soc_pct), 1),
                        "power_kw": round(float(obs[16]), 2),
                        "energy_wh": round(energy_wh, 1),
                        "wind_vec": [round(float(obs[19]), 2), round(float(obs[20]), 2), round(float(obs[21]), 2)],
                        "rtk_state": rtk_lbl,
                        "rtk_code": rtk_code,
                        "sat_cnt": sat_cnt,
                        "sky_occ": sky_occ,
                        "rc_bars": rc_bars,
                        "radar_8sec": radar_8,
                        "laps": total_laps,
                        "profit_yuan": round(cum_prof, 1),
                        "profit_per_hour": round(pph, 1),
                        "dist_a": round(dist_a, 1),
                        "alt_a": round(alt_a, 1),
                        "dist_b": round(dist_b, 1),
                        "alt_b": round(alt_b, 1),
                        "dist_h": round(float(math.hypot(uav_p[0] - home_xyz[0], uav_p[1] - home_xyz[1])), 1),
                        "can_hook": bool((not env._is_loaded) and dist_b < 24.0 and alt_b < 32.0),
                        "can_drop": bool(env._is_loaded and dist_a < 26.0 and alt_a < 34.0),
                        "max_swing_session": round(max_swing_session, 1),
                        "min_clr_session": round(min_clr_session if min_clr_session < 90 else c_clr, 1),
                        "canopy_brush_cnt": canopy_brush_cnt,
                        "lap_history": lap_history[-6:],
                        "toast_id": toast_id,
                        "toast": toast_msg,
                    }
                    self._send(frame)
                    if practice_done:
                        self._send({"type": "status", "state": "finished", "laps": total_laps,
                                    "message": "本趟已完成卸竹"})
                        break

                    elapsed = time.perf_counter() - t_loop
                    sleep_s = max(0.002, (step_dt_wall / max(spd, 0.25)) - elapsed)
                    time.sleep(sleep_s)

            except (ValueError, FileNotFoundError) as exc:
                self._send({"type": "status", "state": "error", "message": str(exc)})
            except Exception as exc:
                self._send({"type": "status", "state": "error", "message": f"仿真异常: {exc}"})
            finally:
                if env is not None:
                    try:
                        env.close()
                    except Exception:
                        pass

        self._thread = threading.Thread(target=_worker, name="aerolift-3d-sim-v23", daemon=True)
        self._thread.start()


# ------------------------------------------------------------------ Routes
@app.get("/", response_class=HTMLResponse)
async def serve_game() -> HTMLResponse:
    p = STATIC_DIR / "fpv_game.html"
    return HTMLResponse(p.read_text(encoding="utf-8"))


@app.get("/ai", response_class=HTMLResponse)
@app.get("/ai-pads", response_class=HTMLResponse)
async def serve_game_ai() -> HTMLResponse:
    p = STATIC_DIR / "fpv_game_ai.html"
    if not p.is_file():
        return HTMLResponse(
            "<html><body><h3>fpv_game_ai.html 尚未部署</h3></body></html>",
            status_code=404,
        )
    return HTMLResponse(p.read_text(encoding="utf-8"))


@app.get("/legacy", response_class=HTMLResponse)
async def serve_legacy() -> HTMLResponse:
    p = STATIC_DIR / "index.html"
    return HTMLResponse(p.read_text(encoding="utf-8"))


@app.get("/static/{filename}")
async def serve_static(filename: str):
    p = (STATIC_DIR / filename).resolve()
    if not str(p).startswith(str(STATIC_DIR.resolve())) or not p.exists():
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(p)


@app.get("/api/health")
async def api_health() -> JSONResponse:
    return JSONResponse({
        "ok": True,
        "version": "2.6",
        "engine": "Zhushan v2.6 1:1 DJI RC Plus + 500 Hz MuJoCo (v2.6_onboard)",
        "env_preset": "v2.6_onboard",
        "payload_physics_regime": "t100s_v25_real",
        "anti_swing_mode": "zv2_active",
        "god_view_lookahead": False,
        "backends": ["mujoco", "reduced"],
        "has_v22_rl": bool(_HAS_V22 and _V22_WEIGHTS.exists()),
        "has_bamboo_meshes": bool(get_bamboo_meshes()["variants"]),
        "n_sites": len(load_sites_manifest()),
        "ai_pad_selector": _has_ai_pad_selector(),
        "nanping_suitability": True,
    })


@app.post("/api/ai/recommend_pads")
async def api_ai_recommend_pads(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"detail": "请求体必须是合法 JSON"}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"detail": "请求体必须是 JSON 对象"}, status_code=400)

    try:
        site_id = _validate_site_id(body.get("site_id"))
        mode = body.get("mode", "auto")
        if not isinstance(mode, str) or mode not in ("auto", "fix_b", "fix_a", "joint"):
            raise ValueError(f"非法的推荐模式 mode: {mode!r}，允许值: auto / fix_b / fix_a / joint")

        top_k = body.get("top_k", 5)
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not (1 <= top_k <= 10):
            raise ValueError(f"top_k 必须是 1..10 的整数，收到: {top_k!r}")

        raw_a = body.get("pad_a_xy")
        raw_b = body.get("pad_b_xy")
        pad_a_xy = list(_validate_xy(raw_a, "pad_a_xy")) if raw_a is not None else None
        pad_b_xy = list(_validate_xy(raw_b, "pad_b_xy")) if raw_b is not None else None

        constraints = body.get("constraints")
        if constraints is not None:
            if not isinstance(constraints, dict):
                raise ValueError("constraints 必须是 JSON 对象或 null")
            if "prefer" in constraints and constraints["prefer"] is not None:
                pref = constraints["prefer"]
                if not isinstance(pref, str) or pref not in _ALLOWED_PREFER:
                    raise ValueError(
                        f"非法的偏好 constraints.prefer: {pref!r}，"
                        f"允许值: {' / '.join(_ALLOWED_PREFER)}"
                    )
            if "max_road_dist_m" in constraints and constraints["max_road_dist_m"] is not None:
                mrd = constraints["max_road_dist_m"]
                if isinstance(mrd, bool):
                    raise ValueError("constraints.max_road_dist_m 必须是有限数值，不能为布尔值")
                try:
                    mrd_f = float(mrd)
                except (TypeError, ValueError):
                    raise ValueError(f"constraints.max_road_dist_m 必须是有限数值，收到: {mrd!r}")
                if not math.isfinite(mrd_f) or mrd_f <= 0.0:
                    raise ValueError(f"constraints.max_road_dist_m 必须是正有限数值，收到: {mrd!r}")
            for ck, cv in constraints.items():
                if isinstance(cv, (int, float)) and not isinstance(cv, bool):
                    if not math.isfinite(float(cv)):
                        raise ValueError(f"constraints.{ck} 包含非有限数值")
    except ValueError as exc:
        return JSONResponse({"detail": str(exc)}, status_code=400)

    rec_fn = _get_recommend_pads_fn()
    if rec_fn is None:
        return JSONResponse(
            {"detail": "AI 起降点推荐算法模块 (zhushan_env.ai_pad_selector) 当前不可用"},
            status_code=503,
        )

    try:
        result = await asyncio.to_thread(
            functools.partial(
                rec_fn,
                site_id=site_id,
                mode=mode,
                pad_a_xy=pad_a_xy,
                pad_b_xy=pad_b_xy,
                constraints=constraints,
                top_k=top_k,
                scenes_dir=_resolve_base_site_dir(site_id).parent,
            )
        )
        if isinstance(result, dict):
            resp = dict(result)
            if not isinstance(resp.get("roads_local"), list):
                resp["roads_local"] = []
            if not isinstance(resp.get("hist_yards"), list):
                resp["hist_yards"] = []
            if not isinstance(resp.get("hist_loading_spots"), list):
                resp["hist_loading_spots"] = []
            return JSONResponse(resp)
        return JSONResponse(result)
    except ValueError as exc:
        return JSONResponse({"detail": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"detail": f"AI 起降点推荐计算失败: {exc}"}, status_code=500)


@app.post("/api/ai/prepare_scene")
async def api_ai_prepare_scene(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"detail": "请求体必须是合法 JSON"}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"detail": "请求体必须是 JSON 对象"}, status_code=400)

    try:
        site_id = _validate_site_id(body.get("site_id"))
        raw_a = body.get("pad_a_xy")
        raw_b = body.get("pad_b_xy")
        pad_a_xy = _validate_xy(raw_a, "pad_a_xy") if raw_a is not None else None
        pad_b_xy = _validate_xy(raw_b, "pad_b_xy") if raw_b is not None else None
        prep = await asyncio.to_thread(prepare_dynamic_scene, site_id, pad_a_xy, pad_b_xy)
        scene3d = await asyncio.to_thread(build_dynamic_scene3d, prep["scene_token"])
    except ValueError as exc:
        return JSONResponse({"detail": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"detail": f"动态场景构建失败: {exc}"}, status_code=500)

    resp = dict(prep)
    resp["scene3d"] = scene3d
    resp["texture_url"] = f"/api/site/{site_id}/texture.jpg"
    return JSONResponse(resp)


@app.get("/api/ai/scene3d/{scene_token}")
async def api_ai_scene3d(scene_token: str) -> JSONResponse:
    try:
        data = await asyncio.to_thread(build_dynamic_scene3d, scene_token)
    except (ValueError, FileNotFoundError) as exc:
        return JSONResponse({"detail": str(exc)}, status_code=404)
    except Exception as exc:
        return JSONResponse({"detail": f"加载动态 3D 场景失败: {exc}"}, status_code=500)
    return JSONResponse(data)


@app.get("/api/sites")
async def api_sites() -> JSONResponse:
    return JSONResponse({"sites": load_sites_manifest()})


@app.get("/api/ai/dikou_overview")
async def api_ai_dikou_overview() -> JSONResponse:
    try:
        from zhushan_env.universal_region_builder import get_dikou_township_overview
        data = await asyncio.to_thread(get_dikou_township_overview)
        return JSONResponse(data)
    except Exception as exc:
        return JSONResponse({"detail": f"迪口镇区域总览加载失败: {exc}"}, status_code=500)


@app.post("/api/ai/build_region")
async def api_ai_build_region(request: Request) -> JSONResponse:
    global _SITES_CACHE
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"detail": "请求体必须是合法 JSON"}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"detail": "请求体必须是 JSON 对象"}, status_code=400)
    try:
        lon_a = float(body["lon_a"])
        lat_a = float(body["lat_a"])
        lon_b = float(body["lon_b"]) if body.get("lon_b") not in (None, "") else None
        lat_b = float(body["lat_b"]) if body.get("lat_b") not in (None, "") else None
        if not (math.isfinite(lon_a) and math.isfinite(lat_a)):
            raise ValueError("lon_a / lat_a 必须为有限数值")
        if (lon_b is None) != (lat_b is None):
            raise ValueError("lon_b 与 lat_b 必须同时填写或同时留空")
        if lon_b is not None and not (math.isfinite(lon_b) and math.isfinite(lat_b)):
            raise ValueError("lon_b / lat_b 必须为有限数值")
        pad_margin_m = float(body.get("pad_margin_m", 220.0))
        pad_margin_m = float(max(160.0, min(320.0, pad_margin_m)))
        name = str(body.get("name") or "").strip()[:60] or None
        county_name = str(body.get("county_name") or "").strip()[:40] or None
        fuse_radar = bool(body.get("fuse_radar", True))
        fuse_local_dsm = bool(body.get("fuse_local_dsm", True))
        force_rebuild = bool(body.get("force_rebuild", False))
        raw_sid = body.get("site_id")
        site_id = None
        if raw_sid:
            s_clean = str(raw_sid).strip()
            if not _SAFE_SITE_ID_RE.fullmatch(s_clean):
                raise ValueError(f"非法的 site_id: {raw_sid!r}")
            site_id = s_clean
    except KeyError as exc:
        return JSONResponse({"detail": f"缺少必填字段: {exc}"}, status_code=400)
    except (TypeError, ValueError) as exc:
        return JSONResponse({"detail": str(exc)}, status_code=400)

    try:
        from zhushan_env.universal_region_builder import build_universal_region_scene
        res = await asyncio.to_thread(
            functools.partial(
                build_universal_region_scene,
                lon_a=lon_a,
                lat_a=lat_a,
                lon_b=lon_b,
                lat_b=lat_b,
                site_id=site_id,
                name=name,
                county_name=county_name,
                pad_margin_m=pad_margin_m,
                fuse_radar=fuse_radar,
                fuse_local_dsm=fuse_local_dsm,
                force_rebuild=force_rebuild,
            )
        )
        sid = str(res["site_id"])
        _SITES_CACHE = None
        _SCENE3D_CACHE.pop(sid, None)
        _TEX_CACHE.pop(sid, None)
        res["sites"] = load_sites_manifest()
        return JSONResponse(res)
    except ValueError as exc:
        return JSONResponse({"detail": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"detail": f"通用区域三维场景构建失败: {exc}"}, status_code=500)


@app.post("/api/ai/los_analysis")
async def api_ai_los_analysis(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"detail": "请求体必须是合法 JSON"}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"detail": "请求体必须是 JSON 对象"}, status_code=400)
    try:
        site_id = _validate_site_id(body.get("site_id"))
        sdir = _resolve_base_site_dir(site_id)
        meta = json.loads((sdir / "scene_meta.json").read_text(encoding="utf-8"))
        pad_a_xy = _validate_xy(body["pad_a_xy"], "pad_a_xy") if body.get("pad_a_xy") is not None else tuple(meta["pad_A"][:2])
        pad_b_xy = _validate_xy(body["pad_b_xy"], "pad_b_xy") if body.get("pad_b_xy") is not None else tuple(meta["pad_B"][:2])
        pilot_h_m = float(body.get("pilot_h_m", 2.0))
        drone_agl_m = float(body.get("drone_agl_m", 12.0))
        payload_kg = float(body.get("payload_kg", 75.0))
    except ValueError as exc:
        return JSONResponse({"detail": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"detail": f"参数错误: {exc}"}, status_code=400)
    try:
        from zhushan_env.universal_region_builder import analyze_corridor_los_and_relay
        res = await asyncio.to_thread(
            analyze_corridor_los_and_relay,
            sdir, pad_a_xy, pad_b_xy, pilot_h_m, drone_agl_m, payload_kg,
        )
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"detail": f"通信视线分析失败: {exc}"}, status_code=500)


@app.get("/api/ai/offline_dikou_pack.zip")
async def api_ai_offline_dikou_zip() -> Response:
    from fastapi.responses import FileResponse
    zp = SIM_ROOT / "outputs" / "offline_dikou_pack" / "迪口镇离线吊运装卸点规划_20261229.zip"
    if not zp.is_file():
        return JSONResponse({"detail": "迪口镇离线包尚未生成完毕"}, status_code=404)
    return FileResponse(path=str(zp), media_type="application/zip", filename="迪口镇离线吊运装卸点规划_20261229.zip")


@app.get("/api/assets/bamboo_meshes.json")
async def api_bamboo_meshes() -> JSONResponse:
    return JSONResponse(get_bamboo_meshes(), headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/site/{site_id}/scene3d")
async def api_scene3d(site_id: str) -> JSONResponse:
    return JSONResponse(build_scene3d(site_id))


@app.get("/api/site/{site_id}/texture.jpg")
async def api_texture(site_id: str) -> Response:
    try:
        content = get_texture_jpg(site_id)
    except (ValueError, FileNotFoundError) as exc:
        return JSONResponse({"detail": str(exc)}, status_code=404)
    return Response(content=content, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})



# ---------------- Nanping Bamboo Suitability, Economics & Live v2.6 Simulation ----------------
def _get_np_engine():
    from zhushan_env.nanping_suitability import get_nanping_engine
    return get_nanping_engine()


@app.get("/nanping", response_class=HTMLResponse)
@app.get("/suitability", response_class=HTMLResponse)
async def serve_nanping_suitability() -> HTMLResponse:
    p = STATIC_DIR / "nanping_suitability.html"
    if not p.is_file():
        return HTMLResponse("<h1>Nanping suitability UI not found</h1>", status_code=404)
    return HTMLResponse(p.read_text(encoding="utf-8"))


@app.get("/api/nanping/overview")
async def api_nanping_overview(request: Request) -> JSONResponse:
    try:
        eng = _get_np_engine()
        res = await asyncio.to_thread(eng.get_overview, dict(request.query_params))
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"ok": False, "detail": f"南平适宜度总览加载失败: {exc}"}, status_code=500)


@app.get("/api/nanping/layer/{layer}.png")
async def api_nanping_layer(layer: str, request: Request) -> Response:
    if layer not in ("suitability", "mode", "profit", "bamboo", "d_pad", "hillshade", "roads"):
        return JSONResponse({"detail": f"不支持的图层: {layer}"}, status_code=400)
    try:
        eng = _get_np_engine()
        png = await asyncio.to_thread(eng.render_layer_png, layer, dict(request.query_params))
        return Response(content=png, media_type="image/png", headers={"Cache-Control": "public, max-age=300"})
    except Exception as exc:
        return JSONResponse({"detail": f"图层渲染失败: {exc}"}, status_code=500)


@app.post("/api/nanping/inspect")
async def api_nanping_inspect(request: Request) -> JSONResponse:
    try:
        body = await request.json()
        lon = float(body["lon"])
        lat = float(body["lat"])
        params = body.get("params") if isinstance(body.get("params"), dict) else None
    except Exception as exc:
        return JSONResponse({"ok": False, "detail": f"请求参数非法: {exc}"}, status_code=400)
    try:
        eng = _get_np_engine()
        res = await asyncio.to_thread(eng.inspect_point, lon, lat, params)
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"ok": False, "detail": f"点位查询失败: {exc}"}, status_code=500)


@app.post("/api/nanping/simulate")
async def api_nanping_simulate(request: Request) -> JSONResponse:
    try:
        body = await request.json()
        lon = float(body["lon"])
        lat = float(body["lat"])
        params = body.get("params") if isinstance(body.get("params"), dict) else None
        wind_ms = float(body.get("wind_ms", 3.0))
        sim_mode = str(body.get("sim_mode", "fast"))
        raw_pad_a = body.get("custom_pad_a")
        custom_pad_a = (float(raw_pad_a[0]), float(raw_pad_a[1])) if isinstance(raw_pad_a, (list, tuple)) and len(raw_pad_a) == 2 else None
    except Exception as exc:
        return JSONResponse({"ok": False, "detail": f"仿真参数非法: {exc}"}, status_code=400)
    try:
        eng = _get_np_engine()
        res = await asyncio.to_thread(eng.simulate_point_v26, lon, lat, params, wind_ms, sim_mode, custom_pad_a)
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"ok": False, "detail": f"v2.6 仿真试吊失败: {exc}"}, status_code=500)


@app.get("/api/nanping/scene_texture/{scene_token}.jpg")
async def api_nanping_scene_texture(scene_token: str) -> Response:
    try:
        tok = _validate_scene_token(scene_token)
        eng = _get_np_engine()
        jpg = await asyncio.to_thread(eng.get_scene_texture_jpg, tok)
        return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})
    except (ValueError, FileNotFoundError) as exc:
        return JSONResponse({"detail": str(exc)}, status_code=404)
    except Exception as exc:
        return JSONResponse({"detail": f"场景贴图加载失败: {exc}"}, status_code=500)


@app.websocket("/ws/sim")
async def ws_sim(ws: WebSocket) -> None:
    await ws.accept()
    loop = asyncio.get_running_loop()
    out_q: asyncio.Queue = asyncio.Queue(maxsize=4)
    session = GameSimSession(loop=loop, out_q=out_q)

    async def _sender():
        try:
            while True:
                msg = await out_q.get()
                await ws.send_json(msg)
        except Exception:
            pass

    send_task = asyncio.create_task(_sender())
    try:
        while True:
            raw = await ws.receive_text()
            msg = json.loads(raw)
            cmd = str(msg.get("cmd", "")).lower()
            if cmd == "start":
                session.start(msg)
            elif cmd == "manual_input":
                session.set_manual_input(
                    float(msg.get("vx", 0.0)),
                    float(msg.get("vy", 0.0)),
                    float(msg.get("vz", 0.0)),
                    float(msg.get("yaw_deg", 0.0)),
                )
            elif cmd == "toggle_hook":
                session.trigger_hook()
            elif cmd == "jettison":
                session.trigger_jettison()
            elif cmd == "reset_sortie":
                session.trigger_reset_sortie()
            elif cmd == "set_mode":
                session.set_mode(str(msg.get("mode", "manual")))
            elif cmd == "update_params":
                session.update_params(msg)
            elif cmd == "pause":
                session._pause_ev.set()
            elif cmd == "resume":
                session._pause_ev.clear()
            elif cmd == "stop":
                session.stop()
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        session.stop()
        send_task.cancel()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8795)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
