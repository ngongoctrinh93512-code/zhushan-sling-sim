"""AI Intelligent Takeoff/Landing Pad Selector (v2.1) for Zhushan 500 Hz MuJoCo Simulation.

Pure standard-library + NumPy implementation (<1s import, <2.5s per call on CPU).
v2.1 upgrades v1 terrain/canopy/economy/signal scoring with real vectorized road surface
proximity (`d_any_grid`, `d_hard_grid`, `near_rx_grid`, `near_ry_grid`) and historical
takeoff/landing yard anchoring (`hist_yards`, `endpoint_yards`, `hist_loading_spots`),
explicit road-shoulder & yard-neighborhood candidate seeding, road-aligned 64x64 heatmap,
and graceful degradation when road/history cache is absent.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

SIM_ROOT: Path = Path(os.environ.get("ZHUSHAN_SIM_ROOT", "/data/bamboo_mujoco_sim"))
DEFAULT_SCENES_DIR: Path = SIM_ROOT / "zhushan_env" / "scenes_20"
DEFAULT_ROAD_HIST_DIR: Path = SIM_ROOT / "outputs" / "ai_pad_road_hist"

VALID_MODES = ("auto", "fix_b", "fix_a", "joint")
VALID_PREFERS = ("balanced", "flat", "economy", "signal", "road", "history")

EDGE_MARGIN_M: float = 12.0
ABS_MIN_DIST_M: float = 20.0
NMS_RADIUS_M: float = 32.0
HEATMAP_N: int = 64
MAX_SCENE_CACHE: int = 24
MAX_ROAD_HIST_CACHE: int = 24
ROAD_INVALID_SENTINEL_M: float = 990.0

_PREFER_WEIGHTS: Dict[str, Dict[str, float]] = {
    "balanced": {
        "slope": 0.15,
        "flatness": 0.10,
        "canopy": 0.10,
        "economy": 0.10,
        "signal": 0.07,
        "road": 0.28,
        "history": 0.20,
    },
    "road": {
        "slope": 0.15,
        "flatness": 0.10,
        "canopy": 0.09,
        "economy": 0.09,
        "signal": 0.05,
        "road": 0.42,
        "history": 0.10,
    },
    "history": {
        "slope": 0.13,
        "flatness": 0.09,
        "canopy": 0.08,
        "economy": 0.08,
        "signal": 0.05,
        "road": 0.17,
        "history": 0.40,
    },
    "flat": {
        "slope": 0.28,
        "flatness": 0.24,
        "canopy": 0.10,
        "economy": 0.08,
        "signal": 0.06,
        "road": 0.14,
        "history": 0.10,
    },
    "economy": {
        "slope": 0.12,
        "flatness": 0.08,
        "canopy": 0.10,
        "economy": 0.36,
        "signal": 0.08,
        "road": 0.16,
        "history": 0.10,
    },
    "signal": {
        "slope": 0.13,
        "flatness": 0.08,
        "canopy": 0.14,
        "economy": 0.09,
        "signal": 0.32,
        "road": 0.14,
        "history": 0.10,
    },
}

# Piecewise-linear knots for road surface distance scoring (meters -> 0..100)
_ROAD_DIST_XP = np.array(
    [0.0, 0.99, 1.5, 4.0, 6.0, 11.0, 15.0, 22.0, 30.0, 35.0, 40.0, 50.0, 60.0, 80.0, 100.0, 160.0, 300.0, 999.0],
    dtype=np.float64,
)
_ROAD_DIST_FP = np.array(
    [68.0, 72.0, 88.0, 99.5, 100.0, 100.0, 97.5, 93.5, 85.0, 68.0, 54.0, 36.0, 24.0, 13.0, 6.0, 2.5, 0.5, 0.0],
    dtype=np.float64,
)

# Piecewise-linear knots for historical yard distance decay (meters -> 0..100 before heat scaling)
_HIST_DIST_XP = np.array(
    [0.0, 25.0, 40.0, 50.0, 65.0, 80.0, 120.0, 180.0, 300.0, 600.0],
    dtype=np.float64,
)
_HIST_DIST_FP = np.array(
    [100.0, 99.0, 88.0, 79.0, 68.0, 58.0, 38.0, 18.0, 8.0, 2.0],
    dtype=np.float64,
)

_AZIMUTH_DIRS: Tuple[Tuple[float, float], ...] = tuple(
    (math.cos(math.radians(a)), math.sin(math.radians(a)))
    for a in (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)
)
_RING_3M_OFFSETS: Tuple[Tuple[float, float], ...] = tuple(
    (float(ox), float(oy)) for ox in (-3.0, 0.0, 3.0) for oy in (-3.0, 0.0, 3.0)
)
_YARD_RING_ANGLES: np.ndarray = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False, dtype=np.float64)
_YARD_RING_RADII: Tuple[float, ...] = (5.0, 12.0, 20.0, 28.0)
_SHOULDER_OFFSETS_M: Tuple[float, ...] = (4.5, 8.0, 12.0, 18.0, 24.0)

# Bounded LRU caches keyed by resolved paths + mtime_ns
_SCENE_CACHE: "OrderedDict[Tuple[str, int, int], Dict[str, Any]]" = OrderedDict()
_ROAD_HIST_CACHE: "OrderedDict[Tuple[str, str, int, int, int, int], Dict[str, Any]]" = OrderedDict()


# ---------------------------------------------------------------------------
# Validation & Scene / Cache Resolution
# ---------------------------------------------------------------------------


def _get_sim_root() -> Path:
    env_root = os.environ.get("ZHUSHAN_SIM_ROOT")
    if env_root:
        return Path(env_root)
    return SIM_ROOT


def _get_default_scenes_dir() -> Path:
    env_root = os.environ.get("ZHUSHAN_SIM_ROOT")
    if env_root:
        return Path(env_root) / "zhushan_env" / "scenes_20"
    return DEFAULT_SCENES_DIR


def _resolve_road_hist_dir(
    site_id: str,
    scenes_dir: Optional[Union[str, Path]] = None,
    road_hist_dir: Optional[Union[str, Path]] = None,
) -> Path:
    if road_hist_dir is not None:
        return Path(road_hist_dir)
    if scenes_dir is not None:
        try:
            derived = Path(scenes_dir).resolve().parent.parent / "outputs" / "ai_pad_road_hist"
            if (derived / f"{site_id}.json").is_file() or (derived / f"{site_id}.npz").is_file():
                return derived
        except Exception:
            pass
    env_root = os.environ.get("ZHUSHAN_SIM_ROOT")
    if env_root:
        return Path(env_root) / "outputs" / "ai_pad_road_hist"
    return DEFAULT_ROAD_HIST_DIR


def _lookup_in_manifest(manifest_path: Path, site_id: str) -> Optional[Path]:
    if not manifest_path.is_file():
        return None
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    items = raw.get("sites", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
    for item in items:
        if not isinstance(item, dict):
            continue
        if str(item.get("site_id", item.get("scene_id", ""))) == site_id:
            sdir_str = item.get("scene_dir")
            if sdir_str:
                cand = Path(sdir_str)
                if (cand / "scene_meta.json").is_file():
                    return cand
    return None


def _resolve_scene_dir(site_id: str, scenes_dir: Optional[Union[str, Path]] = None) -> Path:
    if not isinstance(site_id, str) or not site_id.strip():
        raise ValueError("site_id 必须为非空字符串")
    sid = site_id.strip()
    if "/" in sid or "\\" in sid or ".." in sid:
        raise ValueError(f"非法 site_id: {site_id!r}")

    checked: List[str] = []
    if scenes_dir is not None:
        base = Path(scenes_dir)
        cand = base / sid
        checked.append(str(cand))
        if (cand / "scene_meta.json").is_file():
            return cand
        from_manifest = _lookup_in_manifest(base / "manifest_20sites.json", sid)
        if from_manifest is not None:
            return from_manifest

    default_base = _get_default_scenes_dir()
    cand_default = default_base / sid
    if str(cand_default) not in checked:
        checked.append(str(cand_default))
    if (cand_default / "scene_meta.json").is_file():
        return cand_default
    from_default_manifest = _lookup_in_manifest(default_base / "manifest_20sites.json", sid)
    if from_default_manifest is not None:
        return from_default_manifest

    raise ValueError(f"未找到场景 site_id='{sid}'（已检查: {', '.join(checked)}）")


def _parse_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        raise ValueError(f"参数 {name} 必须为数值类型，收到: {type(val).__name__}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"参数 {name} 必须为有限数值，收到: {val!r}")
    return f


def _parse_constraints(constraints: Optional[dict]) -> Dict[str, Any]:
    if constraints is None:
        raw: Dict[str, Any] = {}
    elif isinstance(constraints, dict):
        raw = constraints
    else:
        raise ValueError(f"constraints 必须为 dict 或 None，收到: {type(constraints).__name__}")

    def _get_num(key: str, default: float) -> float:
        if key not in raw or raw[key] is None:
            return default
        return _parse_finite_float(raw[key], f"constraints.{key}")

    max_slope_deg = _get_num("max_slope_deg", 18.0)
    if max_slope_deg < 0.0 or max_slope_deg > 90.0:
        raise ValueError(f"constraints.max_slope_deg 必须在 [3, 30] 合理范围内，收到: {max_slope_deg}")
    max_slope_deg = float(min(30.0, max(3.0, max_slope_deg)))

    min_dist_m = _get_num("min_dist_m", 80.0)
    max_dist_m = _get_num("max_dist_m", 420.0)
    if min_dist_m <= 0.0 or max_dist_m <= 0.0:
        raise ValueError("constraints.min_dist_m 与 max_dist_m 必须为正数")
    min_dist_m = float(max(ABS_MIN_DIST_M, min_dist_m))
    if min_dist_m > max_dist_m:
        raise ValueError(
            f"constraints.min_dist_m ({min_dist_m}) 不能大于 max_dist_m ({max_dist_m})"
        )

    payload_kg = _get_num("payload_kg", 72.0)
    if payload_kg < 0.0 or payload_kg > 250.0:
        raise ValueError(f"constraints.payload_kg 必须在 [0, 250] kg 范围内，收到: {payload_kg}")

    max_road_dist_m = _get_num("max_road_dist_m", 35.0)
    if max_road_dist_m <= 0.0 or max_road_dist_m > 300.0:
        raise ValueError(f"constraints.max_road_dist_m 必须在 [10, 80] 合理范围内，收到: {max_road_dist_m}")
    max_road_dist_m = float(min(80.0, max(10.0, max_road_dist_m)))

    prefer_raw = raw.get("prefer", "balanced")
    if prefer_raw is None:
        prefer = "balanced"
    elif isinstance(prefer_raw, str) and prefer_raw in VALID_PREFERS:
        prefer = prefer_raw
    else:
        raise ValueError(f"constraints.prefer 非法: {prefer_raw!r}，可选值: {list(VALID_PREFERS)}")

    return {
        "max_slope_deg": max_slope_deg,
        "min_dist_m": min_dist_m,
        "max_dist_m": max_dist_m,
        "payload_kg": payload_kg,
        "max_road_dist_m": max_road_dist_m,
        "prefer": prefer,
        "field_priority": raw.get("field_priority") is True,
    }


def _parse_xy(
    xy: Any,
    name: str,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> Optional[Tuple[float, float]]:
    if xy is None:
        return None
    if isinstance(xy, (str, bytes, dict)):
        raise ValueError(f"{name} 必须为长度为 2 的坐标序列 [x, y]")
    try:
        seq = list(xy)
    except TypeError as exc:
        raise ValueError(f"{name} 必须为长度为 2 的坐标序列 [x, y]") from exc
    if len(seq) != 2:
        raise ValueError(f"{name} 必须包含恰好 2 个坐标 [x, y]，收到长度 {len(seq)}")
    x = _parse_finite_float(seq[0], f"{name}[0]")
    y = _parse_finite_float(seq[1], f"{name}[1]")
    if x < x_min or x > x_max or y < y_min or y > y_max:
        raise ValueError(
            f"{name}=({x:.2f}, {y:.2f}) 超出场景范围 "
            f"x∈[{x_min:.1f}, {x_max:.1f}], y∈[{y_min:.1f}, {y_max:.1f}]"
        )
    return (x, y)


def _parse_top_k(top_k: Any) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)):
        raise ValueError(f"top_k 必须为 1~10 的整数，收到: {top_k!r}")
    k = int(top_k)
    if k < 1 or k > 10:
        raise ValueError(f"top_k 必须在 1..10 之间，收到: {k}")
    return k


# ---------------------------------------------------------------------------
# Bilinear Grid Utilities (exact contract alignment)
# ---------------------------------------------------------------------------


def _bilinear_scalar(
    grid: np.ndarray,
    x: float,
    y: float,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> float:
    ny, nx = grid.shape
    fx = (x - x_min) / max(x_max - x_min, 1e-9) * (nx - 1)
    fy = (y - y_min) / max(y_max - y_min, 1e-9) * (ny - 1)
    fx = min(max(fx, 0.0), float(nx - 1))
    fy = min(max(fy, 0.0), float(ny - 1))
    ix = min(int(math.floor(fx)), nx - 2)
    iy = min(int(math.floor(fy)), ny - 2)
    tx = fx - ix
    ty = fy - iy
    v00 = float(grid[iy, ix])
    v10 = float(grid[iy, ix + 1])
    v01 = float(grid[iy + 1, ix])
    v11 = float(grid[iy + 1, ix + 1])
    return (1.0 - ty) * ((1.0 - tx) * v00 + tx * v10) + ty * ((1.0 - tx) * v01 + tx * v11)


def _bilinear_array(
    grid: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> np.ndarray:
    ny, nx = grid.shape
    fx = np.clip((xs - x_min) / max(x_max - x_min, 1e-9) * (nx - 1), 0.0, float(nx - 1))
    fy = np.clip((ys - y_min) / max(y_max - y_min, 1e-9) * (ny - 1), 0.0, float(ny - 1))
    ix = np.minimum(np.floor(fx).astype(np.int64), nx - 2)
    iy = np.minimum(np.floor(fy).astype(np.int64), ny - 2)
    tx = fx - ix
    ty = fy - iy
    v00 = grid[iy, ix]
    v10 = grid[iy, ix + 1]
    v01 = grid[iy + 1, ix]
    v11 = grid[iy + 1, ix + 1]
    return (1.0 - ty) * ((1.0 - tx) * v00 + tx * v10) + ty * ((1.0 - tx) * v01 + tx * v11)


def _sample_nearest_road_vec(
    near_rx_grid: np.ndarray,
    near_ry_grid: np.ndarray,
    x: float,
    y: float,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> Optional[List[float]]:
    """Sample vector (rx - x, ry - y) pointing to nearest road pixel, avoiding medial-axis artifacts."""
    ny, nx = near_rx_grid.shape
    fx = min(max((x - x_min) / max(x_max - x_min, 1e-9) * (nx - 1), 0.0), float(nx - 1))
    fy = min(max((y - y_min) / max(y_max - y_min, 1e-9) * (ny - 1), 0.0), float(ny - 1))
    ix = min(int(math.floor(fx)), nx - 2)
    iy = min(int(math.floor(fy)), ny - 2)
    tx = fx - ix
    ty = fy - iy

    corners = (
        (float(near_rx_grid[iy, ix]), float(near_ry_grid[iy, ix])),
        (float(near_rx_grid[iy, ix + 1]), float(near_ry_grid[iy, ix + 1])),
        (float(near_rx_grid[iy + 1, ix]), float(near_ry_grid[iy + 1, ix])),
        (float(near_rx_grid[iy + 1, ix + 1]), float(near_ry_grid[iy + 1, ix + 1])),
    )
    finite_corners = [(rx, ry) for rx, ry in corners if math.isfinite(rx) and math.isfinite(ry)]
    if not finite_corners:
        return None

    if len(finite_corners) == 4:
        rx0, ry0 = corners[0]
        spread = max(math.hypot(rx - rx0, ry - ry0) for rx, ry in corners[1:])
        if spread <= 15.0:
            rx_val = (1.0 - ty) * ((1.0 - tx) * corners[0][0] + tx * corners[1][0]) + ty * (
                (1.0 - tx) * corners[2][0] + tx * corners[3][0]
            )
            ry_val = (1.0 - ty) * ((1.0 - tx) * corners[0][1] + tx * corners[1][1]) + ty * (
                (1.0 - tx) * corners[2][1] + tx * corners[3][1]
            )
            if math.isfinite(rx_val) and math.isfinite(ry_val):
                return [round(float(rx_val - x), 2), round(float(ry_val - y), 2)]

    # Medial axis / partial-NaN fallback: pick the finite corner whose road pixel is closest to (x, y)
    best_rx, best_ry = min(finite_corners, key=lambda p: (p[0] - x) ** 2 + (p[1] - y) ** 2)
    return [round(float(best_rx - x), 2), round(float(best_ry - y), 2)]


def _sliding_window_2d(arr: np.ndarray, win: int) -> np.ndarray:
    pad = win // 2
    padded = np.pad(arr, ((pad, pad), (pad, pad)), mode="edge")
    return np.lib.stride_tricks.sliding_window_view(padded, (win, win))


# ---------------------------------------------------------------------------
# Scene & Road/History Cache Loading
# ---------------------------------------------------------------------------


def _rasterize_plants_fallback(
    plants_path: Path,
    ny: int,
    nx: int,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> np.ndarray:
    chm = np.zeros((ny, nx), dtype=np.float64)
    if not plants_path.is_file():
        return chm
    try:
        plants = np.load(plants_path)
    except Exception:
        return chm
    if plants.ndim != 2 or plants.shape[0] == 0 or plants.shape[1] < 4:
        return chm
    px = plants[:, 0].astype(np.float64)
    py = plants[:, 1].astype(np.float64)
    ph = np.clip(plants[:, 3].astype(np.float64), 0.0, 40.0)
    ix = np.clip(np.round((px - x_min) / max(x_max - x_min, 1e-9) * (nx - 1)).astype(np.int64), 0, nx - 1)
    iy = np.clip(np.round((py - y_min) / max(y_max - y_min, 1e-9) * (ny - 1)).astype(np.int64), 0, ny - 1)
    np.maximum.at(chm, (iy, ix), ph)
    return chm


def _load_scene_bundle(sdir: Path) -> Dict[str, Any]:
    meta_path = sdir / "scene_meta.json"
    z_path = sdir / "z_grid.npy"
    if not meta_path.is_file() or not z_path.is_file():
        raise ValueError(f"场景目录缺少必要文件 (scene_meta.json / z_grid.npy): {sdir}")

    meta_mtime = meta_path.stat().st_mtime_ns
    z_mtime = z_path.stat().st_mtime_ns
    cache_key = (str(sdir.resolve()), meta_mtime, z_mtime)
    cached = _SCENE_CACHE.get(cache_key)
    if cached is not None:
        _SCENE_CACHE.move_to_end(cache_key)
        return cached

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        z_grid = np.load(z_path).astype(np.float64)
    except Exception as exc:
        raise ValueError(f"场景文件读取失败 ({sdir}): {exc}") from exc

    if z_grid.ndim != 2 or z_grid.shape[0] < 3 or z_grid.shape[1] < 3:
        raise ValueError(f"z_grid.npy 形状非法: {z_grid.shape}")
    if not np.all(np.isfinite(z_grid)):
        raise ValueError("z_grid.npy 包含 NaN 或 Inf，场景数据损坏")

    for req in ("x_min", "x_max", "y_min", "y_max", "pad_A", "pad_B"):
        if req not in meta:
            raise ValueError(f"scene_meta.json 缺少字段: {req}")

    ny, nx = z_grid.shape
    x_min = float(meta["x_min"])
    x_max = float(meta["x_max"])
    y_min = float(meta["y_min"])
    y_max = float(meta["y_max"])
    if not (x_max > x_min and y_max > y_min):
        raise ValueError("scene_meta.json 边界范围非法")

    dx = (x_max - x_min) / float(nx - 1)
    dy = (y_max - y_min) / float(ny - 1)

    # CHM 5m grid
    chm_path = sdir / "chm_grid.npy"
    has_chm = False
    if chm_path.is_file():
        try:
            chm_raw = np.load(chm_path).astype(np.float64)
            if chm_raw.shape == z_grid.shape:
                chm_grid = np.clip(np.nan_to_num(chm_raw, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 60.0)
                has_chm = True
            else:
                chm_grid = _rasterize_plants_fallback(
                    sdir / "bamboo_plants.npy", ny, nx, x_min, x_max, y_min, y_max
                )
        except Exception:
            chm_grid = np.zeros_like(z_grid)
    else:
        chm_grid = _rasterize_plants_fallback(
            sdir / "bamboo_plants.npy", ny, nx, x_min, x_max, y_min, y_max
        )
        has_chm = bool(np.any(chm_grid > 0.0))

    # Optional 1m CHM grid (kept compact in float32 for fine clearance evaluation)
    chm_1m: Optional[np.ndarray] = None
    chm_1m_path = sdir / "chm_grid_1m.npy"
    if chm_1m_path.is_file():
        try:
            arr1 = np.load(chm_1m_path)
            if arr1.ndim == 2 and arr1.shape[0] >= 10 and arr1.shape[1] >= 10:
                chm_1m = np.clip(
                    np.nan_to_num(arr1.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0),
                    0.0,
                    60.0,
                )
                has_chm = True
        except Exception:
            chm_1m = None

    # Coordinates of native 5m grid
    xs_1d = np.linspace(x_min, x_max, nx, dtype=np.float64)
    ys_1d = np.linspace(y_min, y_max, ny, dtype=np.float64)
    xx, yy = np.meshgrid(xs_1d, ys_1d)

    # Gradients & slope (exact match with site_library / scene_io)
    dz_dy, dz_dx = np.gradient(z_grid, dy, dx)
    slope_grid = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))

    # 3x3 and 5x5 local neighborhood stats
    slope_win3 = _sliding_window_2d(slope_grid, 3)
    slope_3x3_max = np.max(slope_win3, axis=(2, 3))
    slope_3x3_mean = np.mean(slope_win3, axis=(2, 3))

    # Exact +/-3m ring flatness across the full grid (matches site_library.pad_a_flatness_m)
    ring_stack = np.empty((len(_RING_3M_OFFSETS), ny, nx), dtype=np.float64)
    for k, (ox, oy) in enumerate(_RING_3M_OFFSETS):
        if ox == 0.0 and oy == 0.0:
            ring_stack[k] = z_grid
        else:
            ring_stack[k] = _bilinear_array(z_grid, xx + ox, yy + oy, x_min, x_max, y_min, y_max)
    flatness_3m_grid = np.max(ring_stack, axis=0) - np.min(ring_stack, axis=0)

    # 5x5 planar residual roughness (detrended local elevation std around local tangent plane)
    z_win5 = _sliding_window_2d(z_grid, 5)
    off5 = np.arange(-2, 3, dtype=np.float64)
    ox5, oy5 = np.meshgrid(off5 * dx, off5 * dy)
    z_plane_pred = (
        z_grid[:, :, None, None]
        + dz_dx[:, :, None, None] * ox5[None, None, :, :]
        + dz_dy[:, :, None, None] * oy5[None, None, :, :]
    )
    planar_resid_5x5 = np.sqrt(np.mean((z_win5 - z_plane_pred) ** 2, axis=(2, 3)))

    # Canopy neighborhood stats on 5m grid
    chm_win3 = _sliding_window_2d(chm_grid, 3)
    chm_win5 = _sliding_window_2d(chm_grid, 5)
    chm_3x3_mean = np.mean(chm_win3, axis=(2, 3))
    chm_3x3_max = np.max(chm_win3, axis=(2, 3))
    chm_5x5_mean = np.mean(chm_win5, axis=(2, 3))
    open_frac_5x5 = np.mean(chm_win5 < 2.0, axis=(2, 3))

    # 8-azimuth horizon + canopy sky-view occlusion proxy
    surface_obs = z_grid + 0.65 * chm_grid
    radii_m = (25.0, 60.0, 110.0)
    max_elev_sum = np.zeros((ny, nx), dtype=np.float64)
    for ux, uy in _AZIMUTH_DIRS:
        az_max = np.zeros((ny, nx), dtype=np.float64)
        for r_m in radii_m:
            z_far = _bilinear_array(
                surface_obs, xx + ux * r_m, yy + uy * r_m, x_min, x_max, y_min, y_max
            )
            elev_deg = np.degrees(np.arctan2(z_far - (z_grid + 2.0), r_m))
            az_max = np.maximum(az_max, elev_deg)
        max_elev_sum += az_max
    mean_horizon_deg = max_elev_sum / float(len(_AZIMUTH_DIRS))
    sky_view_grid = np.clip(100.0 * (1.0 - mean_horizon_deg / 36.0), 0.0, 100.0)

    # Interior valid mask (strictly >= 12m from boundary)
    interior_mask = (
        (xx >= x_min + EDGE_MARGIN_M)
        & (xx <= x_max - EDGE_MARGIN_M)
        & (yy >= y_min + EDGE_MARGIN_M)
        & (yy <= y_max - EDGE_MARGIN_M)
    )
    if not np.any(interior_mask):
        interior_mask = np.ones((ny, nx), dtype=bool)

    pad_a_meta = [float(meta["pad_A"][0]), float(meta["pad_A"][1])]
    pad_b_meta = [float(meta["pad_B"][0]), float(meta["pad_B"][1])]
    pad_a_z = float(meta["pad_A"][2]) if len(meta["pad_A"]) >= 3 else _bilinear_scalar(
        z_grid, pad_a_meta[0], pad_a_meta[1], x_min, x_max, y_min, y_max
    )
    pad_b_z = float(meta["pad_B"][2]) if len(meta["pad_B"]) >= 3 else _bilinear_scalar(
        z_grid, pad_b_meta[0], pad_b_meta[1], x_min, x_max, y_min, y_max
    )

    bundle = {
        "meta": meta,
        "x_min": x_min,
        "x_max": x_max,
        "y_min": y_min,
        "y_max": y_max,
        "nx": nx,
        "ny": ny,
        "dx": dx,
        "dy": dy,
        "z_grid": z_grid,
        "dz_dx": dz_dx,
        "dz_dy": dz_dy,
        "slope_grid": slope_grid,
        "slope_3x3_max": slope_3x3_max,
        "slope_3x3_mean": slope_3x3_mean,
        "flatness_3m_grid": flatness_3m_grid,
        "planar_resid_5x5": planar_resid_5x5,
        "chm_grid": chm_grid,
        "chm_1m": chm_1m,
        "has_chm": has_chm,
        "chm_3x3_mean": chm_3x3_mean,
        "chm_3x3_max": chm_3x3_max,
        "chm_5x5_mean": chm_5x5_mean,
        "open_frac_5x5": open_frac_5x5,
        "sky_view_grid": sky_view_grid,
        "surface_obs": surface_obs,
        "xx": xx,
        "yy": yy,
        "interior_mask": interior_mask,
        "default_pad_A": [pad_a_meta[0], pad_a_meta[1], pad_a_z],
        "default_pad_B": [pad_b_meta[0], pad_b_meta[1], pad_b_z],
    }

    _SCENE_CACHE[cache_key] = bundle
    while len(_SCENE_CACHE) > MAX_SCENE_CACHE:
        _SCENE_CACHE.popitem(last=False)
    return bundle


def _sanitize_json_list(items: Any) -> List[Dict[str, Any]]:
    """Ensure cached JSON list items are plain JSON-native Python types."""
    if not isinstance(items, list):
        return []
    out: List[Dict[str, Any]] = []
    for item in items:
        if isinstance(item, dict):
            out.append(json.loads(json.dumps(item)))
    return out


def _empty_road_hist(ny: int, nx: int) -> Dict[str, Any]:
    return {
        "available": False,
        "road_grid_available": False,
        "json_available": False,
        "d_any_grid": None,
        "d_hard_grid": None,
        "near_rx_grid": None,
        "near_ry_grid": None,
        "road_score_grid": np.full((ny, nx), 50.0, dtype=np.float64),
        "history_score_grid": np.full((ny, nx), 50.0, dtype=np.float64),
        "loading_score_grid": np.full((ny, nx), 50.0, dtype=np.float64),
        "roads_local": [],
        "hist_yards": [],
        "endpoint_yards": [],
        "hist_loading_spots": [],
        "yard_xy_n": [],
        "loading_xy_n": [],
        "default_padA_road_dist_m": None,
        "default_padB_road_dist_m": None,
        "n_hist_base_points": 0,
        "n_ground_takeoff_points": 0,
        "n_hist_far_points": 0,
        "has_hist_samples": False,
    }


def _score_road_arr(d_any: np.ndarray, d_hard: Optional[np.ndarray] = None) -> np.ndarray:
    """Smooth piecewise-linear road surface accessibility score (0..100)."""
    d_clean = np.where(np.isfinite(d_any), np.clip(d_any, 0.0, 999.0), 999.0)
    score = np.interp(d_clean, _ROAD_DIST_XP, _ROAD_DIST_FP)
    if d_hard is not None:
        dh_clean = np.where(np.isfinite(d_hard), np.clip(d_hard, 0.0, 999.0), 999.0)
        # Subtle tie-breaker (+0..1.5) when point is right along a paved/hardened road
        hard_bonus = np.where(
            (d_clean >= 1.5) & (dh_clean <= 25.0) & (dh_clean <= d_clean + 5.0),
            np.clip((25.0 - dh_clean) / 25.0 * 1.5, 0.0, 1.5),
            0.0,
        )
        score = score + hard_bonus
    return np.clip(score, 0.0, 100.0)


def _score_history_points_arr(
    xs: np.ndarray,
    ys: np.ndarray,
    yard_xy_n: Sequence[Tuple[float, float, int]],
) -> np.ndarray:
    """Vectorized history-yard affinity score (0..100); returns neutral 50 if no yards exist."""
    if not yard_xy_n:
        return np.full_like(xs, 50.0, dtype=np.float64)
    best = np.zeros_like(xs, dtype=np.float64)
    log_ref = math.log1p(60.0)
    for yx, yy, n_pts in yard_xy_n:
        d = np.hypot(xs - yx, ys - yy)
        d_score = np.interp(d, _HIST_DIST_XP, _HIST_DIST_FP)
        heat = 0.78 + 0.22 * min(1.0, math.log1p(max(1, int(n_pts))) / log_ref)
        best = np.maximum(best, d_score * heat)
    return np.clip(best, 0.0, 100.0)


def _load_road_hist_bundle(
    site_id: str,
    bundle: Dict[str, Any],
    scenes_dir: Optional[Union[str, Path]] = None,
    road_hist_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Lazily load and cache precomputed road distance grids & historical yard metadata."""
    ny, nx = bundle["ny"], bundle["nx"]
    rh_dir = _resolve_road_hist_dir(site_id, scenes_dir=scenes_dir, road_hist_dir=road_hist_dir)
    json_path = rh_dir / f"{site_id}.json"
    npz_path = rh_dir / f"{site_id}.npz"

    json_mtime = json_path.stat().st_mtime_ns if json_path.is_file() else -1
    npz_mtime = npz_path.stat().st_mtime_ns if npz_path.is_file() else -1

    if json_mtime < 0 and npz_mtime < 0:
        return _empty_road_hist(ny, nx)

    cache_key = (str(rh_dir.resolve()), site_id, json_mtime, npz_mtime, ny, nx)
    cached = _ROAD_HIST_CACHE.get(cache_key)
    if cached is not None:
        _ROAD_HIST_CACHE.move_to_end(cache_key)
        return cached

    rh = _empty_road_hist(ny, nx)

    if json_mtime >= 0:
        try:
            jdata = json.loads(json_path.read_text(encoding="utf-8"))
            if isinstance(jdata, dict):
                rh["json_available"] = True
                rh["roads_local"] = _sanitize_json_list(jdata.get("roads_local", []))
                rh["hist_yards"] = _sanitize_json_list(jdata.get("hist_yards", []))
                rh["endpoint_yards"] = _sanitize_json_list(jdata.get("endpoint_yards", []))
                rh["hist_loading_spots"] = _sanitize_json_list(jdata.get("hist_loading_spots", []))

                da_raw = jdata.get("default_padA_road_dist_m")
                db_raw = jdata.get("default_padB_road_dist_m")
                rh["default_padA_road_dist_m"] = (
                    round(float(da_raw), 1)
                    if da_raw is not None and math.isfinite(float(da_raw)) and float(da_raw) < ROAD_INVALID_SENTINEL_M
                    else None
                )
                rh["default_padB_road_dist_m"] = (
                    round(float(db_raw), 1)
                    if db_raw is not None and math.isfinite(float(db_raw)) and float(db_raw) < ROAD_INVALID_SENTINEL_M
                    else None
                )
                rh["n_hist_base_points"] = int(jdata.get("n_hist_base_points", 0) or 0)
                rh["n_ground_takeoff_points"] = int(jdata.get("n_ground_takeoff_points", 0) or 0)
                rh["n_hist_far_points"] = int(jdata.get("n_hist_far_points", 0) or 0)

                yard_xy_n: List[Tuple[float, float, int]] = []
                for item in rh["hist_yards"]:
                    if "x" in item and "y" in item:
                        yx, yy = float(item["x"]), float(item["y"])
                        yn = int(item.get("n", 1) or 1)
                        if math.isfinite(yx) and math.isfinite(yy):
                            yard_xy_n.append((yx, yy, max(1, yn)))
                rh["yard_xy_n"] = yard_xy_n

                loading_xy_n: List[Tuple[float, float, int]] = []
                for item in rh["hist_loading_spots"]:
                    if "x" in item and "y" in item:
                        lx, ly = float(item["x"]), float(item["y"])
                        ln = int(item.get("n", 1) or 1)
                        if math.isfinite(lx) and math.isfinite(ly):
                            loading_xy_n.append((lx, ly, max(1, ln)))
                rh["loading_xy_n"] = loading_xy_n
                rh["has_hist_samples"] = bool(len(yard_xy_n) > 0)
        except Exception:
            rh["json_available"] = False

    if npz_mtime >= 0:
        try:
            with np.load(npz_path) as npz:
                if "d_any_grid" in npz:
                    d_any = npz["d_any_grid"].astype(np.float64)
                    if d_any.shape == (ny, nx):
                        rh["d_any_grid"] = d_any
                        if "d_hard_grid" in npz and npz["d_hard_grid"].shape == (ny, nx):
                            rh["d_hard_grid"] = npz["d_hard_grid"].astype(np.float64)
                        if "near_rx_grid" in npz and npz["near_rx_grid"].shape == (ny, nx):
                            rh["near_rx_grid"] = npz["near_rx_grid"].astype(np.float64)
                        if "near_ry_grid" in npz and npz["near_ry_grid"].shape == (ny, nx):
                            rh["near_ry_grid"] = npz["near_ry_grid"].astype(np.float64)
                        rh["road_grid_available"] = True
        except Exception:
            rh["road_grid_available"] = False

    rh["available"] = bool(rh["road_grid_available"])

    if rh["road_grid_available"]:
        rh["road_score_grid"] = _score_road_arr(rh["d_any_grid"], rh["d_hard_grid"])
        # Backfill default_padA_road_dist_m from grid if json didn't provide it
        if rh["default_padA_road_dist_m"] is None:
            def_a = bundle["default_pad_A"]
            da_val = _bilinear_scalar(
                rh["d_any_grid"], def_a[0], def_a[1],
                bundle["x_min"], bundle["x_max"], bundle["y_min"], bundle["y_max"],
            )
            if math.isfinite(da_val) and da_val < ROAD_INVALID_SENTINEL_M:
                rh["default_padA_road_dist_m"] = round(float(da_val), 1)

    if rh["yard_xy_n"]:
        rh["history_score_grid"] = _score_history_points_arr(bundle["xx"], bundle["yy"], rh["yard_xy_n"])
    if rh["loading_xy_n"]:
        rh["loading_score_grid"] = _score_history_points_arr(bundle["xx"], bundle["yy"], rh["loading_xy_n"])

    _ROAD_HIST_CACHE[cache_key] = rh
    while len(_ROAD_HIST_CACHE) > MAX_ROAD_HIST_CACHE:
        _ROAD_HIST_CACHE.popitem(last=False)
    return rh


# ---------------------------------------------------------------------------
# Vectorized Scoring Primitives
# ---------------------------------------------------------------------------


def _score_slope_arr(
    slope_deg: np.ndarray,
    slope_3x3_max: np.ndarray,
    max_slope_deg: float,
) -> np.ndarray:
    s_eff = 0.72 * slope_deg + 0.28 * slope_3x3_max
    base = 100.0 * np.exp(-((np.maximum(s_eff - 2.0, 0.0) / 18.0) ** 1.65))
    over = np.maximum(slope_deg - max_slope_deg, 0.0)
    return np.clip(base - 3.2 * over, 0.0, 100.0)


def _score_flatness_arr(
    flatness_3m: np.ndarray,
    planar_resid_5x5: np.ndarray,
) -> np.ndarray:
    flat_term = 100.0 * np.exp(-((np.maximum(flatness_3m - 0.30, 0.0) / 2.20) ** 1.45))
    rough_term = 100.0 * np.exp(-((np.maximum(planar_resid_5x5 - 0.15, 0.0) / 1.40) ** 1.40))
    return np.clip(0.65 * flat_term + 0.35 * rough_term, 0.0, 100.0)


def _score_pad_canopy_arr(
    chm_center: np.ndarray,
    chm_3x3_mean: np.ndarray,
    open_frac_5x5: np.ndarray,
) -> np.ndarray:
    c_center = 100.0 * np.exp(-((np.maximum(chm_center, 0.0) / 6.5) ** 1.25))
    c_near = 100.0 * np.exp(-((np.maximum(chm_3x3_mean, 0.0) / 8.5) ** 1.25))
    c_open = 100.0 * np.clip(open_frac_5x5, 0.0, 1.0)
    return np.clip(0.45 * c_center + 0.30 * c_near + 0.25 * c_open, 0.0, 100.0)


def _score_economy_arr(
    dist: np.ndarray,
    dz: np.ndarray,
    min_dist_m: float,
    max_dist_m: float,
    payload_kg: float,
) -> np.ndarray:
    """Bamboo hauling economy score: dz = z_B - z_A (>0 downhill haul, <0 uphill haul)."""
    load_factor = 0.65 + 0.35 * (payload_kg / 72.0)
    climb_eq = np.where(dz >= 0.0, 1.10 * dz, 2.85 * (-dz) * load_factor)
    eff_dist = dist * (0.75 + 0.25 * load_factor) + climb_eq

    sweet_dist = min(max(185.0 / math.sqrt(max(load_factor, 0.5)), min_dist_m), max_dist_m)
    dist_dev = np.where(
        eff_dist < sweet_dist,
        (sweet_dist - eff_dist) / max(sweet_dist, 60.0) * 0.30,
        (eff_dist - sweet_dist) / 260.0,
    )
    base_econ = 100.0 * np.exp(-(dist_dev ** 1.45))

    downhill_bonus = np.where((dz >= 5.0) & (dz <= 90.0), 4.0, 0.0)

    grade = np.abs(dz) / np.maximum(dist, 20.0)
    grade_pen = np.maximum(grade - 0.55, 0.0) * 35.0

    under_pen = np.maximum(min_dist_m - dist, 0.0) * 0.75
    over_pen = np.maximum(dist - max_dist_m, 0.0) * 0.40

    return np.clip(base_econ + downhill_bonus - grade_pen - under_pen - over_pen, 0.0, 100.0)


def _corridor_grid_to_fixed_point(
    bundle: Dict[str, Any],
    fixed_x: float,
    fixed_y: float,
    fixed_z: float,
    grid_is_pad_a: bool,
    n_samples: int = 9,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized corridor canopy clearance & LOS score from every grid cell to a fixed pad."""
    xx = bundle["xx"]
    yy = bundle["yy"]
    z_grid = bundle["z_grid"]
    chm_grid = bundle["chm_grid"]
    surface_obs = bundle["surface_obs"]
    x_min, x_max = bundle["x_min"], bundle["x_max"]
    y_min, y_max = bundle["y_min"], bundle["y_max"]

    ts = np.linspace(0.12, 0.88, n_samples, dtype=np.float64)
    chm_sum = np.zeros_like(z_grid)
    chm_max = np.zeros_like(z_grid)
    ridge_max = np.zeros_like(z_grid)
    los_obs_max = np.zeros_like(z_grid)

    if grid_is_pad_a:
        z_rc_a = z_grid + 2.0
        z_uav_b = fixed_z + 15.0
    else:
        z_rc_a = fixed_z + 2.0
        z_uav_b = z_grid + 15.0

    for t in ts:
        sx = (1.0 - t) * xx + t * fixed_x
        sy = (1.0 - t) * yy + t * fixed_y
        sz = _bilinear_array(z_grid, sx, sy, x_min, x_max, y_min, y_max)
        sc = _bilinear_array(chm_grid, sx, sy, x_min, x_max, y_min, y_max)
        sobs = _bilinear_array(surface_obs, sx, sy, x_min, x_max, y_min, y_max)

        chord_z = (1.0 - t) * z_grid + t * fixed_z
        ridge_max = np.maximum(ridge_max, sz - chord_z)

        if grid_is_pad_a:
            los_line = (1.0 - t) * z_rc_a + t * z_uav_b
        else:
            los_line = (1.0 - t) * z_uav_b + t * z_rc_a
        los_obs_max = np.maximum(los_obs_max, sobs - los_line)

        chm_sum += sc
        chm_max = np.maximum(chm_max, sc)

    chm_mean = chm_sum / float(n_samples)
    corridor_canopy_score = np.clip(
        100.0 * np.exp(-((chm_mean / 14.0) ** 1.35))
        - np.maximum(chm_max - 15.0, 0.0) * 1.6
        - np.maximum(ridge_max - 10.0, 0.0) * 1.4,
        0.0,
        100.0,
    )
    los_score = np.clip(100.0 * np.exp(-np.maximum(los_obs_max, 0.0) / 18.0), 0.0, 100.0)
    return corridor_canopy_score, los_score


# ---------------------------------------------------------------------------
# Fine Evaluation of Candidate Pairs (1m CHM + Corridor + Road + History)
# ---------------------------------------------------------------------------


def _compute_canopy_clearance_m(
    bundle: Dict[str, Any],
    x: float,
    y: float,
    max_radius_m: float = 25.0,
    tall_thresh_m: float = 3.0,
) -> Tuple[float, float, float]:
    """Compute (horizontal_clearance_m, center_chm_m, local_mean_chm_m) around (x, y)."""
    x_min, x_max = bundle["x_min"], bundle["x_max"]
    y_min, y_max = bundle["y_min"], bundle["y_max"]
    chm_1m = bundle["chm_1m"]

    if chm_1m is not None:
        ny1, nx1 = chm_1m.shape
        dx1 = (x_max - x_min) / float(nx1 - 1)
        dy1 = (y_max - y_min) / float(ny1 - 1)
        cx_i = min(max(int(round((x - x_min) / max(dx1, 1e-6))), 0), nx1 - 1)
        cy_i = min(max(int(round((y - y_min) / max(dy1, 1e-6))), 0), ny1 - 1)

        rx = int(math.ceil(max_radius_m / max(dx1, 1e-6)))
        ry = int(math.ceil(max_radius_m / max(dy1, 1e-6)))
        x0, x1 = max(0, cx_i - rx), min(nx1, cx_i + rx + 1)
        y0, y1 = max(0, cy_i - ry), min(ny1, cy_i + ry + 1)
        patch = chm_1m[y0:y1, x0:x1]

        xs_p = x_min + np.arange(x0, x1, dtype=np.float64) * dx1
        ys_p = y_min + np.arange(y0, y1, dtype=np.float64) * dy1
        dist2 = (xs_p[None, :] - x) ** 2 + (ys_p[:, None] - y) ** 2

        center_mask = dist2 <= 2.25
        center_chm = float(np.mean(patch[center_mask])) if np.any(center_mask) else float(chm_1m[cy_i, cx_i])
        near_mask = dist2 <= 100.0
        local_mean_chm = float(np.mean(patch[near_mask])) if np.any(near_mask) else center_chm

        if float(chm_1m[cy_i, cx_i]) >= tall_thresh_m:
            clearance_m = 0.0
        else:
            tall_mask = (patch >= tall_thresh_m) & (dist2 <= max_radius_m * max_radius_m)
            if np.any(tall_mask):
                clearance_m = float(math.sqrt(float(np.min(dist2[tall_mask]))))
            else:
                clearance_m = max_radius_m
            if center_chm > 0.5:
                shrub_factor = max(0.25, 1.0 - (center_chm - 0.5) / 3.0)
                clearance_m *= shrub_factor
        return (float(min(max(clearance_m, 0.0), max_radius_m)), center_chm, local_mean_chm)

    chm_grid = bundle["chm_grid"]
    ny, nx = chm_grid.shape
    dx, dy = bundle["dx"], bundle["dy"]
    center_chm = _bilinear_scalar(chm_grid, x, y, x_min, x_max, y_min, y_max)
    local_mean_chm = _bilinear_scalar(bundle["chm_3x3_mean"], x, y, x_min, x_max, y_min, y_max)

    if center_chm >= tall_thresh_m:
        return (0.0, center_chm, local_mean_chm)

    cx_i = min(max(int(round((x - x_min) / max(dx, 1e-6))), 0), nx - 1)
    cy_i = min(max(int(round((y - y_min) / max(dy, 1e-6))), 0), ny - 1)
    rx = int(math.ceil(max_radius_m / max(dx, 1e-6)))
    ry = int(math.ceil(max_radius_m / max(dy, 1e-6)))
    x0, x1 = max(0, cx_i - rx), min(nx, cx_i + rx + 1)
    y0, y1 = max(0, cy_i - ry), min(ny, cy_i + ry + 1)
    patch = chm_grid[y0:y1, x0:x1]
    xs_p = x_min + np.arange(x0, x1, dtype=np.float64) * dx
    ys_p = y_min + np.arange(y0, y1, dtype=np.float64) * dy
    dist2 = (xs_p[None, :] - x) ** 2 + (ys_p[:, None] - y) ** 2
    tall_mask = (patch >= tall_thresh_m) & (dist2 <= max_radius_m * max_radius_m)
    if np.any(tall_mask):
        clearance_m = float(math.sqrt(float(np.min(dist2[tall_mask]))))
    else:
        clearance_m = max_radius_m
    if center_chm > 0.5:
        clearance_m *= max(0.25, 1.0 - (center_chm - 0.5) / 3.0)
    return (float(min(max(clearance_m, 0.0), max_radius_m)), center_chm, local_mean_chm)


def _nearest_cluster_info(
    x: float,
    y: float,
    clusters: Sequence[Tuple[float, float, int]],
) -> Tuple[Optional[float], int]:
    if not clusters:
        return (None, 0)
    best_d = float("inf")
    best_n = 0
    for cx, cy, cn in clusters:
        d = math.hypot(x - cx, y - cy)
        if d < best_d:
            best_d = d
            best_n = int(cn)
    return (best_d, best_n)


def _build_tags(
    road_dist_m: Optional[float],
    hard_road_dist_m: Optional[float],
    near_road_ok: bool,
    yard_dist_m: Optional[float],
    is_hist_yard_anchored: bool,
    near_yard_ok: bool,
    has_hist_samples: bool,
    road_grid_available: bool,
    slope_a_deg: float,
    flatness_a_m: float,
    clr_a_m: float,
    nudged_shoulder: bool = False,
) -> List[str]:
    tags: List[str] = []

    def _add(t: str) -> None:
        if t not in tags and len(tags) < 3:
            tags.append(t)

    if not road_grid_available:
        _add("道路数据缺")
    elif road_dist_m is None:
        _add("周边无道路")
    elif road_dist_m < 1.5:
        _add("路中需微调")
    elif near_road_ok:
        _add("临近道路")
        if (
            hard_road_dist_m is not None
            and hard_road_dist_m <= 25.0
            and hard_road_dist_m <= road_dist_m + 5.0
        ):
            _add("硬化路沿线")
        elif nudged_shoulder:
            _add("路肩微调")
    else:
        _add("距路较远")

    if is_hist_yard_anchored:
        _add("历史堆放坪旁")
    elif near_yard_ok:
        _add("近历史作业区")
    elif road_grid_available and not has_hist_samples:
        _add("无实测起降样本")

    if slope_a_deg <= 12.0 and flatness_a_m <= 1.5:
        _add("坡缓平整")
    elif clr_a_m >= 6.0:
        _add("开阔净空")

    return tags[:3]


def _evaluate_pair_fine(
    bundle: Dict[str, Any],
    road_hist: Dict[str, Any],
    ax: float,
    ay: float,
    bx: float,
    by: float,
    constraints: Dict[str, Any],
    mode: str,
    nudged_shoulder: bool = False,
) -> Dict[str, Any]:
    """Detailed physical + road + history evaluation of a candidate (Pad A, Pad B) pair."""
    x_min, x_max = bundle["x_min"], bundle["x_max"]
    y_min, y_max = bundle["y_min"], bundle["y_max"]
    z_grid = bundle["z_grid"]
    dz_dx = bundle["dz_dx"]
    dz_dy = bundle["dz_dy"]

    za = _bilinear_scalar(z_grid, ax, ay, x_min, x_max, y_min, y_max)
    zb = _bilinear_scalar(z_grid, bx, by, x_min, x_max, y_min, y_max)

    gxa = _bilinear_scalar(dz_dx, ax, ay, x_min, x_max, y_min, y_max)
    gya = _bilinear_scalar(dz_dy, ax, ay, x_min, x_max, y_min, y_max)
    slope_a_deg = float(math.degrees(math.atan(math.hypot(gxa, gya))))

    gxb = _bilinear_scalar(dz_dx, bx, by, x_min, x_max, y_min, y_max)
    gyb = _bilinear_scalar(dz_dy, bx, by, x_min, x_max, y_min, y_max)
    slope_b_deg = float(math.degrees(math.atan(math.hypot(gxb, gyb))))

    slope_a_3x3_max = _bilinear_scalar(bundle["slope_3x3_max"], ax, ay, x_min, x_max, y_min, y_max)
    slope_b_3x3_max = _bilinear_scalar(bundle["slope_3x3_max"], bx, by, x_min, x_max, y_min, y_max)

    ring_a = [
        _bilinear_scalar(z_grid, ax + ox, ay + oy, x_min, x_max, y_min, y_max)
        for ox, oy in _RING_3M_OFFSETS
    ]
    flatness_a_m = float(max(ring_a) - min(ring_a))

    ring_b = [
        _bilinear_scalar(z_grid, bx + ox, by + oy, x_min, x_max, y_min, y_max)
        for ox, oy in _RING_3M_OFFSETS
    ]
    flatness_b_m = float(max(ring_b) - min(ring_b))

    resid_a = _bilinear_scalar(bundle["planar_resid_5x5"], ax, ay, x_min, x_max, y_min, y_max)
    resid_b = _bilinear_scalar(bundle["planar_resid_5x5"], bx, by, x_min, x_max, y_min, y_max)

    clr_a_m, chm_a_center, chm_a_near = _compute_canopy_clearance_m(bundle, ax, ay)
    clr_b_m, chm_b_center, chm_b_near = _compute_canopy_clearance_m(bundle, bx, by)
    open_a = _bilinear_scalar(bundle["open_frac_5x5"], ax, ay, x_min, x_max, y_min, y_max)
    open_b = _bilinear_scalar(bundle["open_frac_5x5"], bx, by, x_min, x_max, y_min, y_max)

    dist_m = float(math.hypot(bx - ax, by - ay))
    dz_m = float(zb - za)

    # High-resolution flight corridor profile
    n_seg = max(12, min(140, int(round(dist_m / 5.0)) + 1))
    ts = np.linspace(0.05, 0.95, n_seg, dtype=np.float64)
    sx = ax + ts * (bx - ax)
    sy = ay + ts * (by - ay)
    sz = _bilinear_array(z_grid, sx, sy, x_min, x_max, y_min, y_max)

    chm_src = bundle["chm_1m"] if bundle["chm_1m"] is not None else bundle["chm_grid"]
    sc_center = _bilinear_array(chm_src, sx, sy, x_min, x_max, y_min, y_max)
    if dist_m > 1.0:
        px_n = -(by - ay) / dist_m
        py_n = (bx - ax) / dist_m
        sc_left = _bilinear_array(chm_src, sx + 5.0 * px_n, sy + 5.0 * py_n, x_min, x_max, y_min, y_max)
        sc_right = _bilinear_array(chm_src, sx - 5.0 * px_n, sy - 5.0 * py_n, x_min, x_max, y_min, y_max)
        sc = np.maximum(sc_center, 0.85 * np.maximum(sc_left, sc_right))
    else:
        sc = sc_center

    chord_z = za + ts * dz_m
    ridge_excess_m = float(np.max(np.maximum(sz - chord_z, 0.0)))
    corridor_chm_mean = float(np.mean(sc))
    corridor_chm_p90 = float(np.percentile(sc, 90))
    corridor_chm_max = float(np.max(sc))

    los_line = (za + 2.0) + ts * ((zb + 15.0) - (za + 2.0))
    los_obstruction_m = float(np.max(np.maximum((sz + 0.60 * sc_center) - los_line, 0.0)))

    # --- Road & Historical Yard Metrics ---
    road_grid_avail = bool(road_hist["road_grid_available"])
    road_dist_raw: Optional[float] = None
    hard_road_dist_raw: Optional[float] = None
    b_road_dist_raw: Optional[float] = None
    road_vec_xy: Optional[List[float]] = None

    if road_grid_avail:
        d_any_a = _bilinear_scalar(road_hist["d_any_grid"], ax, ay, x_min, x_max, y_min, y_max)
        if math.isfinite(d_any_a) and d_any_a < ROAD_INVALID_SENTINEL_M:
            road_dist_raw = max(0.0, float(d_any_a))
        if road_hist["d_hard_grid"] is not None:
            d_hard_a = _bilinear_scalar(road_hist["d_hard_grid"], ax, ay, x_min, x_max, y_min, y_max)
            if math.isfinite(d_hard_a) and d_hard_a < ROAD_INVALID_SENTINEL_M:
                hard_road_dist_raw = max(0.0, float(d_hard_a))
        d_any_b = _bilinear_scalar(road_hist["d_any_grid"], bx, by, x_min, x_max, y_min, y_max)
        if math.isfinite(d_any_b) and d_any_b < ROAD_INVALID_SENTINEL_M:
            b_road_dist_raw = max(0.0, float(d_any_b))
        if (
            road_dist_raw is not None
            and road_hist["near_rx_grid"] is not None
            and road_hist["near_ry_grid"] is not None
        ):
            road_vec_xy = _sample_nearest_road_vec(
                road_hist["near_rx_grid"],
                road_hist["near_ry_grid"],
                ax,
                ay,
                x_min,
                x_max,
                y_min,
                y_max,
            )

    road_dist_m = round(road_dist_raw, 1) if road_dist_raw is not None else None
    hard_road_dist_m = round(hard_road_dist_raw, 1) if hard_road_dist_raw is not None else None
    b_road_dist_m = round(b_road_dist_raw, 1) if b_road_dist_raw is not None else None

    yard_dist_raw, nearest_yard_sorties = _nearest_cluster_info(ax, ay, road_hist["yard_xy_n"])
    yard_dist_m = round(yard_dist_raw, 1) if yard_dist_raw is not None else None

    b_loading_raw, _ = _nearest_cluster_info(bx, by, road_hist["loading_xy_n"])
    b_loading_dist_m = round(b_loading_raw, 1) if b_loading_raw is not None else None

    max_road_dist = constraints["max_road_dist_m"]
    near_road_ok = bool(road_dist_m is not None and 1.5 <= road_dist_m <= max_road_dist)
    near_yard_ok = bool(yard_dist_m is not None and yard_dist_m <= 60.0)
    is_hist_yard_anchored = bool(yard_dist_m is not None and yard_dist_m <= 45.0)

    # --- 7 Subscores (0..100) ---
    max_slope = constraints["max_slope_deg"]
    b_max_slope = min(35.0, max_slope + 8.0)

    s_slope_a = float(_score_slope_arr(np.array([slope_a_deg]), np.array([slope_a_3x3_max]), max_slope)[0])
    s_slope_b = float(_score_slope_arr(np.array([slope_b_deg]), np.array([slope_b_3x3_max]), b_max_slope)[0])

    s_flat_a = float(_score_flatness_arr(np.array([flatness_a_m]), np.array([resid_a]))[0])
    s_flat_b = float(_score_flatness_arr(np.array([flatness_b_m]), np.array([resid_b]))[0])

    pad_canopy_a = float(
        0.55 * _score_pad_canopy_arr(np.array([chm_a_center]), np.array([chm_a_near]), np.array([open_a]))[0]
        + 0.45 * min(100.0, (clr_a_m / 12.0) * 100.0)
    )
    pad_canopy_b = float(
        0.55 * _score_pad_canopy_arr(np.array([chm_b_center]), np.array([chm_b_near]), np.array([open_b]))[0]
        + 0.45 * min(100.0, (clr_b_m / 10.0) * 100.0)
    )
    corridor_clear = float(
        np.clip(
            100.0 * math.exp(-((corridor_chm_mean / 14.0) ** 1.35))
            - max(corridor_chm_p90 - 13.0, 0.0) * 1.5
            - max(ridge_excess_m - 10.0, 0.0) * 1.4,
            0.0,
            100.0,
        )
    )

    s_econ = float(
        _score_economy_arr(
            np.array([dist_m]),
            np.array([dz_m]),
            constraints["min_dist_m"],
            constraints["max_dist_m"],
            constraints["payload_kg"],
        )[0]
    )

    sky_a = _bilinear_scalar(bundle["sky_view_grid"], ax, ay, x_min, x_max, y_min, y_max)
    sky_b = _bilinear_scalar(bundle["sky_view_grid"], bx, by, x_min, x_max, y_min, y_max)
    los_score = 100.0 * math.exp(-los_obstruction_m / 18.0)

    if not road_grid_avail:
        sub_road = 50.0
    elif road_dist_raw is None:
        sub_road = 0.0
    else:
        dh_arr = np.array([hard_road_dist_raw if hard_road_dist_raw is not None else 999.0])
        sub_road = float(_score_road_arr(np.array([road_dist_raw]), dh_arr)[0])

    s_hist_a = float(
        _score_history_points_arr(np.array([ax]), np.array([ay]), road_hist["yard_xy_n"])[0]
    )
    s_load_b = float(
        _score_history_points_arr(np.array([bx]), np.array([by]), road_hist["loading_xy_n"])[0]
    )

    if mode in ("auto", "fix_b"):
        sub_slope = s_slope_a
        sub_flat = s_flat_a
        sub_canopy = 0.64 * pad_canopy_a + 0.36 * corridor_clear
        sub_signal = 0.55 * sky_a + 0.45 * los_score
        sub_history = s_hist_a
    elif mode == "fix_a":
        sub_slope = 0.80 * s_slope_b + 0.20 * s_slope_a
        sub_flat = 0.80 * s_flat_b + 0.20 * s_flat_a
        sub_canopy = 0.55 * pad_canopy_b + 0.15 * pad_canopy_a + 0.30 * corridor_clear
        sub_signal = 0.45 * sky_b + 0.20 * sky_a + 0.35 * los_score
        sub_history = (0.35 * s_hist_a + 0.65 * s_load_b) if road_hist["loading_xy_n"] else s_hist_a
    else:  # joint
        sub_slope = 0.70 * s_slope_a + 0.30 * s_slope_b
        sub_flat = 0.70 * s_flat_a + 0.30 * s_flat_b
        sub_canopy = 0.48 * pad_canopy_a + 0.18 * pad_canopy_b + 0.34 * corridor_clear
        sub_signal = 0.45 * sky_a + 0.15 * sky_b + 0.40 * los_score
        sub_history = (0.78 * s_hist_a + 0.22 * s_load_b) if road_hist["loading_xy_n"] else s_hist_a

    weights = _PREFER_WEIGHTS[constraints["prefer"]]
    raw_score = (
        weights["slope"] * sub_slope
        + weights["flatness"] * sub_flat
        + weights["canopy"] * sub_canopy
        + weights["economy"] * s_econ
        + weights["signal"] * sub_signal
        + weights["road"] * sub_road
        + weights["history"] * sub_history
    )

    # Compliance flags & soft-constraint penalties (strictly protect against steep cliffs)
    in_bounds_a = (
        (x_min + EDGE_MARGIN_M <= ax <= x_max - EDGE_MARGIN_M)
        and (y_min + EDGE_MARGIN_M <= ay <= y_max - EDGE_MARGIN_M)
    )
    in_bounds_b = (
        (x_min + EDGE_MARGIN_M <= bx <= x_max - EDGE_MARGIN_M)
        and (y_min + EDGE_MARGIN_M <= by <= y_max - EDGE_MARGIN_M)
    )
    in_bounds = bool(in_bounds_a and in_bounds_b)
    pad_a_slope_ok = bool(slope_a_deg <= max_slope)
    pad_clearance_ok = bool(
        in_bounds and dist_m >= ABS_MIN_DIST_M and (clr_a_m >= 1.0 or not bundle["has_chm"])
    )

    hard_slope_viol = (not pad_a_slope_ok) if mode != "fix_a" else (slope_b_deg > b_max_slope)
    hard_dist_viol = (dist_m < constraints["min_dist_m"] - 0.5) or (dist_m > constraints["max_dist_m"] + 0.5)
    slope_excess = max(0.0, slope_a_deg - max_slope) if mode != "fix_a" else max(0.0, slope_b_deg - b_max_slope)
    if slope_excess <= 0.0:
        slope_pen = 0.0
    elif slope_excess <= 2.0:
        # Smooth ramp for tiny overshoot (e.g. 18.1 deg) while still setting warning & pad_a_slope_ok=False
        slope_pen = 2.0 * slope_excess
    else:
        # Steep penalty beyond +2 deg excess so cliffs never beat gentle terrain
        slope_pen = 4.0 + 3.5 * (slope_excess - 2.0)

    relax_penalty = (
        slope_pen
        + (12.0 if hard_dist_viol else 0.0)
        + (15.0 if not in_bounds else 0.0)
    )
    score = float(min(100.0, max(0.0, raw_score - relax_penalty)))
    tier = 1 if ((slope_excess > 2.0) or hard_dist_viol or not in_bounds) else 0

    warnings: List[str] = []
    if not road_grid_avail:
        warnings.append("道路矢量缓存缺失，已按地形与林冠条件降级评估")
    elif road_dist_m is None:
        warnings.append("场景周边未检出有效矢量化道路，请现场核实通车路径")
    elif road_dist_m < 1.5:
        warnings.append(f"起降坪 A 距真实道路仅 {road_dist_m:.1f}m（靠近路面中心），实飞建议向路肩外侧微调 3~8m")
    elif road_dist_m > max_road_dist:
        if mode == "fix_a":
            warnings.append(
                f"固定起降坪 A 距真实道路 {road_dist_m:.1f}m（超过 {max_road_dist:.0f}m 阈值），货车装卸转运距离偏长"
            )
        else:
            warnings.append(
                f"起降坪 A 距真实道路 {road_dist_m:.1f}m，超过设定上限 {max_road_dist:.0f}m（已结合地形坡度折中筛选）"
            )

    if road_hist["json_available"] and not road_hist["has_hist_samples"] and road_hist["n_hist_base_points"] == 0:
        warnings.append("框内无实测起降样本，按临路/地形打分")

    if not in_bounds:
        warnings.append("起降点距场景边界不足 12m，动态仿真边界裕度偏小")
    if not pad_a_slope_ok:
        if mode == "fix_a":
            warnings.append(f"固定起降坪 A 坡度 {slope_a_deg:.1f}° 超过设定上限 {max_slope:.1f}°")
        else:
            warnings.append(f"附近平地坡度 {slope_a_deg:.1f}° 略超设定上限 {max_slope:.1f}°（已自动放宽筛选）")
    if mode == "fix_a" and slope_b_deg > b_max_slope:
        warnings.append(f"装载点 B 坡度 {slope_b_deg:.1f}° 偏陡，悬停挂钩需注意侧风与绳摆")
    distance_slack = 0.0 if constraints.get("field_priority") else 0.5
    shown_distance = f"{dist_m:.2f}" if constraints.get("field_priority") else f"{dist_m:.0f}"
    if dist_m < constraints["min_dist_m"] - distance_slack:
        warnings.append(f"航距 {shown_distance}m 低于设定下限 {constraints['min_dist_m']:.0f}m（已自动放宽筛选）")
    elif dist_m > constraints["max_dist_m"] + distance_slack:
        warnings.append(f"航距 {shown_distance}m 超过设定上限 {constraints['max_dist_m']:.0f}m（已自动放宽筛选）")
    if bundle["has_chm"] and clr_a_m < 1.0:
        warnings.append(f"起降坪 A 位于或紧邻竹林冠层（净空 {clr_a_m:.1f}m），起降前需清理周边竹枝")
    if ridge_excess_m > 22.0:
        warnings.append(f"直飞走廊存在约 {ridge_excess_m:.0f}m 地形隆起，建议抬高巡航高度")
    if los_obstruction_m > 12.0:
        warnings.append("起降坪 A 与装载点 B 之间存在山脊/林冠遮挡，需留意遥控与图传信号")

    tags = _build_tags(
        road_dist_m=road_dist_m,
        hard_road_dist_m=hard_road_dist_m,
        near_road_ok=near_road_ok,
        yard_dist_m=yard_dist_m,
        is_hist_yard_anchored=is_hist_yard_anchored,
        near_yard_ok=near_yard_ok,
        has_hist_samples=road_hist["has_hist_samples"],
        road_grid_available=road_grid_avail,
        slope_a_deg=slope_a_deg,
        flatness_a_m=flatness_a_m,
        clr_a_m=clr_a_m,
        nudged_shoulder=nudged_shoulder,
    )

    # Build concise, data-backed Chinese reasoning with road & historical yard figures
    reason_parts: List[str] = []
    if not road_grid_avail:
        reason_parts.append("道路矢量缓存缺失，按地形与林冠评估")
    elif road_dist_m is not None:
        if (
            hard_road_dist_m is not None
            and hard_road_dist_m <= 30.0
            and hard_road_dist_m <= road_dist_m + 4.0
        ):
            reason_parts.append(f"距真实道路表面 {road_dist_m:.1f}m（硬化路 {hard_road_dist_m:.1f}m，通行待核实）")
        elif hard_road_dist_m is not None and hard_road_dist_m <= 60.0:
            reason_parts.append(f"距真实道路表面 {road_dist_m:.1f}m（距硬化路 {hard_road_dist_m:.1f}m）")
        elif road_dist_m < 1.5:
            reason_parts.append(f"距真实道路表面 {road_dist_m:.1f}m（贴近路面，建议微调至路肩外侧）")
        else:
            reason_parts.append(f"距真实道路表面 {road_dist_m:.1f}m")
    else:
        reason_parts.append("周边无矢量化道路")

    if yard_dist_m is not None:
        reason_parts.append(f"距最近历史堆放坪 {yard_dist_m:.1f}m（实测 {nearest_yard_sorties} 点）")
    elif road_hist["json_available"] and road_hist["n_hist_base_points"] == 0:
        reason_parts.append("框内无实测起降样本，按临路/地形打分")

    if slope_a_deg <= 8.0:
        reason_parts.append(f"起降坪 A 坡度仅 {slope_a_deg:.1f}°（平缓）")
    elif slope_a_deg <= max_slope:
        reason_parts.append(f"起降坪 A 坡度 {slope_a_deg:.1f}°（符合上限）")
    else:
        reason_parts.append(f"起降坪 A 坡度 {slope_a_deg:.1f}°（周边相对缓坡）")

    if flatness_a_m <= 1.2:
        reason_parts.append(f"局部平整（高差 {flatness_a_m:.1f}m）")
    elif flatness_a_m <= 2.2:
        reason_parts.append(f"局部高差 {flatness_a_m:.1f}m")

    if clr_a_m >= 5.0:
        reason_parts.append(f"净空 {clr_a_m:.1f}m")
    elif clr_a_m >= 1.5:
        reason_parts.append(f"林间净空 {clr_a_m:.1f}m")

    haul_tag = "下坡吊运省电" if dz_m >= 8.0 else ("近似平飞" if dz_m > -8.0 else "上坡吊运")
    reason_parts.append(f"航距 {dist_m:.0f}m（高差 {dz_m:+.0f}m，{haul_tag}）")

    if mode in ("fix_a", "joint") and b_loading_dist_m is not None and b_loading_dist_m <= 80.0:
        reason_parts.append(f"装载点 B 距历史远端集材点 {b_loading_dist_m:.1f}m")

    reason_zh = "，".join(reason_parts)

    candidate = {
        "pad_a_xy": [float(ax), float(ay)],
        "pad_a_z": round(float(za), 3),
        "pad_b_xy": [float(bx), float(by)],
        "pad_b_z": round(float(zb), 3),
        "distance_m": round(float(dist_m), 2),
        "dz_m": round(float(dz_m), 2),
        "slope_a_deg": round(float(slope_a_deg), 2),
        "slope_b_deg": round(float(slope_b_deg), 2),
        "flatness_a_m": round(float(flatness_a_m), 2),
        "flatness_b_m": round(float(flatness_b_m), 2),
        "canopy_clearance_a_m": round(float(clr_a_m), 2),
        "canopy_clearance_b_m": round(float(clr_b_m), 2),
        "road_dist_m": road_dist_m,
        "hard_road_dist_m": hard_road_dist_m,
        "yard_dist_m": yard_dist_m,
        "nearest_yard_sorties": int(nearest_yard_sorties),
        "near_road_ok": bool(near_road_ok),
        "near_yard_ok": bool(near_yard_ok),
        "is_hist_yard_anchored": bool(is_hist_yard_anchored),
        "road_vec_xy": road_vec_xy,
        "tags": tags,
        "b_road_dist_m": b_road_dist_m,
        "b_loading_dist_m": b_loading_dist_m,
        "score": round(float(score), 2),
        "subscores": {
            "slope": round(float(sub_slope), 2),
            "flatness": round(float(sub_flat), 2),
            "canopy": round(float(sub_canopy), 2),
            "economy": round(float(s_econ), 2),
            "signal": round(float(sub_signal), 2),
            "road": round(float(sub_road), 2),
            "history": round(float(sub_history), 2),
        },
        "reason_zh": reason_zh,
        "warnings": warnings,
        "pad_a_slope_ok": bool(pad_a_slope_ok),
        "pad_clearance_ok": bool(pad_clearance_ok),
        "in_bounds": bool(in_bounds),
        "_tier": tier,
        "_corridor_chm_max": corridor_chm_max,
    }
    if constraints.get("field_priority"):
        # Evaluate unrounded distances. A match is a planning filter for A,
        # not a statement about vehicle access, pad B or actual flight safety.
        candidate["field_match"] = bool(
            in_bounds and pad_a_slope_ok and bundle["has_chm"] and pad_clearance_ok
            and constraints["min_dist_m"] <= dist_m <= constraints["max_dist_m"]
            and road_dist_raw is not None and 1.5 <= road_dist_raw <= max_road_dist
        )
    return candidate


# ---------------------------------------------------------------------------
# Road-Shoulder & Historical-Yard Explicit Candidate Seed Generators
# ---------------------------------------------------------------------------


def _nms_point_list(
    xs: np.ndarray,
    ys: np.ndarray,
    scores: np.ndarray,
    max_points: int,
    min_radius_m: float,
) -> List[Tuple[float, float, float]]:
    if xs.size == 0:
        return []
    order = np.lexsort((ys, xs, -scores))
    r2 = min_radius_m * min_radius_m
    selected: List[Tuple[float, float, float]] = []
    for idx in order:
        x = float(xs[idx])
        y = float(ys[idx])
        s = float(scores[idx])
        if all((x - sx) * (x - sx) + (y - sy) * (y - sy) >= r2 for sx, sy, _ in selected):
            selected.append((x, y, s))
            if len(selected) >= max_points:
                break
    return selected


def _generate_road_shoulder_seeds(
    bundle: Dict[str, Any],
    road_hist: Dict[str, Any],
    score_grid: np.ndarray,
    max_slope_deg: float,
    ref_b: Optional[Tuple[float, float]] = None,
    min_dist_m: Optional[float] = None,
    max_dist_m: Optional[float] = None,
    max_seeds: int = 40,
    step_m: float = 10.0,
) -> List[Tuple[float, float, bool]]:
    """Sample road polylines every ~10m and offset laterally +/-(5, 10, 16, 24)m onto road shoulders."""
    roads = road_hist.get("roads_local") or []
    if not roads or not road_hist["road_grid_available"]:
        return []

    x_min, x_max = bundle["x_min"], bundle["x_max"]
    y_min, y_max = bundle["y_min"], bundle["y_max"]
    bx_lo, bx_hi = x_min + EDGE_MARGIN_M, x_max - EDGE_MARGIN_M
    by_lo, by_hi = y_min + EDGE_MARGIN_M, y_max - EDGE_MARGIN_M

    cand_x: List[float] = []
    cand_y: List[float] = []

    for rd in roads:
        pts = rd.get("points")
        if not isinstance(pts, list) or len(pts) < 2:
            continue
        for i in range(len(pts) - 1):
            p0, p1 = pts[i], pts[i + 1]
            if len(p0) < 2 or len(p1) < 2:
                continue
            x0, y0 = float(p0[0]), float(p0[1])
            x1, y1 = float(p1[0]), float(p1[1])
            seg_len = math.hypot(x1 - x0, y1 - y0)
            if seg_len < 1.5:
                continue
            # Quick bounding-box reject for segments well outside scene
            if (
                max(x0, x1) < x_min - 30.0
                or min(x0, x1) > x_max + 30.0
                or max(y0, y1) < y_min - 30.0
                or min(y0, y1) > y_max + 30.0
            ):
                continue
            nx_v = -(y1 - y0) / seg_len
            ny_v = (x1 - x0) / seg_len
            n_samp = max(1, int(math.floor(seg_len / step_m)))
            for s_idx in range(n_samp):
                t = (s_idx + 0.5) / float(n_samp)
                px = x0 + t * (x1 - x0)
                py = y0 + t * (y1 - y0)
                for off in _SHOULDER_OFFSETS_M:
                    for sign in (-1.0, 1.0):
                        sx = px + sign * off * nx_v
                        sy = py + sign * off * ny_v
                        if bx_lo <= sx <= bx_hi and by_lo <= sy <= by_hi:
                            cand_x.append(sx)
                            cand_y.append(sy)

    if not cand_x:
        return []

    xs = np.array(cand_x, dtype=np.float64)
    ys = np.array(cand_y, dtype=np.float64)

    d_any = _bilinear_array(road_hist["d_any_grid"], xs, ys, x_min, x_max, y_min, y_max)
    valid = (d_any >= 2.0) & (d_any <= 32.0)

    if ref_b is not None:
        dist_b = np.hypot(xs - ref_b[0], ys - ref_b[1])
        valid = valid & (dist_b >= ABS_MIN_DIST_M)
    else:
        dist_b = None

    if not np.any(valid):
        return []

    xs = xs[valid]
    ys = ys[valid]
    if dist_b is not None:
        dist_b = dist_b[valid]

    slp = _bilinear_array(bundle["slope_grid"], xs, ys, x_min, x_max, y_min, y_max)
    scr = _bilinear_array(score_grid, xs, ys, x_min, x_max, y_min, y_max)

    # Strongly prioritize slope-feasible & distance-feasible shoulder seeds in coarse selection
    rank_val = scr - np.where(slp > max_slope_deg, 14.0 + 1.8 * (slp - max_slope_deg), 0.0)
    if dist_b is not None and min_dist_m is not None and max_dist_m is not None:
        in_rng = (dist_b >= min_dist_m) & (dist_b <= max_dist_m)
        rank_val = rank_val + np.where(in_rng, 18.0, 0.0)

    picked = _nms_point_list(xs, ys, rank_val, max_seeds, min_radius_m=16.0)
    return [(x, y, False) for x, y, _ in picked]


def _generate_hist_yard_seeds(
    bundle: Dict[str, Any],
    road_hist: Dict[str, Any],
    score_grid: np.ndarray,
    max_slope_deg: float,
    clusters: Sequence[Tuple[float, float, int]],
    ref_b: Optional[Tuple[float, float]] = None,
    min_dist_m: Optional[float] = None,
    max_dist_m: Optional[float] = None,
    per_cluster_keep: int = 5,
    prefer_road_shoulder: bool = True,
) -> List[Tuple[float, float, bool]]:
    """Sample concentric rings r in [5, 12, 20, 28]m x 16 angles around historical yard centroids."""
    if not clusters:
        return []

    x_min, x_max = bundle["x_min"], bundle["x_max"]
    y_min, y_max = bundle["y_min"], bundle["y_max"]
    bx_lo, bx_hi = x_min + EDGE_MARGIN_M, x_max - EDGE_MARGIN_M
    by_lo, by_hi = y_min + EDGE_MARGIN_M, y_max - EDGE_MARGIN_M
    cos_a = np.cos(_YARD_RING_ANGLES)
    sin_a = np.sin(_YARD_RING_ANGLES)
    has_road_grid = bool(road_hist["road_grid_available"])

    out: List[Tuple[float, float, bool]] = []
    for yx, yy, _ in clusters[:8]:
        ring_x = [yx]
        ring_y = [yy]
        for r in _YARD_RING_RADII:
            ring_x.extend((yx + r * cos_a).tolist())
            ring_y.extend((yy + r * sin_a).tolist())
        xs = np.array(ring_x, dtype=np.float64)
        ys = np.array(ring_y, dtype=np.float64)

        valid = (xs >= bx_lo) & (xs <= bx_hi) & (ys >= by_lo) & (ys <= by_hi)
        if ref_b is not None:
            dist_b = np.hypot(xs - ref_b[0], ys - ref_b[1])
            valid = valid & (dist_b >= ABS_MIN_DIST_M)
        else:
            dist_b = None

        if not np.any(valid):
            continue

        xs = xs[valid]
        ys = ys[valid]
        if dist_b is not None:
            dist_b = dist_b[valid]

        slp = _bilinear_array(bundle["slope_grid"], xs, ys, x_min, x_max, y_min, y_max)
        scr = _bilinear_array(score_grid, xs, ys, x_min, x_max, y_min, y_max)
        rank_val = scr - np.where(slp > max_slope_deg, 14.0 + 1.8 * (slp - max_slope_deg), 0.0)

        if has_road_grid and prefer_road_shoulder:
            d_any = _bilinear_array(road_hist["d_any_grid"], xs, ys, x_min, x_max, y_min, y_max)
            # Favor 3..28m road shoulder over road centerline (<2m)
            rank_val = rank_val + np.where((d_any >= 3.0) & (d_any <= 28.0), 8.0, 0.0)
            rank_val = rank_val - np.where(d_any < 1.8, 12.0, 0.0)

        if dist_b is not None and min_dist_m is not None and max_dist_m is not None:
            rank_val = rank_val + np.where((dist_b >= min_dist_m) & (dist_b <= max_dist_m), 15.0, 0.0)

        picked = _nms_point_list(xs, ys, rank_val, per_cluster_keep, min_radius_m=8.0)
        for px, py, _ in picked:
            out.append((px, py, False))
    return out


def _nudge_road_centerline_seeds(
    bundle: Dict[str, Any],
    road_hist: Dict[str, Any],
    seeds: Sequence[Tuple[float, float, bool]],
    max_slope_deg: float,
    ref_b: Optional[Tuple[float, float]] = None,
) -> List[Tuple[float, float, bool]]:
    """For seeds sitting directly on the road (<3m), propose outward shoulder-nudged variants (3..15m)."""
    if not road_hist["road_grid_available"] or not seeds:
        return list(seeds)

    x_min, x_max = bundle["x_min"], bundle["x_max"]
    y_min, y_max = bundle["y_min"], bundle["y_max"]
    bx_lo, bx_hi = x_min + EDGE_MARGIN_M, x_max - EDGE_MARGIN_M
    by_lo, by_hi = y_min + EDGE_MARGIN_M, y_max - EDGE_MARGIN_M
    d_any_grid = road_hist["d_any_grid"]
    slope_grid = bundle["slope_grid"]

    augmented: List[Tuple[float, float, bool]] = list(seeds)
    nudge_dirs = _AZIMUTH_DIRS
    nudge_steps = (4.0, 7.0, 11.0, 15.0)

    for ax, ay, is_nudged in seeds:
        if is_nudged:
            continue
        d0 = _bilinear_scalar(d_any_grid, ax, ay, x_min, x_max, y_min, y_max)
        if not math.isfinite(d0) or d0 >= 3.0:
            continue
        best_pt: Optional[Tuple[float, float]] = None
        best_metric = -1e9
        for ux, uy in nudge_dirs:
            for st in nudge_steps:
                nx_p = ax + ux * st
                ny_p = ay + uy * st
                if not (bx_lo <= nx_p <= bx_hi and by_lo <= ny_p <= by_hi):
                    continue
                if ref_b is not None and math.hypot(nx_p - ref_b[0], ny_p - ref_b[1]) < ABS_MIN_DIST_M:
                    continue
                dn = _bilinear_scalar(d_any_grid, nx_p, ny_p, x_min, x_max, y_min, y_max)
                if dn < 3.0 or dn > 22.0:
                    continue
                sn = _bilinear_scalar(slope_grid, nx_p, ny_p, x_min, x_max, y_min, y_max)
                metric = float(_score_road_arr(np.array([dn]))[0]) - max(0.0, sn - max_slope_deg) * 4.0 - sn * 0.8
                if metric > best_metric:
                    best_metric = metric
                    best_pt = (nx_p, ny_p)
        if best_pt is not None:
            augmented.append((best_pt[0], best_pt[1], True))
    return augmented


def _dedup_seeds(
    seeds: Sequence[Tuple[float, float, bool]],
    min_sep_m: float = 4.0,
) -> List[Tuple[float, float, bool]]:
    r2 = min_sep_m * min_sep_m
    kept: List[Tuple[float, float, bool]] = []
    for x, y, nudged in seeds:
        if all((x - kx) ** 2 + (y - ky) ** 2 >= r2 for kx, ky, _ in kept):
            kept.append((x, y, nudged))
    return kept


# ---------------------------------------------------------------------------
# Spatial NMS & Candidate Extraction
# ---------------------------------------------------------------------------


def _nms_grid_points(
    xx: np.ndarray,
    yy: np.ndarray,
    score_grid: np.ndarray,
    valid_mask: np.ndarray,
    max_points: int,
    min_radius_m: float,
) -> List[Tuple[float, float, float]]:
    """Deterministic greedy spatial NMS on a 2D score grid."""
    ys_idx, xs_idx = np.nonzero(valid_mask)
    if xs_idx.size == 0:
        return []
    scores = score_grid[ys_idx, xs_idx]
    px = xx[ys_idx, xs_idx]
    py = yy[ys_idx, xs_idx]

    order = np.lexsort((py, px, -scores))
    r2 = min_radius_m * min_radius_m
    selected: List[Tuple[float, float, float]] = []
    for idx in order:
        x = float(px[idx])
        y = float(py[idx])
        s = float(scores[idx])
        ok = True
        for sx, sy, _ in selected:
            if (x - sx) * (x - sx) + (y - sy) * (y - sy) < r2:
                ok = False
                break
        if ok:
            selected.append((x, y, s))
            if len(selected) >= max_points:
                break
    return selected


def _collect_tiered_coarse_points(
    bundle: Dict[str, Any],
    score_grid: np.ndarray,
    dist_grid: np.ndarray,
    slope_target: np.ndarray,
    max_slope_limit: float,
    min_dist_m: float,
    max_dist_m: float,
    road_dist_grid: Optional[np.ndarray] = None,
    max_road_dist_m: Optional[float] = None,
    target_pool: int = 56,
    pre_nms_m: float = 20.0,
) -> List[Tuple[float, float]]:
    """Collect spatially diverse grid points across road-sweet -> strict -> soft tiers."""
    interior = bundle["interior_mask"] & (dist_grid >= ABS_MIN_DIST_M)
    if not np.any(interior):
        interior = dist_grid >= 5.0
    if not np.any(interior):
        interior = np.ones_like(dist_grid, dtype=bool)

    chm = bundle["chm_grid"]
    strict_base = (
        interior
        & (slope_target <= max_slope_limit)
        & (dist_grid >= min_dist_m)
        & (dist_grid <= max_dist_m)
    )

    tier_masks: List[np.ndarray] = []
    if road_dist_grid is not None and max_road_dist_m is not None:
        road_sweet = (road_dist_grid >= 1.5) & (road_dist_grid <= max_road_dist_m)
        tier_masks.append(strict_base & road_sweet & (chm < 3.0))
        tier_masks.append(strict_base & road_sweet)

    tier_masks.extend(
        [
            strict_base & (chm < 3.0),
            strict_base,
            interior
            & (slope_target <= max_slope_limit + 6.0)
            & (dist_grid >= max(ABS_MIN_DIST_M, min_dist_m * 0.65))
            & (dist_grid <= max_dist_m * 1.35),
            interior,
        ]
    )

    pts: List[Tuple[float, float]] = []
    r2 = (pre_nms_m * 0.75) ** 2
    for mask in tier_masks:
        if len(pts) >= target_pool:
            break
        picked = _nms_grid_points(bundle["xx"], bundle["yy"], score_grid, mask, target_pool, pre_nms_m)
        for x, y, _ in picked:
            if all((x - px) ** 2 + (y - py) ** 2 >= r2 for px, py in pts):
                pts.append((x, y))
                if len(pts) >= target_pool:
                    break
    return pts


def _select_final_candidates(
    evaluated: List[Dict[str, Any]],
    top_k: int,
    mode: str,
    nms_radius_m: float = NMS_RADIUS_M,
) -> List[Dict[str, Any]]:
    """Apply optional field priority before spatial NMS, then rank by score."""
    ordered = sorted(
        evaluated,
        key=lambda c: (
            not c.get("field_match", False),
            -float(c["score"]),
            int(c["_tier"]),
            round(c["pad_a_xy"][0], 3),
            round(c["pad_a_xy"][1], 3),
            round(c["pad_b_xy"][0], 3),
            round(c["pad_b_xy"][1], 3),
        ),
    )

    def _run_nms(radius: float, joint_both_distinct: bool) -> List[Dict[str, Any]]:
        r2 = radius * radius
        out: List[Dict[str, Any]] = []
        for cand in ordered:
            ax, ay = cand["pad_a_xy"]
            bx, by = cand["pad_b_xy"]
            too_close = False
            for prev in out:
                pax, pay = prev["pad_a_xy"]
                pbx, pby = prev["pad_b_xy"]
                da2 = (ax - pax) ** 2 + (ay - pay) ** 2
                db2 = (bx - pbx) ** 2 + (by - pby) ** 2
                if mode in ("auto", "fix_b"):
                    if da2 < r2:
                        too_close = True
                        break
                elif mode == "fix_a":
                    if db2 < r2:
                        too_close = True
                        break
                else:  # joint
                    if joint_both_distinct:
                        if da2 < r2 or db2 < (radius * 0.75) ** 2:
                            too_close = True
                            break
                    else:
                        if da2 < r2 and db2 < r2:
                            too_close = True
                            break
            if not too_close:
                out.append(cand)
                if len(out) >= top_k:
                    break
        return out

    chosen = _run_nms(nms_radius_m, joint_both_distinct=True)
    if len(chosen) < top_k and mode == "joint":
        chosen = _run_nms(nms_radius_m, joint_both_distinct=False)
    if len(chosen) < top_k:
        chosen = _run_nms(15.0, joint_both_distinct=False)
    if len(chosen) < top_k:
        for cand in ordered:
            if cand not in chosen:
                chosen.append(cand)
                if len(chosen) >= top_k:
                    break

    # Filling the last slots after NMS may reintroduce a higher-ranked match.
    if chosen and "field_match" in chosen[0]:
        chosen.sort(key=lambda c: (not c["field_match"], -c["score"]))

    result: List[Dict[str, Any]] = []
    for idx, cand in enumerate(chosen[:top_k], start=1):
        clean = {k: v for k, v in cand.items() if not k.startswith("_")}
        clean["rank"] = int(idx)
        result.append(clean)
    return result


# ---------------------------------------------------------------------------
# Grid Suitability & 64x64 Heatmap Generation (Road + History Same-Source)
# ---------------------------------------------------------------------------


def _build_pad_a_grid_score(
    bundle: Dict[str, Any],
    road_hist: Dict[str, Any],
    ref_bx: float,
    ref_by: float,
    ref_bz: float,
    constraints: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Pad A suitability grid (ny, nx) using all 7 subscores (same-source as fine score)."""
    xx = bundle["xx"]
    yy = bundle["yy"]
    z_grid = bundle["z_grid"]

    dist_grid = np.hypot(ref_bx - xx, ref_by - yy)
    dz_grid = ref_bz - z_grid

    s_slope = _score_slope_arr(bundle["slope_grid"], bundle["slope_3x3_max"], constraints["max_slope_deg"])
    s_flat = _score_flatness_arr(bundle["flatness_3m_grid"], bundle["planar_resid_5x5"])
    s_pad_canopy = _score_pad_canopy_arr(bundle["chm_grid"], bundle["chm_3x3_mean"], bundle["open_frac_5x5"])
    s_corr_canopy, s_los = _corridor_grid_to_fixed_point(bundle, ref_bx, ref_by, ref_bz, grid_is_pad_a=True)
    s_canopy = 0.64 * s_pad_canopy + 0.36 * s_corr_canopy
    s_econ = _score_economy_arr(
        dist_grid, dz_grid, constraints["min_dist_m"], constraints["max_dist_m"], constraints["payload_kg"]
    )
    s_sig = 0.55 * bundle["sky_view_grid"] + 0.45 * s_los
    s_road = road_hist["road_score_grid"]
    s_hist = road_hist["history_score_grid"]

    w = _PREFER_WEIGHTS[constraints["prefer"]]
    total = (
        w["slope"] * s_slope
        + w["flatness"] * s_flat
        + w["canopy"] * s_canopy
        + w["economy"] * s_econ
        + w["signal"] * s_sig
        + w["road"] * s_road
        + w["history"] * s_hist
    )
    # Match fine-evaluation soft constraint penalties so heatmap & candidate score are strictly same-source
    slope_excess = np.maximum(bundle["slope_grid"] - constraints["max_slope_deg"], 0.0)
    slope_pen = np.where(
        slope_excess <= 2.0,
        2.0 * slope_excess,
        4.0 + 3.5 * (slope_excess - 2.0),
    )
    dist_viol = (dist_grid < constraints["min_dist_m"] - 0.5) | (dist_grid > constraints["max_dist_m"] + 0.5)
    total = total - slope_pen - np.where(dist_viol, 12.0, 0.0)
    return np.clip(total, 0.0, 100.0), dist_grid


def _build_pad_b_grid_score(
    bundle: Dict[str, Any],
    road_hist: Dict[str, Any],
    fixed_ax: float,
    fixed_ay: float,
    fixed_az: float,
    constraints: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Pad B suitability grid (ny, nx) relative to fixed Pad A."""
    xx = bundle["xx"]
    yy = bundle["yy"]
    z_grid = bundle["z_grid"]

    dist_grid = np.hypot(xx - fixed_ax, yy - fixed_ay)
    dz_grid = z_grid - fixed_az

    b_max_slope = min(35.0, constraints["max_slope_deg"] + 8.0)
    s_slope = _score_slope_arr(bundle["slope_grid"], bundle["slope_3x3_max"], b_max_slope)
    s_flat = _score_flatness_arr(bundle["flatness_3m_grid"], bundle["planar_resid_5x5"])
    s_pad_canopy = _score_pad_canopy_arr(bundle["chm_grid"], bundle["chm_3x3_mean"], bundle["open_frac_5x5"])
    s_corr_canopy, s_los = _corridor_grid_to_fixed_point(bundle, fixed_ax, fixed_ay, fixed_az, grid_is_pad_a=False)
    s_canopy = 0.65 * s_pad_canopy + 0.35 * s_corr_canopy
    s_econ = _score_economy_arr(
        dist_grid, dz_grid, constraints["min_dist_m"], constraints["max_dist_m"], constraints["payload_kg"]
    )
    s_sig = 0.55 * bundle["sky_view_grid"] + 0.45 * s_los
    s_load = road_hist["loading_score_grid"]

    w = _PREFER_WEIGHTS[constraints["prefer"]]
    w_non_road = w["slope"] + w["flatness"] + w["canopy"] + w["economy"] + w["signal"] + w["history"]
    total = (
        w["slope"] * s_slope
        + w["flatness"] * s_flat
        + w["canopy"] * s_canopy
        + w["economy"] * s_econ
        + w["signal"] * s_sig
        + w["history"] * s_load
    ) / max(w_non_road, 1e-6)
    return np.clip(total, 0.0, 100.0), dist_grid


def _render_heatmap_64x64(
    bundle: Dict[str, Any],
    pad_a_score_grid: np.ndarray,
    ref_bx: float,
    ref_by: float,
    constraints: Dict[str, Any],
    mask_near_b: bool = True,
) -> Dict[str, Any]:
    """Sample 64x64 Pad A suitability heatmap aligned with v2.1 road+history score."""
    x_min, x_max = bundle["x_min"], bundle["x_max"]
    y_min, y_max = bundle["y_min"], bundle["y_max"]
    nx_h = HEATMAP_N
    ny_h = HEATMAP_N

    xs_h = x_min + (np.arange(nx_h, dtype=np.float64) + 0.5) / float(nx_h) * (x_max - x_min)
    ys_h = y_min + (np.arange(ny_h, dtype=np.float64) + 0.5) / float(ny_h) * (y_max - y_min)
    hx, hy = np.meshgrid(xs_h, ys_h)

    vals = _bilinear_array(pad_a_score_grid, hx, hy, x_min, x_max, y_min, y_max)
    slopes = _bilinear_array(bundle["slope_grid"], hx, hy, x_min, x_max, y_min, y_max)

    in_margin = (
        (hx >= x_min + EDGE_MARGIN_M)
        & (hx <= x_max - EDGE_MARGIN_M)
        & (hy >= y_min + EDGE_MARGIN_M)
        & (hy <= y_max - EDGE_MARGIN_M)
    )
    hard_slope_cap = 45.0
    invalid = (~in_margin) | (slopes > hard_slope_cap)
    if mask_near_b:
        dist_b = np.hypot(hx - ref_bx, hy - ref_by)
        invalid = invalid | (dist_b < ABS_MIN_DIST_M)

    out = np.where(invalid, -1.0, np.clip(vals, 0.0, 100.0))
    values_list = [round(float(v), 1) for v in out.ravel(order="C")]

    return {
        "target": "pad_a",
        "nx": nx_h,
        "ny": ny_h,
        "x_min": float(x_min),
        "x_max": float(x_max),
        "y_min": float(y_min),
        "y_max": float(y_max),
        "values": values_list,
    }


# ---------------------------------------------------------------------------
# Summary Builder (Baseline Comparison Against Default Pads & Default Road Dist)
# ---------------------------------------------------------------------------


def _build_summary_zh(
    site_id: str,
    mode: str,
    top_cand: Dict[str, Any],
    default_eval: Dict[str, Any],
    road_hist: Dict[str, Any],
    n_candidates: int,
) -> str:
    mode_labels = {
        "auto": "智能选坪 A",
        "fix_b": "固定装载点 B 优选起降坪 A",
        "fix_a": "固定起降坪 A 优选装载点 B",
        "joint": "A/B 联合优选",
    }
    mlabel = mode_labels.get(mode, mode)
    d_score = float(default_eval["score"])
    c_score = float(top_cand["score"])
    delta_score = c_score - d_score

    d_slope_a = float(default_eval["slope_a_deg"])
    c_slope_a = float(top_cand["slope_a_deg"])
    d_flat_a = float(default_eval["flatness_a_m"])
    c_flat_a = float(top_cand["flatness_a_m"])

    def_rd = road_hist.get("default_padA_road_dist_m")
    if def_rd is None:
        def_rd = default_eval.get("road_dist_m")
    top_rd = top_cand.get("road_dist_m")

    def_rd_str = f"{def_rd:.1f}m" if def_rd is not None else "未知（缓存缺失）"
    top_rd_str = f"{top_rd:.1f}m" if top_rd is not None else "未知（缓存缺失）"

    if top_rd is not None and top_cand.get("near_road_ok"):
        if top_rd <= 22.0:
            road_note = f"距真实道路表面 {top_rd_str}（通行待核实）"
        else:
            road_note = f"距真实道路表面 {top_rd_str}（附近有道路）"
    elif top_rd is not None:
        road_note = f"距真实道路表面 {top_rd_str}"
    else:
        road_note = "道路矢量缓存缺失"

    yd = top_cand.get("yard_dist_m")
    yn = int(top_cand.get("nearest_yard_sorties", 0))
    if yd is not None:
        yard_note = f"距历史堆放坪 {yd:.1f}m（{yn} 点）"
    elif road_hist["json_available"] and road_hist["n_hist_base_points"] == 0:
        yard_note = "框内无实测起降样本"
    else:
        yard_note = "无历史堆放坪记录"

    haul_desc = "下坡吊运" if top_cand["dz_m"] >= 0.0 else "上坡吊运"
    if mode == "fix_a":
        cmp_part = (
            f"固定起降坪 A 坡度 {c_slope_a:.1f}°、{road_note}（默认 A 距路 {def_rd_str}）；"
            f"对比默认装载点 B（评分 {d_score:.1f}，航距 {default_eval['distance_m']:.0f}m，"
            f"坡度 {default_eval['slope_b_deg']:.1f}°），首选装载点 B 坡度 {top_cand['slope_b_deg']:.1f}°、"
            f"局部高差 {top_cand['flatness_b_m']:.1f}m，综合评分变化 {delta_score:+.1f} 分。"
        )
    else:
        cmp_part = (
            f"对比默认起降坪 A（评分 {d_score:.1f}，坡度 {d_slope_a:.1f}°，距路 {def_rd_str}，"
            f"局部高差 {d_flat_a:.1f}m），首选方案评分变化 {delta_score:+.1f} 分，"
            f"{road_note}、{yard_note}、坡度 {c_slope_a:.1f}°（{c_slope_a - d_slope_a:+.1f}°）、"
            f"局部高差 {c_flat_a:.1f}m。"
        )

    warn_note = ""
    if top_cand["warnings"]:
        warn_note = f" 提示：{top_cand['warnings'][0]}。"

    return (
        f"场景 {site_id}（{mlabel}）共生成 {n_candidates} 个候选方案。"
        f"首选方案综合评分 {c_score:.1f}，航距 {top_cand['distance_m']:.0f}m"
        f"（高差 {top_cand['dz_m']:+.0f}m，{haul_desc}）。"
        f"{cmp_part}{warn_note}"
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def recommend_pads(
    site_id: str,
    mode: str = "auto",
    pad_a_xy: Optional[Sequence[float]] = None,
    pad_b_xy: Optional[Sequence[float]] = None,
    constraints: Optional[dict] = None,
    top_k: int = 5,
    scenes_dir: Optional[Union[str, Path]] = None,
    road_hist_dir: Optional[Union[str, Path]] = None,
) -> dict:
    """Recommend top-K takeoff/landing Pad A & loading Pad B pairs for a Zhushan scene."""
    t0 = time.perf_counter()

    if not isinstance(mode, str) or mode not in VALID_MODES:
        raise ValueError(f"非法 mode: {mode!r}，可选值: {list(VALID_MODES)}")

    k = _parse_top_k(top_k)
    cfg = _parse_constraints(constraints)
    sdir = _resolve_scene_dir(site_id, scenes_dir=scenes_dir)
    bundle = _load_scene_bundle(sdir)
    road_hist = _load_road_hist_bundle(
        site_id=site_id.strip(),
        bundle=bundle,
        scenes_dir=scenes_dir,
        road_hist_dir=road_hist_dir,
    )

    x_min, x_max = bundle["x_min"], bundle["x_max"]
    y_min, y_max = bundle["y_min"], bundle["y_max"]
    z_grid = bundle["z_grid"]

    parsed_a = _parse_xy(pad_a_xy, "pad_a_xy", x_min, x_max, y_min, y_max)
    parsed_b = _parse_xy(pad_b_xy, "pad_b_xy", x_min, x_max, y_min, y_max)

    def_a = bundle["default_pad_A"]
    def_b = bundle["default_pad_B"]

    # Baseline evaluation of scene default pads for summary comparison
    default_eval = _evaluate_pair_fine(
        bundle, road_hist, def_a[0], def_a[1], def_b[0], def_b[1], cfg, mode
    )

    evaluated_pool: List[Dict[str, Any]] = []

    if mode in ("auto", "fix_b"):
        bx, by = parsed_b if parsed_b is not None else (def_b[0], def_b[1])
        bz = _bilinear_scalar(z_grid, bx, by, x_min, x_max, y_min, y_max)

        pad_a_grid, dist_grid = _build_pad_a_grid_score(bundle, road_hist, bx, by, bz, cfg)
        coarse_grid_a = _collect_tiered_coarse_points(
            bundle=bundle,
            score_grid=pad_a_grid,
            dist_grid=dist_grid,
            slope_target=bundle["slope_grid"],
            max_slope_limit=cfg["max_slope_deg"],
            min_dist_m=cfg["min_dist_m"],
            max_dist_m=cfg["max_dist_m"],
            road_dist_grid=road_hist["d_any_grid"],
            max_road_dist_m=cfg["max_road_dist_m"],
            target_pool=max(48, k * 6),
            pre_nms_m=20.0,
        )

        # Explicit road-shoulder & historical-yard neighborhood seeds
        shoulder_seeds = _generate_road_shoulder_seeds(
            bundle=bundle,
            road_hist=road_hist,
            score_grid=pad_a_grid,
            max_slope_deg=cfg["max_slope_deg"],
            ref_b=(bx, by),
            min_dist_m=cfg["min_dist_m"],
            max_dist_m=cfg["max_dist_m"],
            max_seeds=40,
        )
        yard_seeds = _generate_hist_yard_seeds(
            bundle=bundle,
            road_hist=road_hist,
            score_grid=pad_a_grid,
            max_slope_deg=cfg["max_slope_deg"],
            clusters=road_hist["yard_xy_n"],
            ref_b=(bx, by),
            min_dist_m=cfg["min_dist_m"],
            max_dist_m=cfg["max_dist_m"],
            per_cluster_keep=5,
            prefer_road_shoulder=True,
        )

        all_seeds_a: List[Tuple[float, float, bool]] = (
            [(x, y, False) for x, y in coarse_grid_a] + shoulder_seeds + yard_seeds
        )
        def_a_in = (
            (x_min + EDGE_MARGIN_M <= def_a[0] <= x_max - EDGE_MARGIN_M)
            and (y_min + EDGE_MARGIN_M <= def_a[1] <= y_max - EDGE_MARGIN_M)
        )
        if def_a_in and math.hypot(bx - def_a[0], by - def_a[1]) >= ABS_MIN_DIST_M:
            all_seeds_a.append((def_a[0], def_a[1], False))

        all_seeds_a = _nudge_road_centerline_seeds(
            bundle, road_hist, all_seeds_a, cfg["max_slope_deg"], ref_b=(bx, by)
        )
        all_seeds_a = _dedup_seeds(all_seeds_a, min_sep_m=4.0)

        for ax, ay, nudged in all_seeds_a:
            evaluated_pool.append(
                _evaluate_pair_fine(bundle, road_hist, ax, ay, bx, by, cfg, mode, nudged_shoulder=nudged)
            )

        candidates = _select_final_candidates(evaluated_pool, k, mode)
        heatmap = _render_heatmap_64x64(bundle, pad_a_grid, bx, by, cfg, mask_near_b=True)

    elif mode == "fix_a":
        ax, ay = parsed_a if parsed_a is not None else (def_a[0], def_a[1])
        az = _bilinear_scalar(z_grid, ax, ay, x_min, x_max, y_min, y_max)

        pad_b_grid, dist_grid = _build_pad_b_grid_score(bundle, road_hist, ax, ay, az, cfg)
        b_max_slope = min(35.0, cfg["max_slope_deg"] + 8.0)
        coarse_b = _collect_tiered_coarse_points(
            bundle=bundle,
            score_grid=pad_b_grid,
            dist_grid=dist_grid,
            slope_target=bundle["slope_grid"],
            max_slope_limit=b_max_slope,
            min_dist_m=cfg["min_dist_m"],
            max_dist_m=cfg["max_dist_m"],
            target_pool=max(56, k * 7),
            pre_nms_m=20.0,
        )
        # Seed B around historical far loading spots too
        loading_seeds = _generate_hist_yard_seeds(
            bundle=bundle,
            road_hist=road_hist,
            score_grid=pad_b_grid,
            max_slope_deg=b_max_slope,
            clusters=road_hist["loading_xy_n"],
            ref_b=(ax, ay),
            min_dist_m=cfg["min_dist_m"],
            max_dist_m=cfg["max_dist_m"],
            per_cluster_keep=4,
            prefer_road_shoulder=False,
        )
        all_b: List[Tuple[float, float, bool]] = [(x, y, False) for x, y in coarse_b] + loading_seeds
        def_b_in = (
            (x_min + EDGE_MARGIN_M <= def_b[0] <= x_max - EDGE_MARGIN_M)
            and (y_min + EDGE_MARGIN_M <= def_b[1] <= y_max - EDGE_MARGIN_M)
        )
        if def_b_in and math.hypot(def_b[0] - ax, def_b[1] - ay) >= ABS_MIN_DIST_M:
            all_b.append((def_b[0], def_b[1], False))
        all_b = _dedup_seeds(all_b, min_sep_m=4.0)

        for bx, by, _ in all_b:
            evaluated_pool.append(_evaluate_pair_fine(bundle, road_hist, ax, ay, bx, by, cfg, mode))

        candidates = _select_final_candidates(evaluated_pool, k, mode)
        ref_b = candidates[0]["pad_b_xy"] if candidates else [def_b[0], def_b[1]]
        ref_bz = _bilinear_scalar(z_grid, ref_b[0], ref_b[1], x_min, x_max, y_min, y_max)
        pad_a_grid, _ = _build_pad_a_grid_score(bundle, road_hist, ref_b[0], ref_b[1], ref_bz, cfg)
        heatmap = _render_heatmap_64x64(bundle, pad_a_grid, ref_b[0], ref_b[1], cfg, mask_near_b=True)

        if cfg["field_priority"]:
            heatmap = _render_heatmap_64x64(bundle, pad_b_grid, ax, ay, cfg)
            heatmap["target"] = "pad_b"

    else:  # mode == "joint"
        w = _PREFER_WEIGHTS[cfg["prefer"]]
        s_slope_a = _score_slope_arr(bundle["slope_grid"], bundle["slope_3x3_max"], cfg["max_slope_deg"])
        s_flat = _score_flatness_arr(bundle["flatness_3m_grid"], bundle["planar_resid_5x5"])
        s_can = _score_pad_canopy_arr(bundle["chm_grid"], bundle["chm_3x3_mean"], bundle["open_frac_5x5"])
        s_sky = bundle["sky_view_grid"]
        s_road = road_hist["road_score_grid"]
        s_hist = road_hist["history_score_grid"]

        w_non_econ = max(1e-6, 1.0 - w["economy"])
        intrinsic_a = (
            w["slope"] * s_slope_a
            + w["flatness"] * s_flat
            + w["canopy"] * s_can
            + w["signal"] * s_sky
            + w["road"] * s_road
            + w["history"] * s_hist
        ) / w_non_econ

        b_max_slope = min(35.0, cfg["max_slope_deg"] + 8.0)
        s_slope_b = _score_slope_arr(bundle["slope_grid"], bundle["slope_3x3_max"], b_max_slope)
        s_load_b = road_hist["loading_score_grid"]
        intrinsic_b = (
            0.30 * s_slope_b + 0.20 * s_flat + 0.22 * s_can + 0.13 * s_sky + 0.15 * s_load_b
        )

        interior = bundle["interior_mask"]
        if road_hist["road_grid_available"]:
            road_ok_mask = (road_hist["d_any_grid"] >= 1.5) & (road_hist["d_any_grid"] <= cfg["max_road_dist_m"])
            seeds_a_grid = _nms_grid_points(
                bundle["xx"], bundle["yy"], intrinsic_a,
                interior & (bundle["slope_grid"] <= cfg["max_slope_deg"]) & road_ok_mask, 24, 24.0
            )
        else:
            seeds_a_grid = []

        if len(seeds_a_grid) < 24:
            extra_strict = _nms_grid_points(
                bundle["xx"], bundle["yy"], intrinsic_a,
                interior & (bundle["slope_grid"] <= cfg["max_slope_deg"]), 32, 24.0
            )
            for pt in extra_strict:
                if all((pt[0] - p[0]) ** 2 + (pt[1] - p[1]) ** 2 >= 18.0 ** 2 for p in seeds_a_grid):
                    seeds_a_grid.append(pt)
                    if len(seeds_a_grid) >= 32:
                        break
        if len(seeds_a_grid) < 24:
            extra_all = _nms_grid_points(bundle["xx"], bundle["yy"], intrinsic_a, interior, 32, 24.0)
            for pt in extra_all:
                if all((pt[0] - p[0]) ** 2 + (pt[1] - p[1]) ** 2 >= 18.0 ** 2 for p in seeds_a_grid):
                    seeds_a_grid.append(pt)
                    if len(seeds_a_grid) >= 32:
                        break

        shoulder_a = _generate_road_shoulder_seeds(
            bundle=bundle,
            road_hist=road_hist,
            score_grid=intrinsic_a,
            max_slope_deg=cfg["max_slope_deg"],
            max_seeds=24,
        )
        yard_a = _generate_hist_yard_seeds(
            bundle=bundle,
            road_hist=road_hist,
            score_grid=intrinsic_a,
            max_slope_deg=cfg["max_slope_deg"],
            clusters=road_hist["yard_xy_n"],
            per_cluster_keep=4,
            prefer_road_shoulder=True,
        )
        raw_a_seeds: List[Tuple[float, float, bool]] = (
            [(p[0], p[1], False) for p in seeds_a_grid] + shoulder_a + yard_a
        )
        if parsed_a is not None:
            raw_a_seeds.append((parsed_a[0], parsed_a[1], False))
        raw_a_seeds.append((def_a[0], def_a[1], False))
        raw_a_seeds = _nudge_road_centerline_seeds(bundle, road_hist, raw_a_seeds, cfg["max_slope_deg"])
        raw_a_seeds = _dedup_seeds(raw_a_seeds, min_sep_m=8.0)

        seeds_b_grid = _nms_grid_points(bundle["xx"], bundle["yy"], intrinsic_b, interior, 32, 26.0)
        load_b_seeds = _generate_hist_yard_seeds(
            bundle=bundle,
            road_hist=road_hist,
            score_grid=intrinsic_b,
            max_slope_deg=b_max_slope,
            clusters=road_hist["loading_xy_n"],
            per_cluster_keep=3,
            prefer_road_shoulder=False,
        )
        raw_b_seeds: List[Tuple[float, float, bool]] = (
            [(p[0], p[1], False) for p in seeds_b_grid] + load_b_seeds
        )
        if parsed_b is not None:
            raw_b_seeds.append((parsed_b[0], parsed_b[1], False))
        raw_b_seeds.append((def_b[0], def_b[1], False))
        raw_b_seeds = _dedup_seeds(raw_b_seeds, min_sep_m=8.0)

        ax_arr = np.array([p[0] for p in raw_a_seeds], dtype=np.float64)
        ay_arr = np.array([p[1] for p in raw_a_seeds], dtype=np.float64)
        an_arr = [p[2] for p in raw_a_seeds]
        as_arr = _bilinear_array(intrinsic_a, ax_arr, ay_arr, x_min, x_max, y_min, y_max)
        az_arr = _bilinear_array(z_grid, ax_arr, ay_arr, x_min, x_max, y_min, y_max)
        asl_arr = _bilinear_array(bundle["slope_grid"], ax_arr, ay_arr, x_min, x_max, y_min, y_max)

        bx_arr = np.array([p[0] for p in raw_b_seeds], dtype=np.float64)
        by_arr = np.array([p[1] for p in raw_b_seeds], dtype=np.float64)
        bs_arr = _bilinear_array(intrinsic_b, bx_arr, by_arr, x_min, x_max, y_min, y_max)
        bz_arr = _bilinear_array(z_grid, bx_arr, by_arr, x_min, x_max, y_min, y_max)

        dist_mat = np.hypot(bx_arr[None, :] - ax_arr[:, None], by_arr[None, :] - ay_arr[:, None])
        dz_mat = bz_arr[None, :] - az_arr[:, None]
        econ_mat = _score_economy_arr(dist_mat, dz_mat, cfg["min_dist_m"], cfg["max_dist_m"], cfg["payload_kg"])

        pair_score = (
            (1.0 - w["economy"]) * (0.76 * as_arr[:, None] + 0.24 * bs_arr[None, :])
            + w["economy"] * econ_mat
        )
        strict_ok = (
            (dist_mat >= cfg["min_dist_m"])
            & (dist_mat <= cfg["max_dist_m"])
            & (asl_arr[:, None] <= cfg["max_slope_deg"])
        )
        valid_pair = dist_mat >= ABS_MIN_DIST_M
        rank_mat = np.where(valid_pair, pair_score + np.where(strict_ok, 40.0, 0.0), -1e9)

        flat_idx = np.argsort(-rank_mat.ravel(), kind="stable")
        nb = len(raw_b_seeds)
        a_counts: Dict[int, int] = {}
        coarse_pairs: List[Tuple[float, float, float, float, bool]] = []
        target_joint_pool = max(72, k * 9)
        for fi in flat_idx:
            if rank_mat.ravel()[fi] < -1e8:
                break
            ia = int(fi // nb)
            ib = int(fi % nb)
            if a_counts.get(ia, 0) >= 3:
                continue
            a_counts[ia] = a_counts.get(ia, 0) + 1
            coarse_pairs.append(
                (float(ax_arr[ia]), float(ay_arr[ia]), float(bx_arr[ib]), float(by_arr[ib]), an_arr[ia])
            )
            if len(coarse_pairs) >= target_joint_pool:
                break

        for ax, ay, bx, by, nudged in coarse_pairs:
            evaluated_pool.append(
                _evaluate_pair_fine(bundle, road_hist, ax, ay, bx, by, cfg, mode, nudged_shoulder=nudged)
            )

        candidates = _select_final_candidates(evaluated_pool, k, mode)
        ref_b = candidates[0]["pad_b_xy"] if candidates else [def_b[0], def_b[1]]
        ref_bz = _bilinear_scalar(z_grid, ref_b[0], ref_b[1], x_min, x_max, y_min, y_max)
        pad_a_grid, _ = _build_pad_a_grid_score(bundle, road_hist, ref_b[0], ref_b[1], ref_bz, cfg)
        heatmap = _render_heatmap_64x64(bundle, pad_a_grid, ref_b[0], ref_b[1], cfg, mask_near_b=True)

    if not candidates:
        raise ValueError(f"场景 {site_id} 无法生成有效起降点候选（场景数据可能异常）")

    # Compare the original and the two pinned endpoints under the same weights.
    reference = {k: v for k, v in default_eval.items() if not k.startswith("_")}
    pinned = None
    if parsed_a is not None and parsed_b is not None:
        pair = _evaluate_pair_fine(bundle, road_hist, *parsed_a, *parsed_b, cfg, mode)
        pinned = {k: v for k, v in pair.items() if not k.startswith("_")}

    comparison = {}
    if cfg["field_priority"]:
        comparison["yard_alternative"] = None
        best = candidates[0]
        if mode in ("auto", "fix_b") and best["yard_dist_m"] is not None:
            # Search before NMS, which may hide a useful nearby yard. Keep B fixed.
            alt = min(
                (c for c in evaluated_pool
                 if c["field_match"] and c["yard_dist_m"] is not None
                 and c["yard_dist_m"] < best["yard_dist_m"]),
                key=lambda c: (c["yard_dist_m"], -c["score"]),
                default=None,
            )
            if alt is not None:
                clean = {k: v for k, v in alt.items() if not k.startswith("_")}
                clean["rank"] = next(
                    (c["rank"] for c in candidates if c["pad_a_xy"] == alt["pad_a_xy"]),
                    None,
                )
                comparison["yard_alternative"] = clean

    summary_zh = _build_summary_zh(site_id, mode, candidates[0], default_eval, road_hist, len(candidates))
    if cfg["field_priority"] and not candidates[0]["field_match"]:
        summary_zh = "当前候选未能同时满足起降坪筛选条件，以下为放宽条件后的比较方案。" + summary_zh
    compute_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "site_id": str(site_id),
        "mode": str(mode),
        "default_pad_A": [float(def_a[0]), float(def_a[1]), round(float(def_a[2]), 3)],
        "default_pad_B": [float(def_b[0]), float(def_b[1]), round(float(def_b[2]), 3)],
        "bounds": {
            "x_min": float(x_min),
            "x_max": float(x_max),
            "y_min": float(y_min),
            "y_max": float(y_max),
        },
        "roads_local": road_hist["roads_local"],
        "hist_yards": road_hist["hist_yards"],
        "hist_loading_spots": road_hist["hist_loading_spots"],
        **comparison,
        "reference": reference,
        "pinned": pinned,
        "candidates": candidates,
        "heatmap": heatmap,
        "compute_ms": float(compute_ms),
        "summary_zh": str(summary_zh),
    }


__all__ = ["SIM_ROOT", "DEFAULT_SCENES_DIR", "DEFAULT_ROAD_HIST_DIR", "recommend_pads"]
