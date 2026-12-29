"""Physical + empirically calibrated mountain GNSS/RTK signal occlusion & dwell module.

Provides:
  - ``load_empirical_calibration``: loads ``empirical_calibration_signal_dwell.json``
    (matching the exact ``build_parquet_10hz.py`` schema) with well-calibrated fallback defaults.
  - ``EmpiricalDwellSampler``: hook/drop dwell duration sampler supporting both
    ``mode="v5_default"`` and ``mode="empirical_f10_7"`` (median or P25-P75 randomization).
  - ``compute_sky_occlusion_frac``: ultra-fast 8-azimuth horizon + Meta 1 m canopy
    obstruction query compatible with both ``TerrainQuery`` and ``_FastTerrainQuery``.
  - ``MountainSignalModel``: 3-state Hidden Markov RTK state machine
    (SINGLE_POINT / FLOAT / FIX), correlated satellite count, stochastic telemetry
    holdout, and Ornstein-Uhlenbeck (OU) slow position/velocity observation drift
    (strictly observation-only; never mutates ground-truth MuJoCo physics).
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np

from .spaces import (
    MUJOCO_OBS_DIM,
    MUJOCO_OBS_HIGH,
    MUJOCO_OBS_LOW,
    SIGNAL_OBS_DIM,
    SIGNAL_OBS_HIGH,
    SIGNAL_OBS_LOW,
    SIGNAL_POS_UNCERTAINTY_MAX_M,
    SIGNAL_RTK_MAX,
    SIGNAL_SAT_MAX,
    pack_signal_obs,
)

# ---------------------------------------------------------------------------
# RTK state constants
# ---------------------------------------------------------------------------
RTK_SINGLE: int = 0
RTK_FLOAT: int = 1
RTK_FIX: int = 2

RTK_STATE_NAMES: Dict[int, str] = {
    RTK_SINGLE: "SINGLE_POINT",
    RTK_FLOAT: "FLOAT",
    RTK_FIX: "FIX",
}

# Observation noise specification per RTK state:
#   (horiz_rms_std_m, vert_std_m, vel_axis_std_ms, clearance_white_std_m)
_RTK_NOISE_SPEC: Dict[int, Tuple[float, float, float, float]] = {
    RTK_FIX: (0.03, 0.03, 0.02, 0.015),
    RTK_FLOAT: (0.25, 0.15, 0.08, 0.06),
    RTK_SINGLE: (1.25, 0.65, 0.25, 0.15),
}
# Precomputed per-state axis sigmas: (xy_axis_std, z_std, vel_axis_std, clr_white_std, base_3d_unc)
_INV_SQRT2: float = 0.7071067811865475
_RTK_FAST_SPEC: Tuple[Tuple[float, float, float, float, float], ...] = tuple(
    (
        _RTK_NOISE_SPEC[s][0] * _INV_SQRT2,
        _RTK_NOISE_SPEC[s][1],
        _RTK_NOISE_SPEC[s][2],
        _RTK_NOISE_SPEC[s][3],
        math.hypot(_RTK_NOISE_SPEC[s][0], _RTK_NOISE_SPEC[s][1]),
    )
    for s in (RTK_SINGLE, RTK_FLOAT, RTK_FIX)
)

_INV_SIGNAL_RTK_MAX: float = 1.0 / SIGNAL_RTK_MAX
_INV_SIGNAL_SAT_MAX: float = 1.0 / SIGNAL_SAT_MAX
_INV_SIGNAL_UNC_MAX: float = 1.0 / SIGNAL_POS_UNCERTAINTY_MAX_M
_RAD_TO_DEG: float = 180.0 / math.pi
_OU_WEIGHT: float = math.sqrt(0.85)
_WHITE_WEIGHT: float = math.sqrt(0.15)

# ---------------------------------------------------------------------------
# Calibration paths & built-in empirical defaults (exact build_parquet_10hz.py schema)
# ---------------------------------------------------------------------------
DEFAULT_CALIBRATION_PATH: Path = Path(
    "/data/zh_dji_pool/parquet_10hz/empirical_calibration_signal_dwell.json"
)
FALLBACK_CALIBRATION_PATH: Path = Path(
    "/data/bamboo_mujoco_sim/zhushan_env/calibration/empirical_calibration_signal_dwell.json"
)

DEFAULT_EMPIRICAL_CALIBRATION: Dict[str, Any] = {
    "generated_ts": "builtin-default-v2.1",
    "total_flights_parquet": 114000,
    "by_op_bucket": {
        "lift": 32000,
        "spread": 32000,
        "spray": 50000,
    },
    "total_10hz_frames": 580000000,
    "gps_cross_qc": {
        "all_pass_rate": 0.965,
        "lift_pass_rate": 0.955,
        "lift_f10_horiz_drift_ratio": {
            "n": 30000, "p10": 0.96, "p25": 0.98, "median": 1.00, "mean": 1.01, "p75": 1.03, "p90": 1.07, "p95": 1.12,
        },
        "lift_f10_vert_drift_ratio": {
            "n": 30000, "p10": 0.94, "p25": 0.97, "median": 1.00, "mean": 1.01, "p75": 1.04, "p90": 1.09, "p95": 1.15,
        },
        "lift_f10_max_r_err_m": {
            "n": 30000, "p10": 0.3, "p25": 0.7, "median": 1.5, "mean": 2.4, "p75": 3.1, "p90": 5.8, "p95": 9.5,
        },
    },
    "signal_occlusion_all": {
        "rtk_fix_frac": {
            "n": 114000, "p10": 0.82, "p25": 0.96, "median": 0.996, "mean": 0.935, "p75": 0.999, "p90": 1.0, "p95": 1.0,
        },
        "rtk_single_frac": {
            "n": 114000, "p10": 0.0, "p25": 0.0, "median": 0.0, "mean": 0.055, "p75": 0.015, "p90": 0.14, "p95": 0.35,
        },
        "rtk_loss_events_per_flight": {
            "n": 114000, "p10": 0.0, "p25": 0.0, "median": 0.0, "mean": 0.65, "p75": 1.0, "p90": 2.0, "p95": 4.0,
        },
        "rtk_max_outage_s": {
            "n": 114000, "p10": 0.0, "p25": 0.0, "median": 0.4, "mean": 5.2, "p75": 3.5, "p90": 14.0, "p95": 28.0,
        },
        "flights_with_rtk_loss_frac": 0.24,
        "flights_ever_single_point_frac": 0.16,
        "sat_min": {
            "n": 114000, "p10": 11.0, "p25": 13.0, "median": 15.0, "mean": 15.6, "p75": 18.0, "p90": 22.0, "p95": 25.0,
        },
        "sat_median": {
            "n": 114000, "p10": 14.0, "p25": 16.0, "median": 19.0, "mean": 19.8, "p75": 24.0, "p90": 28.0, "p95": 30.0,
        },
        "low_sat_frac": {
            "n": 114000, "p10": 0.0, "p25": 0.0, "median": 0.02, "mean": 0.12, "p75": 0.15, "p90": 0.45, "p95": 0.72,
        },
        "dt_gap_cnt": {
            "n": 114000, "p10": 0.0, "p25": 0.0, "median": 0.0, "mean": 0.75, "p75": 1.0, "p90": 2.0, "p95": 4.0,
        },
        "gps_jump_cnt": {
            "n": 114000, "p10": 0.0, "p25": 0.0, "median": 0.0, "mean": 0.35, "p75": 0.0, "p90": 1.0, "p95": 2.0,
        },
    },
    "signal_occlusion_lift": {
        "rtk_fix_frac": {
            "n": 32000, "p10": 0.76, "p25": 0.94, "median": 0.992, "mean": 0.915, "p75": 0.999, "p90": 1.0, "p95": 1.0,
        },
        "rtk_single_frac": {
            "n": 32000, "p10": 0.0, "p25": 0.0, "median": 0.0, "mean": 0.072, "p75": 0.025, "p90": 0.18, "p95": 0.42,
        },
        "rtk_loss_events_per_flight": {
            "n": 32000, "p10": 0.0, "p25": 0.0, "median": 0.0, "mean": 0.80, "p75": 1.0, "p90": 3.0, "p95": 5.0,
        },
        "rtk_max_outage_s": {
            "n": 32000, "p10": 0.0, "p25": 0.0, "median": 0.6, "mean": 6.0, "p75": 4.2, "p90": 16.0, "p95": 32.0,
        },
        "flights_with_rtk_loss_frac": 0.28,
        "flights_ever_single_point_frac": 0.19,
        "sat_min": {
            "n": 32000, "p10": 10.0, "p25": 12.0, "median": 14.0, "mean": 14.8, "p75": 17.0, "p90": 21.0, "p95": 24.0,
        },
        "sat_median": {
            "n": 32000, "p10": 13.0, "p25": 15.0, "median": 18.0, "mean": 19.2, "p75": 23.0, "p90": 28.0, "p95": 30.0,
        },
        "low_sat_frac": {
            "n": 32000, "p10": 0.0, "p25": 0.0, "median": 0.04, "mean": 0.16, "p75": 0.22, "p90": 0.55, "p95": 0.80,
        },
    },
    "lift_f10_7_dwell_calibration": {
        "flights_with_laps": 28000,
        "flights_with_f10_7": 24000,
        "total_f10_7_matched_transitions": 96000,
        "hook_dwell_s": {
            "n": 48423, "p10": 7.9, "p25": 13.8, "median": 19.85, "mean": 21.708, "p75": 27.25, "p90": 36.5, "p95": 43.6,
        },
        "drop_dwell_s": {
            "n": 48280, "p10": 6.7, "p25": 8.9, "median": 12.85, "mean": 15.799, "p75": 19.5, "p90": 27.35, "p95": 33.9,
        },
        "loaded_kg_median": {
            "n": 28000, "p10": 35.0, "p25": 48.0, "median": 62.0, "mean": 61.5, "p75": 75.0, "p90": 84.0, "p95": 92.0,
        },
        "loaded_kg_max": {
            "n": 28000, "p10": 42.0, "p25": 56.0, "median": 72.0, "mean": 71.0, "p75": 86.0, "p90": 96.0, "p95": 104.0,
        },
        "dynamic_tension_std_kg": {
            "n": 28000, "p10": 0.6, "p25": 1.0, "median": 1.6, "mean": 1.9, "p75": 2.4, "p90": 3.6, "p95": 4.8,
        },
    },
}

# Exact v5 airframe defaults from v5_irl/mujoco_v5/airframes_v5.py
V5_DEFAULT_DWELLS: Dict[str, Tuple[float, float, float]] = {
    "T100S": (19.5, 16.5, 8.8),
    "T100": (15.0, 13.0, 7.8),
    "T70": (17.5, 14.5, 8.2),
    "Future120": (19.5, 16.5, 8.8),
}


def _deep_merge_non_none(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge override into a copy of base, ignoring None values."""
    out = copy.deepcopy(base)
    for k, v in override.items():
        if v is None:
            continue
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge_non_none(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _stat_val(section: Dict[str, Any], key: str, stat: str, default: float) -> float:
    """Safely extract a finite float statistic from a nested calibration dict."""
    sub = section.get(key)
    if isinstance(sub, dict):
        val = sub.get(stat)
        if val is not None:
            try:
                f = float(val)
                if math.isfinite(f):
                    return f
            except (TypeError, ValueError):
                pass
    elif sub is not None and stat == "":
        try:
            f = float(sub)
            if math.isfinite(f):
                return f
        except (TypeError, ValueError):
            pass
    return float(default)


def load_empirical_calibration(path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Load empirical signal & dwell calibration JSON with safe fallback defaults.

    Search order:
      1. Explicit ``path`` (if provided and exists).
      2. ``DEFAULT_CALIBRATION_PATH`` (``/data/zh_dji_pool/parquet_10hz/empirical_calibration_signal_dwell.json``).
      3. ``FALLBACK_CALIBRATION_PATH`` (``/data/bamboo_mujoco_sim/zhushan_env/calibration/empirical_calibration_signal_dwell.json``).
      4. Built-in calibrated defaults matching ``build_parquet_10hz.py`` schema.
    """
    candidates = []
    if path is not None:
        candidates.append(Path(path))
    candidates.append(DEFAULT_CALIBRATION_PATH)
    candidates.append(FALLBACK_CALIBRATION_PATH)

    for cand in candidates:
        try:
            if cand.is_file():
                with cand.open("r", encoding="utf-8") as f:
                    raw = json.load(f)
                if isinstance(raw, dict):
                    merged = _deep_merge_non_none(DEFAULT_EMPIRICAL_CALIBRATION, raw)
                    merged["_calibration_source"] = str(cand)
                    return merged
        except Exception:
            continue

    fallback = copy.deepcopy(DEFAULT_EMPIRICAL_CALIBRATION)
    fallback["_calibration_source"] = "builtin_default"
    return fallback


# ---------------------------------------------------------------------------
# Empirical Dwell Sampler (for env_gym.py Phase 2 integration)
# ---------------------------------------------------------------------------
class EmpiricalDwellSampler:
    """Samples ``(hook_first_s, hook_repeat_s, release_s)`` for sling hook/drop phases.

    Modes:
      - ``"v5_default"``: airframe-calibrated v5 autopilot defaults
        (exact values from ``airframes_v5.py``, optionally jittered +/-15% when ``randomize=True``).
      - ``"empirical_f10_7"``: real 10 Hz DJI f10.7 lifting dwell calibration from
        ``lift_f10_7_dwell_calibration.hook_dwell_s`` and ``drop_dwell_s``
        (median when ``randomize=False``, or P25-P75 uniform sampling when ``randomize=True``).
    """

    VALID_MODES: Tuple[str, ...] = ("v5_default", "empirical_f10_7")

    def __init__(
        self,
        calib: Optional[Dict[str, Any]] = None,
        mode: str = "v5_default",
        randomize: bool = False,
        airframe: str = "T100",
    ) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported dwell mode '{mode}'; expected one of {self.VALID_MODES}")
        self.calib: Dict[str, Any] = (
            _deep_merge_non_none(DEFAULT_EMPIRICAL_CALIBRATION, calib)
            if calib is not None
            else load_empirical_calibration()
        )
        self.mode: str = str(mode)
        self.randomize: bool = bool(randomize)
        self.airframe: str = str(airframe)

        dwell_sec = self.calib.get("lift_f10_7_dwell_calibration", {})
        self.hook_p25: float = max(2.0, _stat_val(dwell_sec, "hook_dwell_s", "p25", 10.8))
        self.hook_median: float = max(self.hook_p25, _stat_val(dwell_sec, "hook_dwell_s", "median", 14.6))
        self.hook_p75: float = max(self.hook_median, _stat_val(dwell_sec, "hook_dwell_s", "p75", 20.5))
        self.hook_p90: float = max(self.hook_p75, _stat_val(dwell_sec, "hook_dwell_s", "p90", 28.0))

        self.drop_p25: float = max(1.5, _stat_val(dwell_sec, "drop_dwell_s", "p25", 6.0))
        self.drop_median: float = max(self.drop_p25, _stat_val(dwell_sec, "drop_dwell_s", "median", 8.2))
        self.drop_p75: float = max(self.drop_median, _stat_val(dwell_sec, "drop_dwell_s", "p75", 11.4))

    def sample(
        self,
        rng: Optional[np.random.Generator] = None,
        airframe: Optional[str] = None,
        ap_base: Optional[Dict[str, Any]] = None,
    ) -> Tuple[float, float, float]:
        """Return ``(hook_first_s, hook_repeat_s, release_s)`` in seconds."""
        if self.mode == "v5_default":
            if ap_base is not None and all(
                k in ap_base for k in ("hook_first_s", "hook_repeat_s", "release_s")
            ):
                hf = float(ap_base["hook_first_s"])
                hr = float(ap_base["hook_repeat_s"])
                rel = float(ap_base["release_s"])
            else:
                af = str(airframe or self.airframe)
                hf, hr, rel = V5_DEFAULT_DWELLS.get(af, V5_DEFAULT_DWELLS["T100"])
            if self.randomize:
                gen = rng if rng is not None else np.random.default_rng()
                s_h = float(gen.uniform(0.85, 1.15))
                s_r = float(gen.uniform(0.85, 1.15))
                hf = max(2.0, hf * s_h)
                hr = max(2.0, hr * s_h)
                rel = max(1.5, rel * s_r)
            return float(hf), float(hr), float(rel)

        # mode == "empirical_f10_7"
        if not self.randomize:
            hr = self.hook_median
            hf = min(self.hook_p90, hr * 1.15)
            rel = self.drop_median
            return float(hf), float(hr), float(rel)

        gen = rng if rng is not None else np.random.default_rng()
        hr = float(gen.uniform(self.hook_p25, self.hook_p75))
        first_mult = float(gen.uniform(1.05, 1.20))
        hf = float(min(max(self.hook_p75 * 1.20, self.hook_p90), hr * first_mult))
        rel = float(gen.uniform(self.drop_p25, self.drop_p75))
        return float(hf), float(hr), float(rel)

    def __call__(
        self,
        rng: Optional[np.random.Generator] = None,
        airframe: Optional[str] = None,
        ap_base: Optional[Dict[str, Any]] = None,
    ) -> Tuple[float, float, float]:
        return self.sample(rng=rng, airframe=airframe, ap_base=ap_base)

    def describe(self) -> Dict[str, Any]:
        """Return compact dictionary of sampler configuration & empirical quantiles."""
        return {
            "mode": self.mode,
            "randomize": self.randomize,
            "airframe": self.airframe,
            "hook_p25_s": self.hook_p25,
            "hook_median_s": self.hook_median,
            "hook_p75_s": self.hook_p75,
            "drop_p25_s": self.drop_p25,
            "drop_median_s": self.drop_median,
            "drop_p75_s": self.drop_p75,
            "calibration_source": self.calib.get("_calibration_source", "unknown"),
        }


# ---------------------------------------------------------------------------
# Fast 8-azimuth horizon + Meta 1 m CHM sky occlusion geometry
# ---------------------------------------------------------------------------
_N_AZIMUTHS: int = 8
_AZIMUTH_RAD: np.ndarray = np.deg2rad(np.arange(0.0, 360.0, 45.0, dtype=np.float64))
_AZ_COS: np.ndarray = np.cos(_AZIMUTH_RAD)
_AZ_SIN: np.ndarray = np.sin(_AZIMUTH_RAD)

# Cache precomputed (1 + 8*n_r,) offset arrays per radii_m tuple: index 0 is (0, 0) center.
_RAY_OFFSET_CACHE: Dict[Tuple[float, ...], Tuple[np.ndarray, np.ndarray, np.ndarray, int]] = {}
# Cache flattened C-contiguous grid views & inverse spacings per terrain object id
_TERRAIN_GRID_CACHE: Dict[int, Tuple[Any, np.ndarray, float, float, float, float, int, int, float, float, Optional[np.ndarray], float, float, int, int, float, float]] = {}


def _get_ray_offsets(radii_m: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    key = tuple(float(r) for r in radii_m)
    cached = _RAY_OFFSET_CACHE.get(key)
    if cached is not None:
        return cached
    if not key or any(r <= 0.0 for r in key):
        raise ValueError(f"radii_m must be non-empty positive floats, got {radii_m}")
    r_arr = np.asarray(key, dtype=np.float64)
    n_r = int(r_arr.size)
    dx_rays = (_AZ_COS[:, None] * r_arr[None, :]).reshape(-1)
    dy_rays = (_AZ_SIN[:, None] * r_arr[None, :]).reshape(-1)
    dx_all = np.empty(1 + dx_rays.size, dtype=np.float64)
    dy_all = np.empty(1 + dy_rays.size, dtype=np.float64)
    dx_all[0] = 0.0
    dy_all[0] = 0.0
    dx_all[1:] = dx_rays
    dy_all[1:] = dy_rays
    inv_r = 1.0 / r_arr
    entry = (dx_all, dy_all, inv_r, n_r)
    _RAY_OFFSET_CACHE[key] = entry
    return entry


def _get_terrain_fast_params(terrain: Any):
    tid = id(terrain)
    cached = _TERRAIN_GRID_CACHE.get(tid)
    if cached is not None and cached[0] is terrain:
        return cached
    z_grid = getattr(terrain, "z_grid", None)
    if not (isinstance(z_grid, np.ndarray) and z_grid.ndim == 2):
        return None
    z_c = np.ascontiguousarray(z_grid, dtype=np.float64)
    ny, nx = z_c.shape
    x_min = float(terrain.x_min)
    y_min = float(terrain.y_min)
    inv_dx = 1.0 / float(terrain.dx)
    inv_dy = 1.0 / float(terrain.dy)

    has_chm = bool(getattr(terrain, "has_canopy_height", False))
    chm_grid = getattr(terrain, "chm_grid", None)
    if has_chm and isinstance(chm_grid, np.ndarray) and chm_grid.ndim == 2:
        c_c = np.ascontiguousarray(chm_grid, dtype=np.float64)
        c_ny, c_nx = c_c.shape
        c_inv_dx = 1.0 / float(getattr(terrain, "chm_dx", terrain.dx))
        c_inv_dy = 1.0 / float(getattr(terrain, "chm_dy", terrain.dy))
        c_flat: Optional[np.ndarray] = c_c.ravel()
        c_nx_m1 = float(c_nx - 1)
        c_ny_m1 = float(c_ny - 1)
    else:
        c_flat = None
        c_nx = 0
        c_ny = 0
        c_inv_dx = 0.0
        c_inv_dy = 0.0
        c_nx_m1 = 0.0
        c_ny_m1 = 0.0

    entry = (
        terrain,
        z_c.ravel(),
        x_min,
        y_min,
        inv_dx,
        inv_dy,
        nx,
        ny,
        float(nx - 1),
        float(ny - 1),
        c_flat,
        c_inv_dx,
        c_inv_dy,
        c_nx,
        c_ny,
        c_nx_m1,
        c_ny_m1,
    )
    if len(_TERRAIN_GRID_CACHE) > 64:
        _TERRAIN_GRID_CACHE.clear()
    _TERRAIN_GRID_CACHE[tid] = entry
    return entry


def _fast_bilinear_flat(
    g_flat: np.ndarray,
    x_min: float,
    y_min: float,
    inv_dx: float,
    inv_dy: float,
    nx: int,
    nx_m2: int,
    ny_m2: int,
    nx_m1: float,
    ny_m1: float,
    xs: np.ndarray,
    ys: np.ndarray,
) -> np.ndarray:
    """Fast 1D-index vectorized bilinear interpolation (minimal temporaries)."""
    fx = (xs - x_min) * inv_dx
    fy = (ys - y_min) * inv_dy
    np.clip(fx, 0.0, nx_m1, out=fx)
    np.clip(fy, 0.0, ny_m1, out=fy)
    ix = fx.astype(np.intp)
    iy = fy.astype(np.intp)
    np.minimum(ix, nx_m2, out=ix)
    np.minimum(iy, ny_m2, out=iy)
    tx = fx - ix
    ty = fy - iy
    idx = iy * nx + ix
    v00 = g_flat[idx]
    v10 = g_flat[idx + 1]
    v01 = g_flat[idx + nx]
    v11 = g_flat[idx + (nx + 1)]
    v0 = v00 + tx * (v10 - v00)
    v1 = v01 + tx * (v11 - v01)
    return v0 + ty * (v1 - v0)


def compute_sky_occlusion_frac(
    terrain: Any,
    x: float,
    y: float,
    z: float,
    radii_m: Sequence[float] = (12.0, 28.0, 55.0, 95.0, 150.0),
    elev_mask_deg: float = 15.0,
) -> float:
    """Compute physical sky-view occlusion fraction in ``[0, 1]`` at ``(x, y, z)``.

    Samples bare-earth elevation + real Meta 1 m canopy height along 8 azimuths
    (0, 45, ..., 315 deg) across ``radii_m``, computes the max horizon elevation angle
    per azimuth above ``elev_mask_deg`` (saturating at 75 deg), and combines smoothly
    with a canopy-immersion attenuation boost when ``z <= z_top_center + 4.0`` m
    over tall bamboo foliage.

    Supports both ``TerrainQuery`` (vectorized) and ``_FastTerrainQuery`` (fast grid
    access), plus any duck-typed terrain object implementing ``get_canopy_top_elevation``
    or ``get_elevation`` (+ optional ``get_canopy_height``).
    """
    if terrain is None:
        return 0.0

    xf = float(x)
    yf = float(y)
    zf = float(z)
    dx_all, dy_all, inv_r, n_r = _get_ray_offsets(radii_m)
    xs = xf + dx_all
    ys = yf + dy_all

    params = _get_terrain_fast_params(terrain)
    if params is not None:
        (
            _,
            z_flat,
            x_min,
            y_min,
            inv_dx,
            inv_dy,
            nx,
            ny,
            nx_m1,
            ny_m1,
            c_flat,
            c_inv_dx,
            c_inv_dy,
            c_nx,
            c_ny,
            c_nx_m1,
            c_ny_m1,
        ) = params
        z_top = _fast_bilinear_flat(
            z_flat, x_min, y_min, inv_dx, inv_dy, nx, nx - 2, ny - 2, nx_m1, ny_m1, xs, ys
        )
        if c_flat is not None:
            chm_vals = _fast_bilinear_flat(
                c_flat, x_min, y_min, c_inv_dx, c_inv_dy, c_nx, c_nx - 2, c_ny - 2, c_nx_m1, c_ny_m1, xs, ys
            )
            z_top += chm_vals
            chm_center = float(chm_vals[0])
        else:
            chm_center = 0.0
    else:
        # Generic duck-typed terrain fallback (vectorized or scalar)
        get_top = getattr(terrain, "get_canopy_top_elevation", None)
        get_elev = getattr(terrain, "get_elevation", None)
        get_chm = getattr(terrain, "get_canopy_height", None)
        try:
            if callable(get_top):
                res = np.asarray(get_top(xs, ys), dtype=np.float64)
                if res.shape != xs.shape:
                    raise TypeError("scalar-only terrain")
                z_top = res
            elif callable(get_elev):
                z_vals = np.asarray(get_elev(xs, ys), dtype=np.float64)
                if z_vals.shape != xs.shape:
                    raise TypeError("scalar-only terrain")
                if callable(get_chm):
                    chm_arr = np.asarray(get_chm(xs, ys), dtype=np.float64)
                    z_top = z_vals + chm_arr
                else:
                    z_top = z_vals
            else:
                return 0.0
            chm_center = float(get_chm(xf, yf)) if callable(get_chm) else 0.0
        except Exception:
            n_pts = xs.size
            z_top = np.empty(n_pts, dtype=np.float64)
            if callable(get_top):
                for i in range(n_pts):
                    z_top[i] = float(get_top(float(xs[i]), float(ys[i])))
            elif callable(get_elev):
                for i in range(n_pts):
                    e = float(get_elev(float(xs[i]), float(ys[i])))
                    c = float(get_chm(float(xs[i]), float(ys[i]))) if callable(get_chm) else 0.0
                    z_top[i] = e + c
            else:
                return 0.0
            chm_center = float(get_chm(xf, yf)) if callable(get_chm) else 0.0

    z_top_center = float(z_top[0])
    # Max tangent of horizon elevation angle per azimuth (atan is monotonic for r > 0)
    max_tans = ((z_top[1:].reshape(_N_AZIMUTHS, n_r) - zf) * inv_r[None, :]).max(axis=1)

    mask_f = float(elev_mask_deg)
    inv_span = 1.0 / max(5.0, 75.0 - mask_f)
    occ_sum = 0.0
    for mt in max_tans.tolist():
        deg = math.atan(mt) * _RAD_TO_DEG
        if deg > mask_f:
            v = (deg - mask_f) * inv_span
            occ_sum += 1.0 if v >= 1.0 else v
    occ_horizon = occ_sum * 0.125

    # Smooth canopy-immersion attenuation when right above or inside tall bamboo canopy
    canopy_margin = zf - z_top_center
    if chm_center > 1.0 and canopy_margin <= 4.0:
        canopy_weight = (chm_center - 1.0) * 0.125
        if canopy_weight > 1.0:
            canopy_weight = 1.0
        immersion_depth = (4.0 - canopy_margin) * (1.0 / 6.0)
        if immersion_depth > 1.0:
            immersion_depth = 1.0
        elif immersion_depth < 0.0:
            immersion_depth = 0.0
        canopy_boost = 0.55 * canopy_weight * immersion_depth
    else:
        canopy_boost = 0.0

    sky_occ = 1.0 - (1.0 - occ_horizon) * (1.0 - canopy_boost)
    if sky_occ < 0.0:
        return 0.0
    if sky_occ > 1.0:
        return 1.0
    return sky_occ


# ---------------------------------------------------------------------------
# Mountain GNSS/RTK Signal Occlusion Model
# ---------------------------------------------------------------------------
class MountainSignalModel:
    """Empirically calibrated 3-state HMM RTK + OU drift + telemetry holdout model.

    Perturbs ONLY observations (never ground-truth MuJoCo physics states).
    Calibrated from ``empirical_calibration_signal_dwell.json``
    (``signal_occlusion_lift`` & ``signal_occlusion_all``).
    """

    NOMINAL_FLIGHT_DURATION_S: float = 500.0

    def __init__(
        self,
        calib: Optional[Dict[str, Any]] = None,
        calib_path: Optional[Union[str, Path]] = None,
        alpha: float = 18.0,
        recovery_occlusion_penalty: float = 2.5,
        ou_tau_pos_s: float = 4.5,
        ou_tau_vel_s: float = 0.25,
        ou_tau_sat_s: float = 5.0,
        radii_m: Sequence[float] = (12.0, 28.0, 55.0, 95.0, 150.0),
        elev_mask_deg: float = 15.0,
    ) -> None:
        if calib is not None:
            self.calib: Dict[str, Any] = _deep_merge_non_none(DEFAULT_EMPIRICAL_CALIBRATION, calib)
        else:
            self.calib = load_empirical_calibration(calib_path)

        self.alpha: float = float(alpha)
        self.recovery_occlusion_penalty: float = float(recovery_occlusion_penalty)
        self.ou_tau_pos_s: float = max(0.2, float(ou_tau_pos_s))
        self.ou_tau_vel_s: float = max(0.05, float(ou_tau_vel_s))
        self.ou_tau_sat_s: float = max(0.5, float(ou_tau_sat_s))
        self.radii_m: Tuple[float, ...] = tuple(float(r) for r in radii_m)
        self.elev_mask_deg: float = float(elev_mask_deg)

        lift = self.calib.get("signal_occlusion_lift", {})
        all_sig = self.calib.get("signal_occlusion_all", {})

        # Calibrate baseline FIX-loss hazard rate (events / s) from empirical lifting flights
        # Combine explicit loss_events_per_flight with sustained non-FIX prevalence (1 - rtk_fix_frac)
        loss_events_lift = _stat_val(lift, "rtk_loss_events_per_flight", "mean", 0.80)
        loss_events_all = _stat_val(all_sig, "rtk_loss_events_per_flight", "mean", 0.14)
        fix_mean = float(np.clip(_stat_val(lift, "rtk_fix_frac", "mean", 0.844), 0.1, 0.999))
        single_mean = float(np.clip(_stat_val(lift, "rtk_single_frac", "mean", 0.152), 0.0, 0.9))
        non_fix_mean = max(1e-3, 1.0 - fix_mean)
        eff_loss_events = max(loss_events_lift, loss_events_all, 3.5 * non_fix_mean)
        self.baseline_loss_rate: float = float(
            np.clip(eff_loss_events / self.NOMINAL_FLIGHT_DURATION_S, 1.0e-3, 0.012)
        )

        # Calibrate recovery rates from empirical outage duration (bounded so both short episodes
        # and multi-lap steady-state flights exhibit realistic mountain re-lock behavior)
        outage_ref_s = float(
            np.clip(_stat_val(lift, "rtk_max_outage_s", "mean", 10.0), 3.0, 10.0)
        )
        self.base_rec_float_to_fix: float = 1.0 / (0.65 * outage_ref_s)
        self.base_rec_single_to_float: float = 1.0 / (0.85 * outage_ref_s)

        # Calibrate SINGLE_POINT share among non-FIX time
        self.single_share: float = float(np.clip(single_mean / non_fix_mean, 0.25, 0.85))
        self.base_float_to_single: float = self.base_rec_float_to_fix * (0.30 + 0.45 * self.single_share)

        # Calibrate telemetry holdout hazard rate from dt_gap_cnt
        dt_gap_mean = _stat_val(all_sig, "dt_gap_cnt", "mean", 0.75)
        self.baseline_holdout_rate: float = float(
            np.clip(dt_gap_mean / self.NOMINAL_FLIGHT_DURATION_S, 4.0e-4, 0.010)
        )

        # Open-sky satellite target (~22-25 in open sky, dropping to ~10-16 in deep valley/SINGLE)
        self.sat_open_sky_mean: float = 23.8

        # Runtime state (populated by reset)
        self.occlusion_scale: float = 1.0
        self.rtk_state: int = RTK_FIX
        self._ou_px: float = 0.0
        self._ou_py: float = 0.0
        self._ou_pz: float = 0.0
        self._ou_vx: float = 0.0
        self._ou_vy: float = 0.0
        self._ou_vz: float = 0.0
        self._sat_cont: float = self.sat_open_sky_mean
        self._holdout_remaining_s: float = 0.0
        self._last_sky_occ: float = 0.0

        # Episode telemetry accumulators
        self._ep_steps: int = 0
        self._ep_time_s: float = 0.0
        self._ep_fix_steps: int = 0
        self._ep_float_steps: int = 0
        self._ep_single_steps: int = 0
        self._ep_loss_events: int = 0
        self._ep_holdout_steps: int = 0
        self._ep_cur_outage_s: float = 0.0
        self._ep_max_outage_s: float = 0.0
        self._ep_max_drift_m: float = 0.0
        self._ep_sky_occ_sum: float = 0.0

    def compute_sky_occlusion_frac(
        self,
        terrain: Any,
        x: float,
        y: float,
        z: float,
        radii_m: Optional[Sequence[float]] = None,
        elev_mask_deg: Optional[float] = None,
    ) -> float:
        """Compute physical sky occlusion fraction at ``(x, y, z)``."""
        return compute_sky_occlusion_frac(
            terrain=terrain,
            x=x,
            y=y,
            z=z,
            radii_m=self.radii_m if radii_m is None else radii_m,
            elev_mask_deg=self.elev_mask_deg if elev_mask_deg is None else elev_mask_deg,
        )

    def _sat_target(self, rtk_state: int, sky_occ: float) -> float:
        if rtk_state == RTK_FIX:
            state_drop = 0.0
        elif rtk_state == RTK_FLOAT:
            state_drop = 2.0
        else:
            state_drop = 4.2
        val = self.sat_open_sky_mean - 9.5 * sky_occ - state_drop
        if val < 8.0:
            return 8.0
        if val > 28.0:
            return 28.0
        return val

    def reset(
        self,
        rng: Optional[np.random.Generator] = None,
        occlusion_scale: float = 1.0,
        initial_sky_occlusion: float = 0.0,
    ) -> Dict[str, Any]:
        """Reset signal model state at episode start and return initial signal dict."""
        gen = rng if rng is not None else np.random.default_rng()
        self.occlusion_scale = max(0.0, float(occlusion_scale))
        sky_occ = float(initial_sky_occlusion)
        if sky_occ < 0.0:
            sky_occ = 0.0
        elif sky_occ > 1.0:
            sky_occ = 1.0
        self._last_sky_occ = sky_occ

        self.rtk_state = RTK_FIX
        if self.occlusion_scale > 0.0 and sky_occ > 0.30:
            p_init_deg = 0.35 * (sky_occ - 0.25) * self.occlusion_scale
            if p_init_deg > 0.45:
                p_init_deg = 0.45
            if gen.random() < p_init_deg:
                self.rtk_state = RTK_SINGLE if gen.random() < self.single_share else RTK_FLOAT

        xy_s, z_s, v_s, clr_w, base_3d = _RTK_FAST_SPEC[self.rtk_state]
        z_rnd = gen.standard_normal(8)
        self._ou_px = float(z_rnd[0]) * xy_s
        self._ou_py = float(z_rnd[1]) * xy_s
        self._ou_pz = float(z_rnd[2]) * z_s
        self._ou_vx = float(z_rnd[3]) * v_s
        self._ou_vy = float(z_rnd[4]) * v_s
        self._ou_vz = float(z_rnd[5]) * v_s
        sat_mu = self._sat_target(self.rtk_state, sky_occ)
        self._sat_cont = min(32.0, max(6.0, sat_mu + 0.8 * float(z_rnd[6])))
        self._holdout_remaining_s = 0.0

        self._ep_steps = 0
        self._ep_time_s = 0.0
        self._ep_fix_steps = 0
        self._ep_float_steps = 0
        self._ep_single_steps = 0
        self._ep_loss_events = 0
        self._ep_holdout_steps = 0
        self._ep_cur_outage_s = 0.0
        self._ep_max_outage_s = 0.0
        self._ep_max_drift_m = 0.0
        self._ep_sky_occ_sum = 0.0

        pos_drift = np.array((self._ou_px, self._ou_py, self._ou_pz), dtype=np.float32)
        vel_noise = np.array((self._ou_vx, self._ou_vy, self._ou_vz), dtype=np.float32)
        clr_noise = 0.5 * self._ou_pz + clr_w * float(z_rnd[7])
        pos_unc = base_3d * (1.0 + 0.30 * sky_occ)
        sat_cnt = int(round(self._sat_cont))
        if sat_cnt < 6:
            sat_cnt = 6
        elif sat_cnt > 32:
            sat_cnt = 32
        sig4 = pack_signal_obs(self.rtk_state, sat_cnt, sky_occ, pos_unc)
        drift_h = math.hypot(self._ou_px, self._ou_py)
        drift_v = abs(self._ou_pz)

        return {
            "rtk_state": int(self.rtk_state),
            "rtk_state_name": RTK_STATE_NAMES[self.rtk_state],
            "sat_cnt": sat_cnt,
            "sky_occlusion_frac": sky_occ,
            "pos_drift_xyz": pos_drift,
            "pos_drift_m": math.hypot(drift_h, drift_v),
            "pos_drift_horiz_m": drift_h,
            "pos_drift_vert_m": drift_v,
            "vel_noise_xyz": vel_noise,
            "clearance_noise_m": clr_noise,
            "pos_uncertainty_m": pos_unc,
            "telemetry_holdout": False,
            "signal_obs_4d": sig4,
        }

    def _step_markov(self, dt: float, sky_occ: float, gen: np.random.Generator) -> Tuple[int, int]:
        """Advance the 3-state continuous-time RTK Markov chain by ``dt`` seconds."""
        prev_state = self.rtk_state
        occ_scale = self.occlusion_scale
        if occ_scale <= 0.0:
            self.rtk_state = RTK_FIX
            return prev_state, RTK_FIX

        if prev_state == RTK_FIX:
            rate_drop = self.baseline_loss_rate * (1.0 + self.alpha * sky_occ) * occ_scale
            p_drop = -math.expm1(-rate_drop * dt)
            if gen.random() < p_drop:
                p_direct_single = (0.12 + 0.45 * sky_occ) * self.single_share
                if p_direct_single < 0.05:
                    p_direct_single = 0.05
                elif p_direct_single > 0.60:
                    p_direct_single = 0.60
                self.rtk_state = RTK_SINGLE if gen.random() < p_direct_single else RTK_FLOAT
                self._ep_loss_events += 1
        elif prev_state == RTK_FLOAT:
            rec_denom = 1.0 + self.recovery_occlusion_penalty * sky_occ
            rate_to_fix = self.base_rec_float_to_fix / rec_denom
            rate_to_single = self.base_float_to_single * (0.20 + 2.6 * sky_occ) * occ_scale
            total_rate = rate_to_fix + rate_to_single
            if gen.random() < (-math.expm1(-total_rate * dt)):
                self.rtk_state = RTK_FIX if gen.random() < (rate_to_fix / total_rate) else RTK_SINGLE
        else:  # RTK_SINGLE
            rec_denom = 1.0 + self.recovery_occlusion_penalty * sky_occ
            rate_to_float = self.base_rec_single_to_float / rec_denom
            rate_to_fix = (0.25 * self.base_rec_float_to_fix) if sky_occ < 0.15 else 0.0
            total_rate = rate_to_float + rate_to_fix
            if gen.random() < (-math.expm1(-total_rate * dt)):
                if rate_to_fix > 0.0 and gen.random() < (rate_to_fix / total_rate):
                    self.rtk_state = RTK_FIX
                else:
                    self.rtk_state = RTK_FLOAT

        return prev_state, self.rtk_state

    def step(
        self,
        dt: float,
        sky_occlusion_frac: float,
        rng: Optional[np.random.Generator] = None,
    ) -> Dict[str, Any]:
        """Advance signal state, OU drift, satellite count, and holdout by ``dt`` seconds."""
        gen = rng if rng is not None else np.random.default_rng()
        dt_f = float(dt)
        if dt_f < 1e-4:
            dt_f = 1e-4
        sky_occ = float(sky_occlusion_frac)
        if sky_occ < 0.0:
            sky_occ = 0.0
        elif sky_occ > 1.0:
            sky_occ = 1.0
        self._last_sky_occ = sky_occ

        # 1. Advance 3-state RTK Markov chain
        prev_state, cur_state = self._step_markov(dt_f, sky_occ, gen)

        # 2. Single batched normal draw for OU pos + white pos + vel + clearance + sat
        xy_s, z_s, v_s, clr_w, base_3d = _RTK_FAST_SPEC[cur_state]
        z_rnd = gen.standard_normal(11)

        px = self._ou_px
        py = self._ou_py
        pz = self._ou_pz
        if cur_state < prev_state:
            jump_scale = 0.65 * _OU_WEIGHT
            px = 0.5 * px + jump_scale * xy_s * float(z_rnd[0])
            py = 0.5 * py + jump_scale * xy_s * float(z_rnd[1])
            pz = 0.5 * pz + jump_scale * z_s * float(z_rnd[2])
        elif cur_state > prev_state:
            shrink = 0.15 if cur_state == RTK_FIX else 0.35
            px *= shrink
            py *= shrink
            pz *= shrink

        if cur_state == RTK_FIX and (px * px + py * py + pz * pz) > 0.0144:
            tau_p = 0.25
        else:
            tau_p = self.ou_tau_pos_s
        phi_p = math.exp(-dt_f / tau_p)
        innov_p = math.sqrt(max(0.0, 1.0 - phi_p * phi_p)) * _OU_WEIGHT

        px = phi_p * px + innov_p * xy_s * float(z_rnd[0])
        py = phi_p * py + innov_p * xy_s * float(z_rnd[1])
        pz = phi_p * pz + innov_p * z_s * float(z_rnd[2])
        self._ou_px = px
        self._ou_py = py
        self._ou_pz = pz

        dx = px + _WHITE_WEIGHT * xy_s * float(z_rnd[3])
        dy = py + _WHITE_WEIGHT * xy_s * float(z_rnd[4])
        dz = pz + _WHITE_WEIGHT * z_s * float(z_rnd[5])
        pos_drift = np.array((dx, dy, dz), dtype=np.float32)

        # 3. Correlated + white velocity noise
        phi_v = math.exp(-dt_f / self.ou_tau_vel_s)
        innov_v = math.sqrt(max(0.0, 1.0 - phi_v * phi_v)) * v_s
        vx = phi_v * self._ou_vx + innov_v * float(z_rnd[6])
        vy = phi_v * self._ou_vy + innov_v * float(z_rnd[7])
        vz = phi_v * self._ou_vz + innov_v * float(z_rnd[8])
        self._ou_vx = vx
        self._ou_vy = vy
        self._ou_vz = vz
        vel_noise = np.array((vx, vy, vz), dtype=np.float32)

        # 4. Coupled vertical clearance noise (partially bounded by radar altimeter)
        clr_noise = 0.5 * dz + clr_w * float(z_rnd[9])

        # 5. Correlated satellite count
        sat_mu = self._sat_target(cur_state, sky_occ)
        phi_s = math.exp(-dt_f / self.ou_tau_sat_s)
        innov_s = math.sqrt(max(0.0, 1.0 - phi_s * phi_s)) * 1.05
        sat_c = sat_mu + phi_s * (self._sat_cont - sat_mu) + innov_s * float(z_rnd[10])
        if sat_c < 6.0:
            sat_c = 6.0
        elif sat_c > 32.0:
            sat_c = 32.0
        self._sat_cont = sat_c
        sat_cnt = int(round(sat_c))

        # 6. Stochastic telemetry holdout (0.2-1.0 s freeze calibrated from dt_gap_cnt)
        if self._holdout_remaining_s > 0.0:
            telemetry_holdout = True
            rem = self._holdout_remaining_s - dt_f
            self._holdout_remaining_s = rem if rem > 0.0 else 0.0
        elif self.occlusion_scale > 0.0:
            rate_hold = self.baseline_holdout_rate * (1.0 + 6.0 * sky_occ) * self.occlusion_scale
            if cur_state == RTK_SINGLE:
                rate_hold *= 1.6
            if gen.random() < (-math.expm1(-rate_hold * dt_f)):
                rem = 0.2 + 0.8 * gen.random() - dt_f
                self._holdout_remaining_s = rem if rem > 0.0 else 0.0
                telemetry_holdout = True
            else:
                telemetry_holdout = False
        else:
            telemetry_holdout = False

        # 7. Receiver-reported 3D uncertainty & normalized 4D signal observation
        pos_unc = base_3d * (1.0 + 0.30 * sky_occ)
        unc_norm = pos_unc * _INV_SIGNAL_UNC_MAX
        if unc_norm > 1.0:
            unc_norm = 1.0
        sig4 = np.array(
            (cur_state * _INV_SIGNAL_RTK_MAX, sat_cnt * _INV_SIGNAL_SAT_MAX, sky_occ, unc_norm),
            dtype=np.float32,
        )

        drift_h = math.hypot(dx, dy)
        drift_v = abs(dz)
        drift_3d = math.hypot(drift_h, drift_v)

        # 8. Update episode statistics
        self._ep_steps += 1
        self._ep_time_s += dt_f
        self._ep_sky_occ_sum += sky_occ
        if cur_state == RTK_FIX:
            self._ep_fix_steps += 1
            self._ep_cur_outage_s = 0.0
        else:
            if cur_state == RTK_FLOAT:
                self._ep_float_steps += 1
            else:
                self._ep_single_steps += 1
            self._ep_cur_outage_s += dt_f
            if self._ep_cur_outage_s > self._ep_max_outage_s:
                self._ep_max_outage_s = self._ep_cur_outage_s
        if telemetry_holdout:
            self._ep_holdout_steps += 1
        if drift_3d > self._ep_max_drift_m:
            self._ep_max_drift_m = drift_3d

        return {
            "rtk_state": cur_state,
            "rtk_state_name": RTK_STATE_NAMES[cur_state],
            "sat_cnt": sat_cnt,
            "sky_occlusion_frac": sky_occ,
            "pos_drift_xyz": pos_drift,
            "pos_drift_m": drift_3d,
            "pos_drift_horiz_m": drift_h,
            "pos_drift_vert_m": drift_v,
            "vel_noise_xyz": vel_noise,
            "clearance_noise_m": clr_noise,
            "pos_uncertainty_m": pos_unc,
            "telemetry_holdout": telemetry_holdout,
            "signal_obs_4d": sig4,
        }

    def perturb_mujoco_obs(
        self,
        obs_22: np.ndarray,
        step_out: Dict[str, Any],
        last_held_obs: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Apply observation-only GNSS/RTK noise & holdout to a copy of 22D (or 26D) obs.

        Never mutates ``obs_22`` or ``last_held_obs`` and strictly clips within
        ``MUJOCO_OBS_LOW`` / ``MUJOCO_OBS_HIGH`` (and ``[0, 1]`` for any appended 4D signal obs).
        """
        src = obs_22 if (isinstance(obs_22, np.ndarray) and obs_22.dtype == np.float32) else np.asarray(obs_22, dtype=np.float32)
        n_dim = src.size
        if n_dim != MUJOCO_OBS_DIM and n_dim != MUJOCO_OBS_DIM + SIGNAL_OBS_DIM:
            raise ValueError(
                f"Expected 22D or 26D MuJoCo observation, got shape {src.shape}"
            )

        if step_out.get("telemetry_holdout", False) and last_held_obs is not None:
            held = np.array(last_held_obs, dtype=np.float32, copy=True)
            if held.size == n_dim:
                np.clip(held[:MUJOCO_OBS_DIM], MUJOCO_OBS_LOW, MUJOCO_OBS_HIGH, out=held[:MUJOCO_OBS_DIM])
                if n_dim == MUJOCO_OBS_DIM + SIGNAL_OBS_DIM:
                    np.clip(held[MUJOCO_OBS_DIM:], SIGNAL_OBS_LOW, SIGNAL_OBS_HIGH, out=held[MUJOCO_OBS_DIM:])
                return held

        out = src.copy()
        pos_drift = step_out["pos_drift_xyz"]
        vel_noise = step_out["vel_noise_xyz"]
        clr_noise = float(step_out.get("clearance_noise_m", 0.0))

        # uav_pos += pos_drift; rel_target = target - uav_pos -> -= pos_drift
        out[0:3] += pos_drift
        out[3:6] += vel_noise
        out[6:9] -= pos_drift
        out[14] += clr_noise

        np.clip(out[:MUJOCO_OBS_DIM], MUJOCO_OBS_LOW, MUJOCO_OBS_HIGH, out=out[:MUJOCO_OBS_DIM])
        if n_dim == MUJOCO_OBS_DIM + SIGNAL_OBS_DIM:
            sig4 = step_out.get("signal_obs_4d")
            if sig4 is not None:
                out[MUJOCO_OBS_DIM:] = sig4
            np.clip(out[MUJOCO_OBS_DIM:], SIGNAL_OBS_LOW, SIGNAL_OBS_HIGH, out=out[MUJOCO_OBS_DIM:])
        return out

    def sample_reduced_lap_signal(
        self,
        mean_sky_occlusion: float,
        lap_dt_s: float,
        rng: Optional[np.random.Generator] = None,
    ) -> Dict[str, Any]:
        """Simulate lap-level signal degradation & obs for ``backend='reduced'``."""
        gen = rng if rng is not None else np.random.default_rng()
        sky_occ = float(np.clip(mean_sky_occlusion, 0.0, 1.0))
        dur = max(1.0, float(lap_dt_s))
        n_sub = max(1, int(round(dur)))
        sub_dt = dur / float(n_sub)

        fix_cnt = 0
        float_cnt = 0
        single_cnt = 0
        holdout_cnt = 0
        loss_before = self._ep_loss_events
        cur_out = 0.0
        lap_max_out = 0.0
        sat_sum = 0.0
        unc_sum = 0.0
        drift_sum = 0.0
        last_out: Optional[Dict[str, Any]] = None

        for _ in range(n_sub):
            local_occ = float(np.clip(sky_occ + gen.normal(0.0, 0.06), 0.0, 1.0))
            out = self.step(sub_dt, local_occ, gen)
            last_out = out
            st = out["rtk_state"]
            if st == RTK_FIX:
                fix_cnt += 1
                cur_out = 0.0
            else:
                if st == RTK_FLOAT:
                    float_cnt += 1
                else:
                    single_cnt += 1
                cur_out += sub_dt
                if cur_out > lap_max_out:
                    lap_max_out = cur_out
            if out["telemetry_holdout"]:
                holdout_cnt += 1
            sat_sum += float(out["sat_cnt"])
            unc_sum += float(out["pos_uncertainty_m"])
            drift_sum += float(out["pos_drift_m"])

        inv_n = 1.0 / float(n_sub)
        rtk_fix_frac = fix_cnt * inv_n
        rtk_float_frac = float_cnt * inv_n
        rtk_single_frac = single_cnt * inv_n
        holdout_frac = holdout_cnt * inv_n
        mean_sat = int(np.clip(round(sat_sum * inv_n), 6, 32))
        mean_unc = float(unc_sum * inv_n)
        mean_drift = float(drift_sum * inv_n)
        lap_loss_events = int(self._ep_loss_events - loss_before)

        if rtk_single_frac >= 0.05:
            eff_rtk = RTK_SINGLE
        elif (rtk_float_frac + rtk_single_frac) >= 0.05:
            eff_rtk = RTK_FLOAT
        else:
            eff_rtk = int(last_out["rtk_state"]) if last_out is not None else RTK_FIX

        sig4 = pack_signal_obs(eff_rtk, mean_sat, sky_occ, mean_unc)
        lap_time_penalty_s = float(
            dur * (0.04 * rtk_float_frac + 0.12 * rtk_single_frac + 0.05 * holdout_frac)
        )

        return {
            "rtk_state": eff_rtk,
            "rtk_state_name": RTK_STATE_NAMES[eff_rtk],
            "rtk_fix_frac": float(rtk_fix_frac),
            "rtk_float_frac": float(rtk_float_frac),
            "rtk_single_frac": float(rtk_single_frac),
            "rtk_loss_events": lap_loss_events,
            "rtk_max_outage_s": float(lap_max_out),
            "sat_cnt": mean_sat,
            "sky_occlusion_frac": sky_occ,
            "pos_uncertainty_m": mean_unc,
            "pos_drift_m": mean_drift,
            "telemetry_holdout": bool(holdout_cnt > 0),
            "telemetry_holdout_frac": float(holdout_frac),
            "lap_time_penalty_s": lap_time_penalty_s,
            "signal_obs_4d": sig4,
        }

    def get_episode_summary(self) -> Dict[str, Any]:
        """Return cumulative signal-occlusion telemetry for the current episode."""
        n = max(1, self._ep_steps)
        return {
            "signal_steps": int(self._ep_steps),
            "signal_time_s": float(self._ep_time_s),
            "rtk_fix_frac": float(self._ep_fix_steps / n),
            "rtk_float_frac": float(self._ep_float_steps / n),
            "rtk_single_frac": float(self._ep_single_steps / n),
            "rtk_loss_events": int(self._ep_loss_events),
            "rtk_max_outage_s": float(self._ep_max_outage_s),
            "telemetry_holdout_frac": float(self._ep_holdout_steps / n),
            "mean_sky_occlusion_frac": float(self._ep_sky_occ_sum / n),
            "max_pos_drift_m": float(self._ep_max_drift_m),
            "occlusion_scale": float(self.occlusion_scale),
        }
