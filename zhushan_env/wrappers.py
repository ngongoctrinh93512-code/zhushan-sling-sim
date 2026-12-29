"""Gymnasium wrappers and parallel vector-environment factory for ZhushanSlingEnv.

Provides:
  - DomainRandomizationWrapper: reproducible per-episode randomization over
    the 20-site library (or custom train/val site splits), initial battery SOC,
    ambient wind speed/direction, gust amplitude, and airframe models.
  - ObservationNormalizeWrapper: online Welford/Chan mean-variance normalization
    with train/eval switching, [-10, 10] float32 clipping, and .npz persistence.
  - SafetyShapingWrapper: training-only auxiliary shaping penalties (smooth
    swing excess, progressive low clearance, inter-step action smoothness) while
    preserving the exact raw RMB reward in info["raw_reward_yuan"].
  - make_vec_env: one-call builder for AsyncVectorEnv / SyncVectorEnv with
    single-thread BLAS/OMP pinning and spawn multiprocessing to prevent CPU
    oversubscription and MuJoCo/OpenBLAS deadlocks.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.utils import seeding

SIM_ROOT = Path("/data/bamboo_mujoco_sim")
V5_IRL_ROOT = SIM_ROOT / "v5_irl"
for _p in (str(SIM_ROOT), str(V5_IRL_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from v5_irl.mujoco_v5.airframes_v5 import (  # noqa: E402
    V5_ACTION_PROFILES,
    V5_AIRFRAMES,
    get_airframe_spec,
)

from .env_gym import ZhushanSlingEnv  # noqa: E402
from .policy_api import _default_payload_for_airframe  # noqa: E402
from .site_library import load_site_manifest  # noqa: E402

DEFAULT_DR_AIRFRAMES: Tuple[str, ...] = ("T100S", "T100", "Future120")

_THREAD_ENV_VARS: Tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def _enforce_single_thread_env() -> None:
    """Pin BLAS/OpenMP worker thread counts to 1 to avoid oversubscription."""
    for var in _THREAD_ENV_VARS:
        os.environ[var] = "1"


def _resolve_site_entries(
    site_indices: Optional[Sequence[Union[int, str]]] = None,
) -> List[Tuple[int, Dict[str, Any], Dict[str, Any]]]:
    """Resolve 20-site library entries and preload scene_meta.json dicts.

    Args:
        site_indices: Optional sequence of 0-based integer indices into the
            20-site manifest or string site_ids (e.g., "A0058_S0019"). When
            None, all sites in manifest_20sites.json are included.

    Returns:
        List of (manifest_index, site_spec, scene_meta) tuples.
    """
    manifest = load_site_manifest()
    if not manifest:
        raise RuntimeError("Site manifest is empty; expected 20 bamboo-sling sites.")

    id_to_idx = {str(s["site_id"]): i for i, s in enumerate(manifest)}

    if site_indices is None:
        selected_indices = list(range(len(manifest)))
    else:
        selected_indices = []
        for item in site_indices:
            if isinstance(item, (int, np.integer)) and not isinstance(item, bool):
                idx = int(item)
                if idx < 0 or idx >= len(manifest):
                    raise IndexError(
                        f"site_index {idx} out of range for manifest of size {len(manifest)}"
                    )
                selected_indices.append(idx)
            elif isinstance(item, str):
                if item not in id_to_idx:
                    raise KeyError(
                        f"Unknown site_id {item!r}. Available: {list(id_to_idx.keys())}"
                    )
                selected_indices.append(id_to_idx[item])
            else:
                raise TypeError(
                    f"site_indices entries must be int or str, got {type(item).__name__}"
                )

    entries: List[Tuple[int, Dict[str, Any], Dict[str, Any]]] = []
    for idx in selected_indices:
        spec = dict(manifest[idx])
        scene_dir = Path(spec["scene_dir"])
        meta_path = Path(spec.get("scene_meta_path", scene_dir / "scene_meta.json"))
        with meta_path.open("r", encoding="utf-8") as f:
            scene_meta = json.load(f)
        entries.append((idx, spec, scene_meta))
    return entries


def _validate_range(name: str, bounds: Tuple[float, float], min_val: Optional[float] = None) -> Tuple[float, float]:
    if len(bounds) != 2:
        raise ValueError(f"{name} must be a (low, high) 2-tuple, got {bounds!r}")
    lo, hi = float(bounds[0]), float(bounds[1])
    if lo > hi:
        raise ValueError(f"{name} requires low <= high, got ({lo}, {hi})")
    if min_val is not None and lo < min_val:
        raise ValueError(f"{name} low bound {lo} is below allowed minimum {min_val}")
    return (lo, hi)


def _apply_site_to_env(
    base_env: ZhushanSlingEnv,
    site_spec: Dict[str, Any],
    scene_meta: Dict[str, Any],
) -> Dict[str, float]:
    """Update base ZhushanSlingEnv site metadata & geometry in-place."""
    new_scene_dir = Path(site_spec["scene_dir"])
    scene_changed = base_env.scene_dir.resolve() != new_scene_dir.resolve()
    base_env.scene_dir = new_scene_dir
    base_env.scene_meta = dict(scene_meta)
    base_env.scene_id = str(site_spec.get("site_id", scene_meta.get("scene_id", new_scene_dir.name)))

    route_params = {
        "d_m": float(site_spec["d_m"]),
        "dh_m": float(site_spec["dh_m"]),
        "slope_far_deg": float(site_spec["slope_far_deg"]),
        "elev_base_m": float(site_spec["elev_base_m"]),
    }
    base_env.d_m = route_params["d_m"]
    base_env.dh_m = route_params["dh_m"]
    base_env.slope_far_deg = route_params["slope_far_deg"]
    base_env.elev_base_m = route_params["elev_base_m"]

    if scene_changed and getattr(base_env, "_renderer", None) is not None:
        try:
            base_env._renderer.close()
        except Exception:
            pass
        base_env._renderer = None

    return route_params


def _apply_airframe_to_env(base_env: ZhushanSlingEnv, airframe: str) -> None:
    """Update base ZhushanSlingEnv airframe structural & physical parameters."""
    if base_env.airframe == airframe:
        return
    if airframe not in V5_AIRFRAMES:
        raise ValueError(f"airframe must be one of {list(V5_AIRFRAMES)}, got {airframe!r}")

    base_env.airframe = str(airframe)
    base_env._phi = dict(base_env._phi_models.get(airframe, base_env._phi_models["T100S"]))
    base_env._spec = get_airframe_spec(airframe)
    base_env._ap_base = dict(V5_ACTION_PROFILES[airframe])
    if hasattr(base_env, "_apply_dwell_calibration"):
        base_env._apply_dwell_calibration()
    base_env.cap_kg = float(base_env._spec["cap_kg"])
    base_env.nominal_kwh = float(base_env._spec["nominal_kwh"])
    base_env.default_payload_kg = float(_default_payload_for_airframe(airframe))
    base_env._payload_kg = float(base_env.default_payload_kg)
    base_env._m_unloaded_kg = float(base_env._spec["empty_kg"])
    base_env._m_payload_kg = float(base_env.default_payload_kg)
    base_env._m_loaded_kg = base_env._m_unloaded_kg + base_env._m_payload_kg

    if getattr(base_env, "_renderer", None) is not None:
        try:
            base_env._renderer.close()
        except Exception:
            pass
        base_env._renderer = None


class DomainRandomizationWrapper(gym.Wrapper):
    """Per-episode domain randomization wrapper for ZhushanSlingEnv.

    Randomizes on every reset():
      - Site selection from the 20-site library or a custom site_indices split
        (enabling strict train/val site isolation).
      - Initial battery SOC (start_soc_pct).
      - Ambient mean wind speed (wind_ms), wind direction (wind_dir_deg), and
        gust amplitude (gust_amp_ms).
      - Airframe model (e.g., ["T100S", "T100", "Future120"]).

    Reproducibility:
      All random draws use ``self.np_random`` (Gymnasium's seeded PRNG), so
      identical ``reset(seed=...)`` sequences reproduce identical episodes.
    """

    def __init__(
        self,
        env: gym.Env,
        site_indices: Optional[Sequence[Union[int, str]]] = None,
        start_soc_range: Tuple[float, float] = (75.0, 95.0),
        wind_ms_range: Tuple[float, float] = (0.5, 8.0),
        gust_amp_ms_range: Tuple[float, float] = (0.0, 3.0),
        wind_dir_deg_range: Tuple[float, float] = (0.0, 360.0),
        airframes: Optional[Sequence[str]] = DEFAULT_DR_AIRFRAMES,
        enabled: bool = True,
        randomize_site: bool = True,
        randomize_airframe: bool = True,
        signal_occlusion_scale_range: Tuple[float, float] = (1.0, 1.0),
        dwell_randomize: bool = False,
    ) -> None:
        super().__init__(env)
        self.enabled: bool = bool(enabled)
        self.randomize_site: bool = bool(randomize_site)
        self.randomize_airframe: bool = bool(randomize_airframe)

        self.start_soc_range = _validate_range("start_soc_range", start_soc_range, min_val=10.0)
        if self.start_soc_range[1] > 100.0:
            raise ValueError(f"start_soc_range high bound {self.start_soc_range[1]} exceeds 100.0")
        self.wind_ms_range = _validate_range("wind_ms_range", wind_ms_range, min_val=0.0)
        self.gust_amp_ms_range = _validate_range("gust_amp_ms_range", gust_amp_ms_range, min_val=0.0)
        self.wind_dir_deg_range = _validate_range("wind_dir_deg_range", wind_dir_deg_range)
        self.signal_occlusion_scale_range = _validate_range(
            "signal_occlusion_scale_range", signal_occlusion_scale_range, min_val=0.0
        )
        self.dwell_randomize: bool = bool(dwell_randomize)

        self._site_entries: List[Tuple[int, Dict[str, Any], Dict[str, Any]]] = []
        if self.randomize_site or site_indices is not None:
            self._site_entries = _resolve_site_entries(site_indices)
            if self.randomize_site and not self._site_entries:
                raise ValueError("site_indices cannot be empty when randomize_site=True")

        self._airframes: Tuple[str, ...] = tuple(airframes) if airframes is not None else ()
        for af in self._airframes:
            if af not in V5_AIRFRAMES:
                raise ValueError(f"Unknown airframe {af!r}; valid options: {list(V5_AIRFRAMES)}")
        if self.randomize_airframe and not self._airframes:
            raise ValueError("airframes cannot be empty when randomize_airframe=True")

        self.last_randomization: Dict[str, Any] = {}

    @property
    def site_ids(self) -> List[str]:
        """Return ordered list of site_ids eligible for sampling."""
        return [str(spec["site_id"]) for _, spec, _ in self._site_entries]

    @property
    def site_manifest_indices(self) -> List[int]:
        """Return ordered list of 0-based manifest indices eligible for sampling."""
        return [int(idx) for idx, _, _ in self._site_entries]

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if not self.enabled:
            obs, info = self.env.reset(seed=seed, options=options)
            base = self.unwrapped
            self.last_randomization = {
                "enabled": False,
                "site_index": -1,
                "site_id": str(getattr(base, "scene_id", "")),
                "airframe": str(getattr(base, "airframe", "")),
                "start_soc_pct": float(getattr(base, "start_soc_pct", 0.0)),
                "wind_ms": float(getattr(base, "wind_ms", 0.0)),
                "gust_amp_ms": float(getattr(base, "gust_amp_ms", 0.0)),
                "wind_dir_deg": float(getattr(base, "wind_dir_deg", 0.0)),
            }
            info = dict(info)
            info["domain_rand"] = dict(self.last_randomization)
            return obs, info

        # Seed the underlying Gymnasium PRNG first so all draws use self.np_random
        # deterministically without a second reset inside self.env.reset().
        if seed is not None:
            self.unwrapped._np_random, self.unwrapped._np_random_seed = seeding.np_random(seed)

        rng = self.np_random
        base: ZhushanSlingEnv = self.unwrapped  # type: ignore[assignment]
        user_opts = dict(options or {})

        # 1. Sample site
        site_manifest_idx = -1
        sampled_route_params: Optional[Dict[str, float]] = None
        if self.randomize_site and self._site_entries:
            pick = int(rng.integers(0, len(self._site_entries)))
            site_manifest_idx, site_spec, scene_meta = self._site_entries[pick]
            sampled_route_params = _apply_site_to_env(base, site_spec, scene_meta)

        # 2. Sample airframe
        if self.randomize_airframe and self._airframes:
            af_pick = int(rng.integers(0, len(self._airframes)))
            _apply_airframe_to_env(base, self._airframes[af_pick])

        # 3. Sample SOC & wind disturbance parameters
        start_soc_pct = float(rng.uniform(self.start_soc_range[0], self.start_soc_range[1]))
        wind_ms = float(rng.uniform(self.wind_ms_range[0], self.wind_ms_range[1]))
        gust_amp_ms = float(rng.uniform(self.gust_amp_ms_range[0], self.gust_amp_ms_range[1]))
        wind_dir_deg = float(rng.uniform(self.wind_dir_deg_range[0], self.wind_dir_deg_range[1]))
        wind_field_seed = int(rng.integers(0, 2**31 - 1))

        # Respect explicit per-reset option overrides when provided
        if "start_soc_pct" in user_opts:
            start_soc_pct = float(user_opts["start_soc_pct"])
        if "wind_ms" in user_opts:
            wind_ms = float(user_opts["wind_ms"])
        if "gust_amp_ms" in user_opts:
            gust_amp_ms = float(user_opts["gust_amp_ms"])
        if "wind_dir_deg" in user_opts:
            wind_dir_deg = float(user_opts["wind_dir_deg"])

        base.wind_dir_deg = float(wind_dir_deg)
        base.gust_amp_ms = float(max(0.0, gust_amp_ms))
        base._init_seed = wind_field_seed

        sig_lo, sig_hi = self.signal_occlusion_scale_range
        if "signal_occlusion_scale" in user_opts:
            sampled_sig_scale = float(user_opts["signal_occlusion_scale"])
        elif sig_hi > sig_lo:
            sampled_sig_scale = float(rng.uniform(sig_lo, sig_hi))
        else:
            sampled_sig_scale = float(sig_lo)

        sampled_dwell_override = user_opts.get("dwell_override_s")
        if sampled_dwell_override is None and self.dwell_randomize:
            hook_scale = float(np.clip(np.exp(rng.normal(0.0, 0.35)), 0.55, 1.65))
            rel_scale = float(np.clip(np.exp(rng.normal(0.0, 0.38)), 0.60, 1.80))
            sampled_dwell_override = {"hook_scale": hook_scale, "release_scale": rel_scale}

        merged_opts = dict(user_opts)
        merged_opts["start_soc_pct"] = start_soc_pct
        merged_opts["wind_ms"] = wind_ms
        merged_opts["signal_occlusion_scale"] = sampled_sig_scale
        if sampled_dwell_override is not None:
            merged_opts["dwell_override_s"] = sampled_dwell_override
        if sampled_route_params is not None and "route_params" not in user_opts:
            merged_opts["route_params"] = sampled_route_params

        obs, info = self.env.reset(seed=None, options=merged_opts)

        self.last_randomization = {
            "enabled": True,
            "site_index": int(site_manifest_idx),
            "site_id": str(base.scene_id),
            "airframe": str(base.airframe),
            "start_soc_pct": float(base.start_soc_pct),
            "wind_ms": float(base.wind_ms),
            "gust_amp_ms": float(base.gust_amp_ms),
            "wind_dir_deg": float(base.wind_dir_deg),
            "signal_occlusion_scale": float(sampled_sig_scale),
            "dwell_randomize": bool(self.dwell_randomize),
        }
        info = dict(info)
        info["domain_rand"] = dict(self.last_randomization)
        return obs, info


class RunningMeanStd:
    """Numerically stable float64 Welford/Chan online mean and variance tracker."""

    def __init__(self, shape: Tuple[int, ...], epsilon: float = 1e-8) -> None:
        self.shape: Tuple[int, ...] = tuple(int(s) for s in shape)
        self.epsilon: float = float(epsilon)
        self.mean: np.ndarray = np.zeros(self.shape, dtype=np.float64)
        self.m2: np.ndarray = np.zeros(self.shape, dtype=np.float64)
        self.count: int = 0

    def update(self, x: np.ndarray) -> None:
        arr = np.asarray(x, dtype=np.float64)
        if arr.shape == self.shape:
            self.count += 1
            delta = arr - self.mean
            self.mean += delta / float(self.count)
            delta2 = arr - self.mean
            self.m2 += delta * delta2
            return

        if arr.ndim == len(self.shape) + 1 and arr.shape[1:] == self.shape:
            batch_count = int(arr.shape[0])
            if batch_count == 0:
                return
            batch_mean = np.mean(arr, axis=0, dtype=np.float64)
            batch_m2 = np.sum((arr - batch_mean) ** 2, axis=0, dtype=np.float64)
            self.update_from_moments(batch_mean, batch_m2, batch_count)
            return

        raise ValueError(
            f"Expected observation shape {self.shape} or (N, *{self.shape}), got {arr.shape}"
        )

    def update_from_moments(
        self,
        batch_mean: np.ndarray,
        batch_m2: np.ndarray,
        batch_count: int,
    ) -> None:
        if batch_count <= 0:
            return
        if self.count == 0:
            self.mean = np.asarray(batch_mean, dtype=np.float64).copy()
            self.m2 = np.asarray(batch_m2, dtype=np.float64).copy()
            self.count = int(batch_count)
            return

        tot_count = self.count + int(batch_count)
        delta = batch_mean - self.mean
        new_mean = self.mean + delta * (float(batch_count) / float(tot_count))
        new_m2 = (
            self.m2
            + batch_m2
            + (delta ** 2) * (float(self.count) * float(batch_count) / float(tot_count))
        )
        self.mean = new_mean
        self.m2 = new_m2
        self.count = tot_count

    @property
    def var(self) -> np.ndarray:
        if self.count <= 1:
            return np.ones(self.shape, dtype=np.float64)
        return np.maximum(self.m2 / float(self.count), 0.0)

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(self.var + self.epsilon)


class ObservationNormalizeWrapper(gym.ObservationWrapper):
    """Online Welford observation normalizer outputting clipped float32 vectors.

    Features:
      - Exact float64 Welford running mean/variance tracking.
      - ``training=True/False`` toggle (freeze stats during evaluation).
      - ``save_stats(path)`` / ``load_stats(path)`` persistence as ``.npz``.
      - Clips normalized outputs to ``[-clip_obs, clip_obs]`` (default [-10, 10])
        and sanitizes any non-finite values to prevent neural network instability.
    """

    def __init__(
        self,
        env: gym.Env,
        training: bool = True,
        clip_obs: float = 10.0,
        epsilon: float = 1e-8,
    ) -> None:
        super().__init__(env)
        if not isinstance(env.observation_space, spaces.Box):
            raise TypeError(
                f"ObservationNormalizeWrapper requires a Box observation_space, got {type(env.observation_space)}"
            )
        self.training: bool = bool(training)
        self.clip_obs: float = float(abs(clip_obs))
        self.epsilon: float = float(max(epsilon, 1e-12))

        obs_shape = tuple(env.observation_space.shape)
        self._rms = RunningMeanStd(shape=obs_shape, epsilon=self.epsilon)
        self.observation_space = spaces.Box(
            low=-np.full(obs_shape, self.clip_obs, dtype=np.float32),
            high=np.full(obs_shape, self.clip_obs, dtype=np.float32),
            dtype=np.float32,
        )

    @property
    def mean(self) -> np.ndarray:
        return self._rms.mean.copy()

    @property
    def var(self) -> np.ndarray:
        return self._rms.var.copy()

    @property
    def std(self) -> np.ndarray:
        return self._rms.std.copy()

    @property
    def count(self) -> int:
        return int(self._rms.count)

    def set_training(self, mode: bool) -> None:
        self.training = bool(mode)

    def observation(self, observation: np.ndarray) -> np.ndarray:
        x = np.asarray(observation, dtype=np.float64)
        x = np.nan_to_num(x, nan=0.0, posinf=1e4, neginf=-1e4)
        if self.training:
            self._rms.update(x)
        denom = np.sqrt(self._rms.var + self.epsilon)
        norm = (x - self._rms.mean) / denom
        norm = np.nan_to_num(norm, nan=0.0, posinf=self.clip_obs, neginf=-self.clip_obs)
        return np.clip(norm, -self.clip_obs, self.clip_obs).astype(np.float32)

    def save_stats(self, path: Union[str, Path]) -> Path:
        """Persist running observation statistics to a .npz archive."""
        p = Path(path)
        if p.suffix != ".npz":
            p = p.with_suffix(".npz")
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as f:
            np.savez(
                f,
                mean=self._rms.mean.astype(np.float64),
                var=self._rms.var.astype(np.float64),
                m2=self._rms.m2.astype(np.float64),
                count=np.array(self._rms.count, dtype=np.int64),
                epsilon=np.array(self.epsilon, dtype=np.float64),
                clip_obs=np.array(self.clip_obs, dtype=np.float64),
            )
        return p

    def load_stats(self, path: Union[str, Path]) -> None:
        """Load running observation statistics from a .npz archive."""
        p = Path(path)
        with np.load(p, allow_pickle=False) as data:
            mean = np.asarray(data["mean"], dtype=np.float64)
            if mean.shape != self._rms.shape:
                raise ValueError(
                    f"Stats shape mismatch: file has {mean.shape}, env expects {self._rms.shape}"
                )
            count = int(np.asarray(data["count"]).item())
            if "m2" in data:
                m2 = np.asarray(data["m2"], dtype=np.float64)
            else:
                var = np.asarray(data["var"], dtype=np.float64)
                m2 = np.maximum(var, 0.0) * float(max(count, 1))
            self._rms.mean = mean.copy()
            self._rms.m2 = np.maximum(m2, 0.0).copy()
            self._rms.count = count
            if "epsilon" in data:
                self.epsilon = float(np.asarray(data["epsilon"]).item())
                self._rms.epsilon = self.epsilon
            if "clip_obs" in data:
                self.clip_obs = float(abs(np.asarray(data["clip_obs"]).item()))
                self.observation_space = spaces.Box(
                    low=-np.full(self._rms.shape, self.clip_obs, dtype=np.float32),
                    high=np.full(self._rms.shape, self.clip_obs, dtype=np.float32),
                    dtype=np.float32,
                )


class SafetyShapingWrapper(gym.Wrapper):
    """Training-only safety & smoothness reward shaping wrapper.

    Always preserves the untouched RMB reward in ``info["raw_reward_yuan"]``.
    When ``enabled=True`` (training), subtracts configurable smooth penalties:
      - Swing angle excess penalty above ``swing_threshold_deg``.
      - Progressive low-clearance penalty below ``clearance_threshold_m``
        (during active airborne phases).
      - Inter-step action smoothness penalty on ``||a_t - a_{t-1}||^2``.

    When ``enabled=False`` (evaluation), returns the exact raw RMB reward so
    all policies are evaluated on a single unified RMB economic metric.
    """

    def __init__(
        self,
        env: gym.Env,
        enabled: bool = True,
        swing_weight: float = 0.005,
        swing_threshold_deg: float = 20.0,
        clearance_weight: float = 0.05,
        clearance_threshold_m: float = 5.0,
        action_smooth_weight: float = 0.02,
        max_step_penalty: Optional[float] = 5.0,
        clearance_ignored_phases: Sequence[str] = ("ARMING", "SWAP_BATTERY", "LAND_A"),
    ) -> None:
        super().__init__(env)
        self.enabled: bool = bool(enabled)
        self.swing_weight: float = float(max(0.0, swing_weight))
        self.swing_threshold_deg: float = float(max(0.0, swing_threshold_deg))
        self.clearance_weight: float = float(max(0.0, clearance_weight))
        self.clearance_threshold_m: float = float(max(0.0, clearance_threshold_m))
        self.action_smooth_weight: float = float(max(0.0, action_smooth_weight))
        self.max_step_penalty: Optional[float] = (
            None if max_step_penalty is None else float(max(0.0, max_step_penalty))
        )
        self.clearance_ignored_phases: Tuple[str, ...] = tuple(str(p) for p in clearance_ignored_phases)
        self._prev_action: Optional[np.ndarray] = None

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        self._prev_action = None
        return self.env.reset(seed=seed, options=options)

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        act_arr = np.asarray(action, dtype=np.float32)
        obs, reward, terminated, truncated, info = self.env.step(action)

        raw_reward = float(reward)
        info_out = dict(info)
        info_out["raw_reward_yuan"] = raw_reward

        pen_swing = 0.0
        pen_clearance = 0.0
        pen_smooth = 0.0

        if self.enabled:
            if self.swing_weight > 0.0 and "swing_deg" in info_out:
                swing_deg = float(info_out["swing_deg"])
                excess = max(0.0, swing_deg - self.swing_threshold_deg)
                if excess > 0.0:
                    pen_swing = self.swing_weight * (excess ** 2)

            if self.clearance_weight > 0.0 and "clearance_m" in info_out:
                phase = str(info_out.get("phase", ""))
                if phase not in self.clearance_ignored_phases:
                    clearance_m = float(info_out["clearance_m"])
                    deficit = max(0.0, self.clearance_threshold_m - clearance_m)
                    if deficit > 0.0:
                        pen_clearance = self.clearance_weight * (deficit ** 2)

            if self.action_smooth_weight > 0.0 and self._prev_action is not None:
                delta = act_arr - self._prev_action
                pen_smooth = self.action_smooth_weight * float(np.mean(delta * delta))

        self._prev_action = act_arr.copy()

        total_penalty = pen_swing + pen_clearance + pen_smooth
        if self.max_step_penalty is not None and total_penalty > self.max_step_penalty:
            total_penalty = self.max_step_penalty

        shaped_reward = float(raw_reward - total_penalty) if self.enabled else raw_reward

        info_out["shaped_reward"] = shaped_reward
        info_out["shaping_penalty"] = float(total_penalty if self.enabled else 0.0)
        info_out["shaping_swing_penalty"] = float(pen_swing)
        info_out["shaping_clearance_penalty"] = float(pen_clearance)
        info_out["shaping_action_smooth_penalty"] = float(pen_smooth)
        info_out["safety_shaping_enabled"] = bool(self.enabled)

        return obs, shaped_reward, bool(terminated), bool(truncated), info_out


class _SanitizeVecInfoWrapper(gym.Wrapper):
    """Ensure step/reset info dicts are safely batchable by Gymnasium VectorEnv.

    Gymnasium AsyncVectorEnv/SyncVectorEnv stacks dict/list values across workers;
    converting variable-length event lists and optional lap_stats dicts to compact
    scalar summaries prevents inconsistent-shape collation errors while preserving
    all standard scalar telemetry keys and raw_reward_yuan.
    """

    @staticmethod
    def _clean_info(info: Dict[str, Any]) -> Dict[str, Any]:
        cleaned: Dict[str, Any] = {}
        for k, v in info.items():
            if k == "events":
                cleaned["n_step_events"] = int(len(v)) if isinstance(v, (list, tuple)) else 0
            elif k == "lap_stats":
                cleaned["has_lap_stats"] = bool(v is not None)
                if isinstance(v, dict):
                    cleaned["last_lap_profit_yuan"] = float(v.get("lap_profit_yuan", 0.0))
                else:
                    cleaned["last_lap_profit_yuan"] = 0.0
            elif isinstance(v, dict):
                # Flatten shallow scalar sub-dicts (e.g., domain_rand) cleanly
                sub: Dict[str, Any] = {}
                for sk, sv in v.items():
                    if isinstance(sv, (bool, int, float, str, np.number, np.bool_)):
                        sub[sk] = sv
                cleaned[k] = sub
            elif v is None:
                continue
            else:
                cleaned[k] = v
        return cleaned

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        obs, info = self.env.reset(seed=seed, options=options)
        return obs, self._clean_info(info)

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, float(reward), bool(terminated), bool(truncated), self._clean_info(info)


class _EnvFactory:
    """Picklable worker factory compatible with multiprocessing 'spawn'."""

    def __init__(
        self,
        *,
        worker_idx: int,
        backend: str,
        worker_seed: int,
        site_indices: Optional[List[Union[int, str]]],
        domain_rand: bool,
        domain_rand_kwargs: Dict[str, Any],
        obs_normalize: bool,
        obs_normalize_kwargs: Dict[str, Any],
        safety_shaping: bool,
        safety_shaping_kwargs: Dict[str, Any],
        env_kwargs: Dict[str, Any],
    ) -> None:
        self.worker_idx = int(worker_idx)
        self.backend = str(backend)
        self.worker_seed = int(worker_seed)
        self.site_indices = site_indices
        self.domain_rand = bool(domain_rand)
        self.domain_rand_kwargs = dict(domain_rand_kwargs)
        self.obs_normalize = bool(obs_normalize)
        self.obs_normalize_kwargs = dict(obs_normalize_kwargs)
        self.safety_shaping = bool(safety_shaping)
        self.safety_shaping_kwargs = dict(safety_shaping_kwargs)
        self.env_kwargs = dict(env_kwargs)

    def __call__(self) -> gym.Env:
        _enforce_single_thread_env()

        kwargs = dict(self.env_kwargs)
        kwargs.setdefault("seed", self.worker_seed)

        # If caller did not specify a fixed scene and gave site_indices, assign an
        # initial site deterministically per worker (round-robin across site_indices).
        if (
            self.site_indices is not None
            and len(self.site_indices) > 0
            and "scene_dir" not in kwargs
            and "scene_id" not in kwargs
            and "site_spec" not in kwargs
        ):
            entries = _resolve_site_entries(self.site_indices)
            _, chosen_spec, _ = entries[self.worker_idx % len(entries)]
            kwargs["site_spec"] = chosen_spec

        env: gym.Env = ZhushanSlingEnv(backend=self.backend, **kwargs)

        if self.domain_rand:
            dr_kw = dict(self.domain_rand_kwargs)
            if self.site_indices is not None and "site_indices" not in dr_kw:
                dr_kw["site_indices"] = self.site_indices
            env = DomainRandomizationWrapper(env, **dr_kw)

        if self.safety_shaping:
            env = SafetyShapingWrapper(env, **self.safety_shaping_kwargs)

        if self.obs_normalize:
            env = ObservationNormalizeWrapper(env, **self.obs_normalize_kwargs)

        env = _SanitizeVecInfoWrapper(env)
        return env


def make_vec_env(
    backend: str = "reduced",
    num_envs: int = 4,
    site_indices: Optional[Sequence[Union[int, str]]] = None,
    async_mode: bool = True,
    domain_rand: bool = True,
    seed: int = 42,
    obs_normalize: bool = False,
    safety_shaping: bool = False,
    domain_rand_kwargs: Optional[Dict[str, Any]] = None,
    obs_normalize_kwargs: Optional[Dict[str, Any]] = None,
    safety_shaping_kwargs: Optional[Dict[str, Any]] = None,
    context: Optional[str] = "spawn",
    **env_kwargs: Any,
) -> gym.vector.VectorEnv:
    """Build a standard Gymnasium AsyncVectorEnv or SyncVectorEnv for ZhushanSlingEnv.

    Automatically sets ``OMP_NUM_THREADS=1``, ``OPENBLAS_NUM_THREADS=1``, and
    ``MKL_NUM_THREADS=1`` in both the parent process (prior to spawning workers)
    and every worker initializer, preventing CPU oversubscription and MuJoCo
    multi-process deadlocks.

    Args:
        backend: "reduced" or "mujoco".
        num_envs: Number of parallel sub-environments (>= 1).
        site_indices: Optional subset of site manifest indices (0..19) or
            site_id strings for train/val site isolation.
        async_mode: If True, returns ``AsyncVectorEnv``; else ``SyncVectorEnv``.
        domain_rand: If True, wraps each sub-env with DomainRandomizationWrapper.
        seed: Base RNG seed (worker ``i`` receives ``seed + i``).
        obs_normalize: If True, wraps each sub-env with ObservationNormalizeWrapper.
        safety_shaping: If True, wraps each sub-env with SafetyShapingWrapper.
        domain_rand_kwargs: Extra kwargs forwarded to DomainRandomizationWrapper.
        obs_normalize_kwargs: Extra kwargs forwarded to ObservationNormalizeWrapper.
        safety_shaping_kwargs: Extra kwargs forwarded to SafetyShapingWrapper.
        context: Multiprocessing start method for AsyncVectorEnv (default "spawn").
        **env_kwargs: Forwarded directly to ZhushanSlingEnv(...).

    Returns:
        Configured ``gymnasium.vector.VectorEnv``.
    """
    if num_envs < 1:
        raise ValueError(f"num_envs must be >= 1, got {num_envs}")
    if backend not in ("reduced", "mujoco"):
        raise ValueError(f"backend must be 'reduced' or 'mujoco', got {backend!r}")

    _enforce_single_thread_env()

    norm_site_indices: Optional[List[Union[int, str]]] = (
        list(site_indices) if site_indices is not None else None
    )
    dr_kw = dict(domain_rand_kwargs or {})
    obs_kw = dict(obs_normalize_kwargs or {})
    shaping_kw = dict(safety_shaping_kwargs or {})

    env_fns = [
        _EnvFactory(
            worker_idx=i,
            backend=backend,
            worker_seed=int(seed) + i,
            site_indices=norm_site_indices,
            domain_rand=domain_rand,
            domain_rand_kwargs=dr_kw,
            obs_normalize=obs_normalize,
            obs_normalize_kwargs=obs_kw,
            safety_shaping=safety_shaping,
            safety_shaping_kwargs=shaping_kw,
            env_kwargs=env_kwargs,
        )
        for i in range(int(num_envs))
    ]

    if async_mode:
        return gym.vector.AsyncVectorEnv(
            env_fns,
            shared_memory=True,
            context=context,
        )
    return gym.vector.SyncVectorEnv(env_fns)


__all__ = [
    "DEFAULT_DR_AIRFRAMES",
    "DomainRandomizationWrapper",
    "RunningMeanStd",
    "ObservationNormalizeWrapper",
    "SafetyShapingWrapper",
    "make_vec_env",
]
