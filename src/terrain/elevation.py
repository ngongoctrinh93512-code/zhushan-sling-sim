"""Fast terrain elevation, slope, normal, and corridor profile queries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

ArrayLike = Union[float, int, np.ndarray]


class TerrainQuery:
    """Bilinear terrain query in MuJoCo local metric coordinates (z_mj = z_abs - z_origin).

    Grid convention:
        z_grid has shape (ny, nx) where:
            row index iy in [0, ny-1] maps to y = y_min + iy * dy (iy=0 is -Y / y_min)
            col index ix in [0, nx-1] maps to x = x_min + ix * dx (ix=0 is -X / x_min)
    """

    def __init__(self, scene_meta_path: Union[str, Path]) -> None:
        meta_path = Path(scene_meta_path).resolve()
        with meta_path.open("r", encoding="utf-8") as f:
            self.meta: Dict[str, Any] = json.load(f)

        z_path = Path(self.meta["z_grid_path"])
        if not z_path.is_absolute():
            z_path = meta_path.parent / z_path
        elif not z_path.exists():
            candidate = meta_path.parent / z_path.name
            if candidate.exists():
                z_path = candidate

        self.z_grid: np.ndarray = np.load(z_path).astype(np.float64)
        self.scene_id: str = str(self.meta["scene_id"])
        self.x_min: float = float(self.meta["x_min"])
        self.x_max: float = float(self.meta["x_max"])
        self.y_min: float = float(self.meta["y_min"])
        self.y_max: float = float(self.meta["y_max"])
        self.nx: int = int(self.meta["nx"])
        self.ny: int = int(self.meta["ny"])
        self.dx: float = float(self.meta["dx"])
        self.dy: float = float(self.meta["dy"])
        self.z_origin: float = float(self.meta["z_origin"])
        self.z_span: float = float(self.meta["z_span"])
        self.pad_A: Tuple[float, float, float] = tuple(float(v) for v in self.meta["pad_A"])  # type: ignore[assignment]
        self.pad_B: Tuple[float, float, float] = tuple(float(v) for v in self.meta["pad_B"])  # type: ignore[assignment]

        if self.z_grid.shape != (self.ny, self.nx):
            raise ValueError(
                f"z_grid shape {self.z_grid.shape} does not match metadata ({self.ny}, {self.nx})"
            )

        self.x_coords: np.ndarray = np.linspace(self.x_min, self.x_max, self.nx, dtype=np.float64)
        self.y_coords: np.ndarray = np.linspace(self.y_min, self.y_max, self.ny, dtype=np.float64)

        # Precompute spatial gradients for fast slope/normal queries (axis 0 is y, axis 1 is x).
        self._dz_dy, self._dz_dx = np.gradient(self.z_grid, self.dy, self.dx)

        # Optional Meta 1m Canopy Height Model (CHM) grid aligned to local metric coordinates
        self.has_canopy_height: bool = False
        self.chm_grid: np.ndarray = np.zeros_like(self.z_grid, dtype=np.float64)
        self.chm_dx: float = self.dx
        self.chm_dy: float = self.dy
        self.chm_nx: int = self.nx
        self.chm_ny: int = self.ny
        chm_1m_path = meta_path.parent / "chm_grid_1m.npy"
        chm_5m_path = meta_path.parent / "chm_grid.npy"
        if chm_1m_path.exists():
            arr = np.load(chm_1m_path).astype(np.float64)
            if arr.ndim == 2 and arr.shape[0] >= 2 and arr.shape[1] >= 2:
                self.chm_grid = arr
                self.chm_ny, self.chm_nx = arr.shape
                self.chm_dx = (self.x_max - self.x_min) / float(self.chm_nx - 1)
                self.chm_dy = (self.y_max - self.y_min) / float(self.chm_ny - 1)
                self.has_canopy_height = True
        elif chm_5m_path.exists():
            arr = np.load(chm_5m_path).astype(np.float64)
            if arr.shape == self.z_grid.shape:
                self.chm_grid = arr
                self.has_canopy_height = True

        self._slope_deg_grid: np.ndarray = np.degrees(np.arctan(np.hypot(self._dz_dx, self._dz_dy)))

        self.radar_surface_meta: Dict[str, Any] = {}
        meta_json_path = meta_path.parent / "radar_surface_meta.json"
        if meta_json_path.exists():
            try:
                with meta_json_path.open("r", encoding="utf-8") as f:
                    loaded_meta = json.load(f)
                if isinstance(loaded_meta, dict):
                    self.radar_surface_meta = loaded_meta
            except Exception:
                self.radar_surface_meta = {}

        self.cop30_z_grid: Optional[np.ndarray] = None
        cop30_path = meta_path.parent / "cop30_z_grid.npy"
        if cop30_path.exists():
            try:
                arr = np.load(cop30_path).astype(np.float64)
                if arr.shape == self.z_grid.shape and np.all(np.isfinite(arr)):
                    self.cop30_z_grid = arr
            except Exception:
                self.cop30_z_grid = None

        self.radar_offset_3m: Optional[np.ndarray] = None
        self.radar_offset_dx: float = self.dx
        self.radar_offset_dy: float = self.dy
        radar_offset_path = meta_path.parent / "radar_offset_3m.npy"
        if radar_offset_path.exists():
            try:
                arr = np.load(radar_offset_path).astype(np.float64)
                if arr.ndim == 2 and arr.shape[0] >= 2 and arr.shape[1] >= 2 and np.all(np.isfinite(arr)):
                    self.radar_offset_3m = arr
                    self.radar_offset_dx = (self.x_max - self.x_min) / float(arr.shape[1] - 1)
                    self.radar_offset_dy = (self.y_max - self.y_min) / float(arr.shape[0] - 1)
            except Exception:
                self.radar_offset_3m = None

        self.radar_weight_3m: Optional[np.ndarray] = None
        self.radar_weight_dx: float = self.dx
        self.radar_weight_dy: float = self.dy
        radar_weight_path = meta_path.parent / "radar_weight_3m.npy"
        if radar_weight_path.exists():
            try:
                arr = np.load(radar_weight_path).astype(np.float64)
                if arr.ndim == 2 and arr.shape[0] >= 2 and arr.shape[1] >= 2 and np.all(np.isfinite(arr)):
                    self.radar_weight_3m = arr
                    self.radar_weight_dx = (self.x_max - self.x_min) / float(arr.shape[1] - 1)
                    self.radar_weight_dy = (self.y_max - self.y_min) / float(arr.shape[0] - 1)
            except Exception:
                self.radar_weight_3m = None

    @property
    def has_cop30_ground(self) -> bool:
        return self.cop30_z_grid is not None

    @property
    def has_empirical_radar_surface(self) -> bool:
        return self.radar_offset_3m is not None

    @staticmethod
    def _bilinear_sample_dims(
        field: np.ndarray,
        x: ArrayLike,
        y: ArrayLike,
        x_min: float,
        y_min: float,
        dx: float,
        dy: float,
        nx: int,
        ny: int,
    ) -> Union[float, np.ndarray]:
        is_scalar = np.ndim(x) == 0 and np.ndim(y) == 0
        x_arr, y_arr = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))

        fx = np.clip((x_arr - x_min) / dx, 0.0, float(nx - 1))
        fy = np.clip((y_arr - y_min) / dy, 0.0, float(ny - 1))

        ix = np.minimum(np.floor(fx).astype(np.int64), nx - 2)
        iy = np.minimum(np.floor(fy).astype(np.int64), ny - 2)

        tx = fx - ix
        ty = fy - iy

        v00 = field[iy, ix]
        v10 = field[iy, ix + 1]
        v01 = field[iy + 1, ix]
        v11 = field[iy + 1, ix + 1]

        out = (
            (1.0 - tx) * (1.0 - ty) * v00
            + tx * (1.0 - ty) * v10
            + (1.0 - tx) * ty * v01
            + tx * ty * v11
        )
        if is_scalar:
            return float(out.item())
        return out

    def _bilinear_sample_radar_grid(
        self, field: np.ndarray, x: ArrayLike, y: ArrayLike, dx: float, dy: float
    ) -> Union[float, np.ndarray]:
        ny, nx = field.shape
        return self._bilinear_sample_dims(field, x, y, self.x_min, self.y_min, dx, dy, nx, ny)

    def _bilinear_sample(
        self, field: np.ndarray, x: ArrayLike, y: ArrayLike
    ) -> Union[float, np.ndarray]:
        return self._bilinear_sample_dims(
            field, x, y, self.x_min, self.y_min, self.dx, self.dy, self.nx, self.ny
        )

    def get_elevation(self, x: ArrayLike, y: ArrayLike) -> Union[float, np.ndarray]:
        """Return terrain height z_mj (meters) via bilinear interpolation."""
        return self._bilinear_sample(self.z_grid, x, y)

    def get_elevation_cop30(self, x: ArrayLike, y: ArrayLike) -> Union[float, np.ndarray]:
        """Return Cop30 30m bare-earth height z_mj, falling back to z_grid when absent."""
        if self.cop30_z_grid is not None:
            return self._bilinear_sample(self.cop30_z_grid, x, y)
        return self.get_elevation(x, y)

    def get_radar_surface_offset(self, x: ArrayLike, y: ArrayLike) -> Union[float, np.ndarray]:
        """Return empirical 3m radar surface offset wrt z_grid (0.0 when absent)."""
        if self.radar_offset_3m is not None:
            return self._bilinear_sample_radar_grid(
                self.radar_offset_3m, x, y, self.radar_offset_dx, self.radar_offset_dy
            )
        if np.ndim(x) == 0 and np.ndim(y) == 0:
            return 0.0
        x_arr, y_arr = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
        return np.zeros_like(x_arr, dtype=np.float64)

    def get_radar_surface_weight(self, x: ArrayLike, y: ArrayLike) -> Union[float, np.ndarray]:
        """Return empirical 3m radar surface sample weight (0.0 when absent)."""
        if self.radar_weight_3m is not None:
            return self._bilinear_sample_radar_grid(
                self.radar_weight_3m, x, y, self.radar_weight_dx, self.radar_weight_dy
            )
        if np.ndim(x) == 0 and np.ndim(y) == 0:
            return 0.0
        x_arr, y_arr = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
        return np.zeros_like(x_arr, dtype=np.float64)

    def get_radar_surface_elevation(self, x: ArrayLike, y: ArrayLike) -> Union[float, np.ndarray]:
        """Return z_grid + radar_offset_3m (radar reflectance surface elevation)."""
        return self.get_elevation(x, y) + self.get_radar_surface_offset(x, y)

    def get_terrain_slope_deg(self, x: ArrayLike, y: ArrayLike) -> Union[float, np.ndarray]:
        """Return bilinearly interpolated precomputed slope grid (degrees) of z_grid."""
        return self._bilinear_sample(self._slope_deg_grid, x, y)

    def get_elevation_abs(self, x: ArrayLike, y: ArrayLike) -> Union[float, np.ndarray]:
        """Return absolute elevation (meters above datum) via bilinear interpolation."""
        val = self.get_elevation(x, y)
        return val + self.z_origin

    def get_canopy_height(self, x: ArrayLike, y: ArrayLike) -> Union[float, np.ndarray]:
        """Return real Meta 1m canopy height (meters above bare earth) via bilinear interpolation."""
        if not self.has_canopy_height:
            if np.ndim(x) == 0 and np.ndim(y) == 0:
                return 0.0
            x_arr, _ = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
            return np.zeros_like(x_arr, dtype=np.float64)
        is_scalar = np.ndim(x) == 0 and np.ndim(y) == 0
        x_arr, y_arr = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
        fx = np.clip((x_arr - self.x_min) / self.chm_dx, 0.0, float(self.chm_nx - 1))
        fy = np.clip((y_arr - self.y_min) / self.chm_dy, 0.0, float(self.chm_ny - 1))
        ix = np.minimum(np.floor(fx).astype(np.int64), self.chm_nx - 2)
        iy = np.minimum(np.floor(fy).astype(np.int64), self.chm_ny - 2)
        tx = fx - ix
        ty = fy - iy
        g = self.chm_grid
        out = (
            (1.0 - tx) * (1.0 - ty) * g[iy, ix]
            + tx * (1.0 - ty) * g[iy, ix + 1]
            + (1.0 - tx) * ty * g[iy + 1, ix]
            + tx * ty * g[iy + 1, ix + 1]
        )
        if is_scalar:
            return float(out.item())
        return out

    def get_canopy_top_elevation(self, x: ArrayLike, y: ArrayLike) -> Union[float, np.ndarray]:
        """Return bare-earth z_mj + real canopy height (meters in MuJoCo frame)."""
        return self.get_elevation(x, y) + self.get_canopy_height(x, y)

    def get_gradient(
        self, x: ArrayLike, y: ArrayLike
    ) -> Tuple[Union[float, np.ndarray], Union[float, np.ndarray]]:
        """Return (dz/dx, dz/dy) at (x, y)."""
        gx = self._bilinear_sample(self._dz_dx, x, y)
        gy = self._bilinear_sample(self._dz_dy, x, y)
        return gx, gy

    def get_slope_deg(self, x: ArrayLike, y: ArrayLike) -> Union[float, np.ndarray]:
        """Return terrain slope angle in degrees at (x, y)."""
        gx, gy = self.get_gradient(x, y)
        slope = np.degrees(np.arctan(np.hypot(gx, gy)))
        if np.ndim(x) == 0 and np.ndim(y) == 0:
            return float(slope)
        return slope

    def get_normal(self, x: float, y: float) -> np.ndarray:
        """Return unit upward terrain surface normal [nx, ny, nz] at scalar (x, y)."""
        gx, gy = self.get_gradient(float(x), float(y))
        n = np.array([-float(gx), -float(gy), 1.0], dtype=np.float64)
        return n / np.linalg.norm(n)

    def get_profile_along_line(
        self, x0: float, y0: float, x1: float, y1: float, step_m: float = 5.0
    ) -> Dict[str, Any]:
        """Sample elevation and slope along the line segment from (x0, y0) to (x1, y1)."""
        if step_m <= 0.0:
            raise ValueError(f"step_m must be positive, got {step_m}")
        dist = float(np.hypot(x1 - x0, y1 - y0))
        if dist == 0.0:
            s = np.array([0.0], dtype=np.float64)
            xs = np.array([float(x0)], dtype=np.float64)
            ys = np.array([float(y0)], dtype=np.float64)
        else:
            n_steps = max(2, int(np.ceil(dist / step_m)) + 1)
            s = np.linspace(0.0, dist, n_steps, dtype=np.float64)
            frac = s / dist
            xs = x0 + frac * (x1 - x0)
            ys = y0 + frac * (y1 - y0)

        zs = self.get_elevation(xs, ys)
        slopes = self.get_slope_deg(xs, ys)
        chms = self.get_canopy_height(xs, ys)
        return {
            "s": s,
            "x": xs,
            "y": ys,
            "z": zs,
            "chm": chms,
            "z_canopy_top": zs + chms,
            "slope_deg": slopes,
            "distance_m": dist,
        }
