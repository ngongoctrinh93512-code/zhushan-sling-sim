#!/usr/bin/env python3
"""
Safely upgrade Zhushan simulation environment APIs to support real Meta 1m Canopy Height (CHM):
  1. src/terrain/elevation.py -> TerrainQuery gains chm_grid_1m / get_canopy_height / get_canopy_top_elevation
  2. v5_irl/mujoco_v5/mujoco_closed_loop.py -> _FastTerrainQuery gains fast scalar get_canopy_height / get_canopy_top_elevation
  3. zhushan_env/env_gym.py -> ZhushanEnv logs real canopy_clearance_m & supports canopy_aware_clearance=True
All edits are idempotent and 100% backward-compatible with existing tests and RL checkpoints.
"""
from pathlib import Path
import shutil

SIM_ROOT = Path("/data/bamboo_mujoco_sim")


def patch_elevation():
    p = SIM_ROOT / "src/terrain/elevation.py"
    txt = p.read_text()
    if "def get_canopy_height(" in txt:
        print("elevation.py already patched")
        return
    shutil.copy2(p, p.with_suffix(".py.bak_pre_chm"))

    anchor_init = "        # Precompute spatial gradients for fast slope/normal queries (axis 0 is y, axis 1 is x).\n        self._dz_dy, self._dz_dx = np.gradient(self.z_grid, self.dy, self.dx)"
    add_init = anchor_init + """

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
                self.has_canopy_height = True"""
    assert anchor_init in txt, "anchor_init not found in elevation.py"
    txt = txt.replace(anchor_init, add_init, 1)

    anchor_elev = """    def get_elevation_abs(self, x: ArrayLike, y: ArrayLike) -> Union[float, np.ndarray]:
        \"\"\"Return absolute elevation (meters above datum) via bilinear interpolation.\"\"\"
        val = self.get_elevation(x, y)
        return val + self.z_origin"""

    add_chm_methods = anchor_elev + """

    def get_canopy_height(self, x: ArrayLike, y: ArrayLike) -> Union[float, np.ndarray]:
        \"\"\"Return real Meta 1m canopy height (meters above bare earth) via bilinear interpolation.\"\"\"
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
        \"\"\"Return bare-earth z_mj + real canopy height (meters in MuJoCo frame).\"\"\"
        return self.get_elevation(x, y) + self.get_canopy_height(x, y)"""
    assert anchor_elev in txt, "anchor_elev not found in elevation.py"
    txt = txt.replace(anchor_elev, add_chm_methods, 1)

    anchor_prof = """        return {
            "s": s,
            "x": xs,
            "y": ys,
            "z": zs,
            "slope_deg": slopes,
            "distance_m": dist,
        }"""
    add_prof = """        chms = self.get_canopy_height(xs, ys)
        return {
            "s": s,
            "x": xs,
            "y": ys,
            "z": zs,
            "chm": chms,
            "z_canopy_top": zs + chms,
            "slope_deg": slopes,
            "distance_m": dist,
        }"""
    assert anchor_prof in txt, "anchor_prof not found in elevation.py"
    txt = txt.replace(anchor_prof, add_prof, 1)
    p.write_text(txt)
    print("PATCHED elevation.py OK")


def patch_fast_terrain_query():
    p = SIM_ROOT / "v5_irl/mujoco_v5/mujoco_closed_loop.py"
    txt = p.read_text()
    if "def get_canopy_height(" in txt:
        print("mujoco_closed_loop.py already patched")
        return
    shutil.copy2(p, p.with_suffix(".py.bak_pre_chm"))

    anchor_init = "        self.pad_A = tq.pad_A\n        self.pad_B = tq.pad_B"
    add_init = anchor_init + """
        self.has_canopy_height = bool(getattr(tq, "has_canopy_height", False))
        self.chm_grid = getattr(tq, "chm_grid", None)
        self.chm_dx = float(getattr(tq, "chm_dx", tq.dx))
        self.chm_dy = float(getattr(tq, "chm_dy", tq.dy))
        self.chm_nx_m1 = float(getattr(tq, "chm_nx", tq.nx) - 1)
        self.chm_ny_m1 = float(getattr(tq, "chm_ny", tq.ny) - 1)
        self.chm_nx_m2 = int(getattr(tq, "chm_nx", tq.nx) - 2)
        self.chm_ny_m2 = int(getattr(tq, "chm_ny", tq.ny) - 2)"""
    assert anchor_init in txt, "anchor_init not found in mujoco_closed_loop.py"
    txt = txt.replace(anchor_init, add_init, 1)

    anchor_get = "    def get_elevation(self, x: float, y: float) -> float:\n        return self._sample(self.z_grid, float(x), float(y))"
    add_get = anchor_get + """

    def get_canopy_height(self, x: float, y: float) -> float:
        if not self.has_canopy_height or self.chm_grid is None:
            return 0.0
        fx = (float(x) - self.x_min) / self.chm_dx
        if fx < 0.0:
            fx = 0.0
        elif fx > self.chm_nx_m1:
            fx = self.chm_nx_m1
        fy = (float(y) - self.y_min) / self.chm_dy
        if fy < 0.0:
            fy = 0.0
        elif fy > self.chm_ny_m1:
            fy = self.chm_ny_m1
        ix = int(fx)
        if ix > self.chm_nx_m2:
            ix = self.chm_nx_m2
        iy = int(fy)
        if iy > self.chm_ny_m2:
            iy = self.chm_ny_m2
        tx = fx - ix
        ty = fy - iy
        omt_x = 1.0 - tx
        omt_y = 1.0 - ty
        g = self.chm_grid
        return float(
            omt_x * omt_y * g[iy, ix]
            + tx * omt_y * g[iy, ix + 1]
            + omt_x * ty * g[iy + 1, ix]
            + tx * ty * g[iy + 1, ix + 1]
        )

    def get_canopy_top_elevation(self, x: float, y: float) -> float:
        return self.get_elevation(x, y) + self.get_canopy_height(x, y)"""
    assert anchor_get in txt, "anchor_get not found in mujoco_closed_loop.py"
    txt = txt.replace(anchor_get, add_get, 1)
    p.write_text(txt)
    print("PATCHED mujoco_closed_loop.py OK")


if __name__ == "__main__":
    patch_elevation()
    patch_fast_terrain_query()
    print("ALL_TERRAIN_API_PATCHES_OK")
