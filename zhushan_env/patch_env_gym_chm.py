#!/usr/bin/env python3
"""
Upgrade ZhushanEnv (zhushan_env/env_gym.py) to support real Meta 1m Canopy Height (CHM):
  - Optional constructor arg `canopy_aware_clearance: bool = False` (100% backward compatible).
  - Helper `_effective_canopy_h(x, y)` smoothly tapers canopy height to 0 within 14m of Pad A / Pad B.
  - When `canopy_aware_clearance=True`, `_corridor_altitude(...)` clears the REAL canopy top (z_ground + chm).
  - Always logs `canopy_height_m`, `canopy_clearance_m`, and `min_canopy_clearance_m` in info, frame dict,
    and episode summary so both bare-earth and canopy-aware flights are audited against real Meta 1m trees.
"""
from pathlib import Path
import shutil

P = Path("/data/bamboo_mujoco_sim/zhushan_env/env_gym.py")


def main():
    txt = P.read_text()
    if "canopy_aware_clearance" in txt:
        print("env_gym.py already patched with canopy_aware_clearance")
        return
    shutil.copy2(P, P.with_suffix(".py.bak_pre_chm"))

    # 1. __init__ signature
    old_sig = """        render_mode: Optional[str] = None,
        seed: int = 42,
    ) -> None:"""
    new_sig = """        render_mode: Optional[str] = None,
        canopy_aware_clearance: bool = False,
        seed: int = 42,
    ) -> None:"""
    assert old_sig in txt, "init sig not found"
    txt = txt.replace(old_sig, new_sig, 1)

    old_attr = "        self.render_mode: Optional[str] = render_mode"
    new_attr = (
        "        self.render_mode: Optional[str] = render_mode\n"
        "        self.canopy_aware_clearance: bool = bool(canopy_aware_clearance)\n"
        "        self.canopy_pad_clear_radius_m: float = 14.0"
    )
    assert old_attr in txt, "render_mode attr not found"
    txt = txt.replace(old_attr, new_attr, 1)

    old_last = "        self._last_clearance_m: float = 0.0"
    new_last = (
        "        self._last_clearance_m: float = 0.0\n"
        "        self._last_canopy_h_m: float = 0.0\n"
        "        self._last_canopy_clearance_m: float = 0.0\n"
        "        self._global_min_canopy_clr: float = float('inf')"
    )
    assert old_last in txt, "_last_clearance_m init not found"
    txt = txt.replace(old_last, new_last, 1)

    # 2. _ground_z & _corridor_altitude
    old_corr = """    def _ground_z(self, x: float, y: float) -> float:
        return float(self._terrain_query.get_elevation(float(x), float(y)))

    def _corridor_altitude(
        self,
        x: float,
        y: float,
        dir_xy: np.ndarray,
        clearance_m: float,
        target_pad: np.ndarray,
        extra_guard: float = 0.0,
    ) -> float:
        z_max = compute_safe_altitude(x, y, self._terrain_query, clearance_m)
        remaining = float(np.hypot(target_pad[0] - x, target_pad[1] - y))
        for look_m in (5.0, 10.0, 18.0, 28.0, 42.0, 58.0):
            lm = min(look_m, remaining)
            lx = x + lm * float(dir_xy[0])
            ly = y + lm * float(dir_xy[1])
            z_max = max(z_max, compute_safe_altitude(lx, ly, self._terrain_query, clearance_m))
        return max(z_max, float(extra_guard))"""

    new_corr = """    def _ground_z(self, x: float, y: float) -> float:
        return float(self._terrain_query.get_elevation(float(x), float(y)))

    def _effective_canopy_h(self, x: float, y: float) -> float:
        if self._terrain_query is None or not getattr(self._terrain_query, "has_canopy_height", False):
            return 0.0
        chm = float(self._terrain_query.get_canopy_height(float(x), float(y)))
        if chm <= 0.0:
            return 0.0
        pa = self._terrain_query.pad_A
        pb = self._terrain_query.pad_B
        da = math.hypot(float(x) - float(pa[0]), float(y) - float(pa[1]))
        db = math.hypot(float(x) - float(pb[0]), float(y) - float(pb[1]))
        d_pad = min(da, db)
        r_clr = self.canopy_pad_clear_radius_m
        if d_pad <= r_clr:
            return 0.0
        if d_pad < r_clr + 10.0:
            return chm * ((d_pad - r_clr) / 10.0)
        return chm

    def _corridor_altitude(
        self,
        x: float,
        y: float,
        dir_xy: np.ndarray,
        clearance_m: float,
        target_pad: np.ndarray,
        extra_guard: float = 0.0,
    ) -> float:
        chm_0 = self._effective_canopy_h(x, y) if self.canopy_aware_clearance else 0.0
        z_max = compute_safe_altitude(x, y, self._terrain_query, clearance_m + chm_0)
        remaining = float(np.hypot(target_pad[0] - x, target_pad[1] - y))
        for look_m in (5.0, 10.0, 18.0, 28.0, 42.0, 58.0):
            lm = min(look_m, remaining)
            lx = x + lm * float(dir_xy[0])
            ly = y + lm * float(dir_xy[1])
            chm_l = self._effective_canopy_h(lx, ly) if self.canopy_aware_clearance else 0.0
            z_max = max(z_max, compute_safe_altitude(lx, ly, self._terrain_query, clearance_m + chm_l))
        return max(z_max, float(extra_guard))"""
    assert old_corr in txt, "_corridor_altitude block not found"
    txt = txt.replace(old_corr, new_corr, 1)

    # 3. Reset canopy trackers
    old_rst = "        self._global_min_clr = float(\"inf\")"
    if old_rst in txt:
        txt = txt.replace(
            old_rst,
            old_rst + "\n        self._global_min_canopy_clr = float(\"inf\")\n        self._last_canopy_h_m = 0.0\n        self._last_canopy_clearance_m = 0.0",
        )
    old_rst2 = "        self._last_step_events = []"
    txt = txt.replace(
        old_rst2,
        old_rst2 + "\n        self._last_canopy_h_m = 0.0\n        self._last_canopy_clearance_m = 0.0\n        self._global_min_canopy_clr = float(\"inf\")",
        1,
    )

    # 4. Compute real canopy height & canopy clearance at end of 20 Hz step
    old_end = """        # End of 20 Hz control step: compute tension, wind sample, swing/tension warnings, dense reward
        uav_pos_end, _, _, _ = self._get_uav_state()"""
    new_end = """        # End of 20 Hz control step: compute tension, wind sample, swing/tension warnings, dense reward
        uav_pos_end, _, _, _ = self._get_uav_state()
        ref_pos = self._get_bundle_state()[0] if self._is_loaded else self._get_hook_pos()
        self._last_canopy_h_m = self._effective_canopy_h(float(ref_pos[0]), float(ref_pos[1]))
        self._last_canopy_clearance_m = float(self._last_clearance_m - self._last_canopy_h_m)
        if self._phase in ("CRUISE_TO_B", "CLIMB_CRUISE_TO_A") and self._last_canopy_h_m > 0.5:
            self._global_min_canopy_clr = min(self._global_min_canopy_clr, self._last_canopy_clearance_m)"""
    assert old_end in txt, "end of 20 Hz step anchor not found"
    txt = txt.replace(old_end, new_end, 1)

    # 5. Add canopy fields to step info, _build_frame_dict, and episode summary
    old_info = '            "clearance_m": float(self._last_clearance_m),'
    new_info = (
        '            "clearance_m": float(self._last_clearance_m),\n'
        '            "canopy_height_m": float(self._last_canopy_h_m),\n'
        '            "canopy_clearance_m": float(self._last_canopy_clearance_m),'
    )
    assert txt.count(old_info) >= 1, "info clearance_m not found"
    txt = txt.replace(old_info, new_info)

    old_sum = '            "min_clearance_m": min_clr,'
    new_sum = (
        '            "min_clearance_m": min_clr,\n'
        '            "min_canopy_clearance_m": float(self._global_min_canopy_clr) if math.isfinite(self._global_min_canopy_clr) else float(min_clr),\n'
        '            "canopy_aware_clearance": bool(self.canopy_aware_clearance),\n'
        '            "has_real_chm": bool(getattr(self._terrain_query, "has_canopy_height", False)) if self._terrain_query is not None else False,'
    )
    assert old_sum in txt, "summary min_clearance_m not found"
    txt = txt.replace(old_sum, new_sum, 1)

    P.write_text(txt)
    print("PATCHED env_gym.py OK")


if __name__ == "__main__":
    main()
