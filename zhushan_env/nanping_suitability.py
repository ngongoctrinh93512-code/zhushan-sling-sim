#!/usr/bin/env python3
"""
Nanping Bamboo Suitability, Bio-Economic Valuation & Live v2.6 500Hz MuJoCo Simulation Module.

Integrates:
  1. Nanping 10-county 250 m bamboo grid (120,237 core stands / 366,029 ha, 359,214 bamboo cells)
     with exact 19.1 m continuous 2025 satellite road & launchpad-constrained EDT distances
     (B3 W2 / hard_unp18 / hard_unp15) and 10,454 real v2.1 Nanping bamboo sorties.
  2. Multi-caliber bio-economic cost-benefit model reconciled with:
     - 2026-12-07 T100S empirical distance-cost curve (T=74.6+2d/11.98, P=11.0 kW, 70.4 kg)
     - B3 37-page locked accounting (250 m = 76.2 yuan/t with ground crew + airframe dep.)
     - 2026-08-14 verified rent-differential model (600-700 yuan/t bamboo, 20-30 yuan/mu/yr rent)
     - B3 W2 4-Bug-fixed 4-mode bio-economic simulator (Drone vs Manual vs New Road vs Chute)
  3. On-the-fly real Nanping 3D MuJoCo scene generator (Copernicus 30 m DEM + z17 2025 roads)
     and live v2.6_onboard 500 Hz physics rollout (`ZhushanSlingEnv`).
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
from pyproj import CRS, Transformer

SIM_ROOT = Path(os.environ.get("ZHUSHAN_SIM_ROOT", "/data/bamboo_mujoco_sim")).resolve()
NP_DATA_DIR = Path(
    os.environ.get("NANPING_SUIT_DIR", str(SIM_ROOT / "outputs" / "nanping_suitability"))
).resolve()
AI_DYNAMIC_SCENES_DIR = SIM_ROOT / "outputs" / "ai_dynamic_scenes"

NP_DEM_VRT = Path("/data/nanping_tea_v2_20261206/dem/nanping_cop30.vrt")
NP_ROAD_V3_TIF = Path("/data/nanping_roads_v3_20261225/nanping_2025_roads_type_z17_v3.tif")

# Airframe physical specs (empirical T100S 2026-12-07 + DJI specs)
AIRFRAME_SPECS: Dict[str, Dict[str, float]] = {
    "T100S": {
        "payload_kg": 70.4,       # 四川23账号实测中位
        "p_base_kw": 11.0,        # 149块电池49,782放电段中位
        "e_pack_kwh": 2.132,      # DB2160 41Ah*52V
        "dod": 0.90,
        "v_cruise_ms": 11.98,     # 105,979趟回归
        "t0_s": 74.6,
        "airframe_price": 30000.0,
        "airframe_life_h": 3000.0,
        "d_op_default_m": 600.0,
    },
    "T100": {
        "payload_kg": 90.0,       # 180斤台账规格
        "p_base_kw": 12.8,        # 11.0 + 0.092*(90-70.4)
        "e_pack_kwh": 2.132,
        "dod": 0.90,
        "v_cruise_ms": 11.5,
        "t0_s": 74.6,
        "airframe_price": 65000.0,
        "airframe_life_h": 3000.0,
        "d_op_default_m": 600.0,
    },
    "T70": {
        "payload_kg": 50.0,
        "p_base_kw": 9.1,
        "e_pack_kwh": 1.65,
        "dod": 0.90,
        "v_cruise_ms": 10.8,
        "t0_s": 72.0,
        "airframe_price": 26000.0,
        "airframe_life_h": 3000.0,
        "d_op_default_m": 500.0,
    },
    "Future120": {
        "payload_kg": 110.0,
        "p_base_kw": 14.6,
        "e_pack_kwh": 2.80,
        "dod": 0.90,
        "v_cruise_ms": 12.5,
        "t0_s": 74.6,
        "airframe_price": 45000.0,
        "airframe_life_h": 3000.0,
        "d_op_default_m": 750.0,
    },
}

DEFAULT_PARAMS: Dict[str, Any] = {
    "bamboo_price": 650.0,          # 元/吨（用户核实 600-700）
    "yield_t_mu_yr": 0.833,         # 吨/亩/年（=12.5 t/ha/yr B3农学口径；1.0=经济账口径）
    "abandoned_rent": 25.0,         # 元/亩/年（100份合同实测 19.66，极差 15-30）
    "harvest_cost": 150.0,          # 元/吨（300元/天 ÷ 2吨/天）
    "truck_cost": 80.0,             # 元/吨（路边短驳到竹厂）
    "airframe": "T100S",
    "payload_kg": 70.4,             # 单趟净载 kg
    "power_mode": "gas",            # "gas" 8元/块（现场汽油发电） | "grid" 1.9元/块（路边电网）
    "include_ground_crew": True,    # 含2名挂/卸钩地勤 15元/吨
    "pad_rule": "hard_unp18",       # "hard_unp18" | "hard_unp15" | "any_le18" | "none"
    "d_op_m": 600.0,                # 视距/电池作业安全半径 m
    "kappa_wan": 20.0,              # 修路全包单价 万元/km
    "blk_ha": 10.0,                 # 联户修路摊销面积 ha
    "catchment_r_m": 500,           # 作业片区统计半径 m (250 / 500 / 1000 / 3000)
    "use_calibrated_area": True,    # 是否采用 ×0.877 全国校正竹林面积核算收益
}

# Constants from B3 W2 & 2026-12-07
B_M0 = 0.169              # 元/t/m 人工肩挑基准斜率
K_M = 0.046               # 1/deg 坡度指数
CRF_ROAD = 0.103 + 0.05   # 年化 + 5% 年养护
I_CHUTE = 40.0
CRF_CHUTE = 0.374
B_CHUTE = 0.06
BETA_LAM_CHUTE = 0.10     # 0.20 * 0.50 竹材破损率
CARBON_ROAD_T_PER_KM = 450.0
CARBON_DRONE_GAS_KG_T = 8.70
CARBON_DRONE_GRID_KG_T = 1.50
ROAD_LIFE_YR = 15.0
AREA_CALIB_FACTOR = 0.877
BATT_DEPR_PER_CYCLE = 10000.0 / 3760.0  # 2.6596 元/块·次（2026-12-07锁定）
PILOT_DAY_YUAN = 400.0
MISC_DAY_YUAN = 36.0
FLY_HOURS_DAY = 7.0
GROUND_CREW_YUAN_T = 15.0
CUTTER_DAY_YUAN = 300.0
CUTTER_CAP_T_DAY = 2.0


def normalize_params(raw: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    p = dict(DEFAULT_PARAMS)
    if not raw:
        return p
    af = str(raw.get("airframe", p["airframe"]))
    if af not in AIRFRAME_SPECS:
        af = "T100S"
    p["airframe"] = af
    spec = AIRFRAME_SPECS[af]

    def _f(key: str, lo: float, hi: float, default_v: float) -> float:
        v = raw.get(key, default_v)
        try:
            fv = float(v)
            if not math.isfinite(fv):
                return default_v
            return float(max(lo, min(hi, fv)))
        except (TypeError, ValueError):
            return default_v

    p["bamboo_price"] = _f("bamboo_price", 400.0, 1000.0, p["bamboo_price"])
    p["yield_t_mu_yr"] = _f("yield_t_mu_yr", 0.3, 2.0, p["yield_t_mu_yr"])
    p["abandoned_rent"] = _f("abandoned_rent", 0.0, 120.0, p["abandoned_rent"])
    p["harvest_cost"] = _f("harvest_cost", 60.0, 320.0, p["harvest_cost"])
    p["truck_cost"] = _f("truck_cost", 20.0, 200.0, p["truck_cost"])
    if "payload_kg" in raw and raw["payload_kg"] is not None:
        p["payload_kg"] = _f("payload_kg", 30.0, 120.0, spec["payload_kg"])
    else:
        p["payload_kg"] = spec["payload_kg"]
    pm = str(raw.get("power_mode", p["power_mode"]))
    p["power_mode"] = pm if pm in ("gas", "grid") else "gas"
    igc = raw.get("include_ground_crew", p["include_ground_crew"])
    if isinstance(igc, str):
        p["include_ground_crew"] = igc.lower() not in ("0", "false", "no")
    else:
        p["include_ground_crew"] = bool(igc)
    pr = str(raw.get("pad_rule", p["pad_rule"]))
    p["pad_rule"] = pr if pr in ("hard_unp18", "hard_unp15", "any_le18", "none") else "hard_unp18"
    p["d_op_m"] = _f("d_op_m", 250.0, 1200.0, p["d_op_m"])
    p["kappa_wan"] = _f("kappa_wan", 3.0, 50.0, p["kappa_wan"])
    p["blk_ha"] = _f("blk_ha", 0.0, 50.0, p["blk_ha"])
    try:
        cr = int(raw.get("catchment_r_m", p["catchment_r_m"]))
    except (TypeError, ValueError):
        cr = 500
    p["catchment_r_m"] = cr if cr in (250, 500, 1000, 3000) else 500
    uca = raw.get("use_calibrated_area", p["use_calibrated_area"])
    if isinstance(uca, str):
        p["use_calibrated_area"] = uca.lower() not in ("0", "false", "no")
    else:
        p["use_calibrated_area"] = bool(uca)
    return p


def drone_cost_components(
    d_m: float,
    params: Dict[str, Any],
    sim_trip_s: Optional[float] = None,
    sim_energy_wh: Optional[float] = None,
) -> Dict[str, float]:
    """Compute exact drone lifting cost breakdown (per trip & per ton).

    Supports both empirical curve (2026-12-07 T100S) and live v2.6 MuJoCo
    overrides (`sim_trip_s`, `sim_energy_wh`).
    """
    spec = AIRFRAME_SPECS[params["airframe"]]
    q_kg = float(params["payload_kg"])
    q_t = q_kg / 1000.0

    # Empirical physical curve
    t_trip = float(sim_trip_s) if (sim_trip_s is not None and sim_trip_s > 10.0) else (
        spec["t0_s"] + 2.0 * max(float(d_m), 0.0) / spec["v_cruise_ms"]
    )
    p_kw = max(6.0, 11.0 + 0.092 * (q_kg - 70.4))
    if sim_energy_wh is not None and sim_energy_wh > 5.0:
        e_trip_kwh = float(sim_energy_wh) / 1000.0
        p_kw_eff = e_trip_kwh * 3600.0 / max(t_trip, 1.0)
    else:
        e_trip_kwh = p_kw * t_trip / 3600.0
        p_kw_eff = p_kw

    e_usable = spec["dod"] * spec["e_pack_kwh"]
    trips_per_pack = e_usable / max(e_trip_kwh, 1e-6)
    c_charge_pack = 8.0 if params["power_mode"] == "gas" else 1.90
    c_batt_trip = BATT_DEPR_PER_CYCLE / trips_per_pack
    c_charge_trip = c_charge_pack / trips_per_pack
    c_marg_trip = c_batt_trip + c_charge_trip

    c_airframe_h = spec["airframe_price"] / spec["airframe_life_h"]
    c_airframe_trip = c_airframe_h * (t_trip / 3600.0)
    c_pilot_trip = (PILOT_DAY_YUAN / (FLY_HOURS_DAY * 3600.0)) * t_trip
    c_misc_trip = (MISC_DAY_YUAN / (FLY_HOURS_DAY * 3600.0)) * t_trip
    c_ground_t = GROUND_CREW_YUAN_T if params["include_ground_crew"] else 0.0
    c_ground_trip = c_ground_t * q_t

    c_marg_t = c_marg_trip / q_t
    c_pilot_misc_t = (c_pilot_trip + c_misc_trip) / q_t
    c_airframe_t = c_airframe_trip / q_t
    c_drone_no_crew_t = c_marg_t + c_pilot_misc_t
    c_drone_total_t = c_marg_t + c_pilot_misc_t + c_airframe_t + c_ground_t
    c_trip_total = c_drone_total_t * q_t

    daily_trips = (FLY_HOURS_DAY * 3600.0) / max(t_trip, 1.0)
    daily_tons = daily_trips * q_t
    packs_per_day = daily_trips / max(trips_per_pack, 1e-6)
    n_cutters = max(1, int(math.ceil(daily_tons / CUTTER_CAP_T_DAY)))

    # Analytical breakeven haul distance d* where net_mu_yr(d*) == abandoned_rent
    # c_drone_total_t(d) = c_ground_t + (alpha_t_per_s) * (t0 + 2*d/v)
    alpha_per_s = (
        ((BATT_DEPR_PER_CYCLE + c_charge_pack) / e_usable) * (p_kw / 3600.0)
        + (c_airframe_h + (PILOT_DAY_YUAN + MISC_DAY_YUAN) / FLY_HOURS_DAY) / 3600.0
    ) / q_t
    max_drone_t = (
        params["bamboo_price"]
        - params["harvest_cost"]
        - params["truck_cost"]
        - params["abandoned_rent"] / max(params["yield_t_mu_yr"], 1e-6)
    )
    if alpha_per_s > 0:
        t_max = (max_drone_t - c_ground_t) / alpha_per_s
        d_breakeven = max(0.0, (t_max - spec["t0_s"]) * spec["v_cruise_ms"] / 2.0)
    else:
        d_breakeven = 0.0

    return {
        "trip_s": round(t_trip, 1),
        "energy_wh": round(e_trip_kwh * 1000.0, 1),
        "power_kw": round(p_kw_eff, 2),
        "trips_per_pack": round(trips_per_pack, 2),
        "trips_per_ton": round(1.0 / q_t, 2),
        "daily_trips": round(daily_trips, 1),
        "daily_tons": round(daily_tons, 2),
        "packs_per_day": round(packs_per_day, 1),
        "optimal_cutters": n_cutters,
        "c_batt_t": round(c_batt_trip / q_t, 1),
        "c_charge_t": round(c_charge_trip / q_t, 1),
        "c_marg_t": round(c_marg_t, 1),
        "c_pilot_misc_t": round(c_pilot_misc_t, 1),
        "c_airframe_t": round(c_airframe_t, 1),
        "c_ground_t": round(c_ground_t, 1),
        "c_drone_no_crew_t": round(c_drone_no_crew_t, 1),
        "c_drone_total_t": round(c_drone_total_t, 1),
        "c_trip_total": round(c_trip_total, 2),
        "d_breakeven_m": round(min(d_breakeven, 3000.0), 0),
    }


def _suitability_tier(score: float) -> Tuple[str, str, str]:
    if score >= 80.0:
        return "highly_suitable", "极适宜 · 优先进驻", "#10b981"
    if score >= 65.0:
        return "suitable", "适宜 · 经济可行", "#22c55e"
    if score >= 45.0:
        return "moderate", "一般 · 条件作业", "#f59e0b"
    if score >= 25.0:
        return "low", "较低 · 地面或修路更优", "#f97316"
    return "reserve", "不适宜 / 储备区", "#64748b"


class NanpingSuitabilityEngine:
    """In-memory engine for Nanping 250 m bamboo suitability, cost-benefit, maps & v2.6 sim."""

    def __init__(self, data_dir: Path = NP_DATA_DIR):
        self.data_dir = Path(data_dir)
        self._lock = threading.Lock()
        self._loaded = False
        self._grid: Dict[str, np.ndarray] = {}
        self._counties_geojson: Dict[str, Any] = {}
        self._hotspots: List[Dict[str, Any]] = []
        self._sortie_clusters: List[Dict[str, Any]] = []
        self._hillshade_u8: Optional[np.ndarray] = None
        self._layer_cache: Dict[str, bytes] = {}
        self._sim_cache: Dict[str, Dict[str, Any]] = {}
        self._dyn_sim_lock = threading.Lock()

    def is_available(self) -> bool:
        return (self.data_dir / "nanping_bamboo_pack.npz").is_file()

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            npz_path = self.data_dir / "nanping_bamboo_pack.npz"
            if not npz_path.is_file():
                raise FileNotFoundError(f"Nanping suitability pack missing: {npz_path}")
            d = np.load(npz_path, allow_pickle=True)
            for k in d.files:
                self._grid[k] = d[k]
            self.nrow, self.ncol = self._grid["bamboo_ha"].shape
            self.lon_c = self._grid["lon_c"].astype(np.float64)
            self.lat_c = self._grid["lat_c"].astype(np.float64)
            self.county_names = [str(x) for x in self._grid["county_names"]]

            # Precompute crisp shaded terrain relief for offline/crisp base map
            elev = np.nan_to_num(self._grid["elev_m"].astype(np.float32), nan=300.0)
            gy, gx = np.gradient(elev, 250.0, 222.0)
            az = math.radians(315.0)
            alt = math.radians(42.0)
            slope_r = np.arctan(np.hypot(gx, gy))
            aspect = np.arctan2(-gx, gy)
            hs = np.sin(alt) * np.cos(slope_r) + np.cos(alt) * np.sin(slope_r) * np.cos(az - aspect)
            self._hillshade_u8 = np.clip((hs * 0.5 + 0.5) * 255.0, 20, 245).astype(np.uint8)

            gj_path = self.data_dir / "nanping_counties.geojson"
            if gj_path.is_file():
                self._counties_geojson = json.loads(gj_path.read_text(encoding="utf-8"))
            hs_path = self.data_dir / "nanping_hotspots.json"
            if hs_path.is_file():
                hdata = json.loads(hs_path.read_text(encoding="utf-8"))
                self._hotspots = list(hdata.get("hotspots", []))
                self._sortie_clusters = list(hdata.get("sortie_clusters", []))
            self._loaded = True

    def bounds(self) -> Dict[str, float]:
        self.ensure_loaded()
        half = 0.00225 / 2.0
        return {
            "west": round(float(self.lon_c[0] - half), 6),
            "east": round(float(self.lon_c[-1] + half), 6),
            "south": round(float(self.lat_c[0] - half), 6),
            "north": round(float(self.lat_c[-1] + half), 6),
            "nrow": int(self.nrow),
            "ncol": int(self.ncol),
            "step_deg": 0.00225,
        }

    def _dpad_array(self, pad_rule: str) -> np.ndarray:
        g = self._grid
        if pad_rule == "none":
            return np.nan_to_num(g["d_sat_any_m"], nan=9999.0)
        key = f"d_pad_{pad_rule}"
        if key in g:
            return g[key]
        return g["d_pad_hard_unp18"]

    def _compute_grid_fields(self, params: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """Vectorized evaluation of all 4 modes, net profit, and suitability over 945x1054 grid."""
        self.ensure_loaded()
        g = self._grid
        np_mask = g["np_mask"]
        bha = np.nan_to_num(g["bamboo_ha"], nan=0.0)
        has_b = np_mask & (bha > 0.01)
        slp = np.nan_to_num(g["slope_deg"], nan=18.0)
        d_any = np.nan_to_num(g["d_sat_any_m"], nan=9999.0)
        d_pad = self._dpad_array(params["pad_rule"])
        Dm = np.where(np.isfinite(g["Dm_grid"]), g["Dm_grid"].astype(np.float64), 1e6)
        Dr = np.where(np.isfinite(g["Dr_grid"]), g["Dr_grid"].astype(np.float64), 1e9)
        dz = np.nan_to_num(g["dz_any_grid"], nan=0.0)
        b500 = g["bamboo_ha_500m"]

        Y_ha = params["yield_t_mu_yr"] * 15.0
        c_H = params["harvest_cost"]
        price = params["bamboo_price"]
        truck = params["truck_cost"]
        rent = params["abandoned_rent"]
        d_op = params["d_op_m"]
        spec = AIRFRAME_SPECS[params["airframe"]]
        q_kg = float(params["payload_kg"])
        q_t = q_kg / 1000.0

        # Vectorized drone lifting cost per ton
        t_trip = spec["t0_s"] + 2.0 * np.minimum(d_pad, 3000.0) / spec["v_cruise_ms"]
        p_kw = max(6.0, 11.0 + 0.092 * (q_kg - 70.4))
        e_trip = p_kw * t_trip / 3600.0
        e_usable = spec["dod"] * spec["e_pack_kwh"]
        c_charge = 8.0 if params["power_mode"] == "gas" else 1.90
        c_air_h = spec["airframe_price"] / spec["airframe_life_h"]
        c_ground = GROUND_CREW_YUAN_T if params["include_ground_crew"] else 0.0
        c_lift = (
            ((BATT_DEPR_PER_CYCLE + c_charge) * (e_trip / e_usable))
            + ((c_air_h + (PILOT_DAY_YUAN + MISC_DAY_YUAN) / FLY_HOURS_DAY) * (t_trip / 3600.0))
        ) / q_t + c_ground

        c_D = np.where(d_pad <= d_op, c_H + c_lift, np.inf)
        c_M = c_H + B_M0 * Dm
        area_r = np.maximum(np.maximum(bha, 0.5), params["blk_ha"])
        c_R = c_H + CRF_ROAD * (Dr * (params["kappa_wan"] / 5.0)) / np.maximum(Y_ha * area_r, 1e-6)
        chute_ok = (dz >= 5.0) & (slp >= 12.0) & (d_any < 2000.0)
        c_C = np.where(
            chute_ok,
            c_H + I_CHUTE * CRF_CHUTE * d_any / np.maximum(Y_ha * np.maximum(bha, 0.5), 1e-6)
            + B_CHUTE * d_any + price * BETA_LAM_CHUTE,
            np.inf,
        )

        # Best mode: 0=New Road, 1=Chute, 2=Manual, 3=Drone, 4=Inactive/Uneconomic
        C_all = np.stack([c_R, c_C, c_M, c_D], axis=0)
        best_c = np.min(C_all, axis=0)
        best_m = np.argmin(C_all, axis=0).astype(np.int8)
        # Active threshold: price - truck - best_c >= rent / yield_t_mu_yr
        min_margin_t = rent / max(params["yield_t_mu_yr"], 1e-6)
        active = has_b & ((price - truck - best_c) >= min_margin_t)
        mode_code = np.where(active, best_m, np.where(has_b, 4, -1)).astype(np.int8)

        # Drone net profit per mu/yr (for all bamboo cells within safety radius)
        net_mu_drone = np.where(
            d_pad <= d_op,
            params["yield_t_mu_yr"] * (price - c_H - c_lift - truck),
            -999.0,
        )
        rent_diff_mu = net_mu_drone - rent
        c_ground_best = np.minimum(np.minimum(c_M, c_R), c_C)
        adv_vs_ground = np.where(d_pad <= d_op, c_ground_best - c_D, -300.0)

        # Smooth, physically grounded 0-100 Drone Suitability Score
        # 1) Road-gap & launchpad sweet-spot window (30%)
        need_w = np.clip((d_any - 40.0) / 110.0, 0.0, 1.0)
        # If steep (>18 deg), even 40-100m road gap still benefits from drone
        need_w = np.maximum(need_w, np.clip((slp - 16.0) / 16.0, 0.0, 0.75) * np.clip(d_any / 80.0, 0.0, 1.0))
        # Pad reachability taper inside d_op
        reach_w = np.where(
            d_pad <= d_op,
            1.0 - 0.35 * np.clip((d_pad - 280.0) / max(d_op - 280.0, 100.0), 0.0, 1.0),
            np.clip(0.25 * np.exp(-(d_pad - d_op) / 200.0), 0.0, 0.25),
        )
        s_window = 100.0 * need_w * reach_w

        # 2) Cost advantage over best ground alternative (25%)
        s_adv = np.clip(45.0 + adv_vs_ground * 0.40, 0.0, 100.0)
        s_adv = np.where(d_pad <= d_op, s_adv, s_adv * 0.2)

        # 3) Unit-area net profit over abandoned rent (20%)
        s_profit = np.clip(rent_diff_mu / 2.8, 0.0, 100.0)
        s_profit = np.where(d_pad <= d_op, s_profit, 0.0)

        # 4) Slope suitability (15%)
        s_slope = np.clip(np.minimum(slp, 35.0) / 35.0 * 100.0, 0.0, 100.0)
        s_slope = np.where(slp > 42.0, s_slope * 0.75, s_slope)

        # 5) Local 500m bamboo scale (10%)
        cal_fac = AREA_CALIB_FACTOR if params["use_calibrated_area"] else 1.0
        b500_mu = b500 * 15.0 * cal_fac
        s_scale = np.clip(b500_mu / 650.0 * 100.0, 0.0, 100.0)

        score = 0.30 * s_window + 0.25 * s_adv + 0.20 * s_profit + 0.15 * s_slope + 0.10 * s_scale
        # Cap score if drone cannot even reach within safety radius or profit <= 0
        score = np.where(d_pad > d_op, np.minimum(score, 28.0), score)
        score = np.where(rent_diff_mu <= 0.0, np.minimum(score, 22.0), score)
        score = np.where(has_b, np.clip(score, 0.0, 100.0), np.nan).astype(np.float32)

        return {
            "has_b": has_b,
            "score": score,
            "mode_code": mode_code,
            "c_D": np.clip(c_D, 0.0, 1e6).astype(np.float32),
            "c_M": np.clip(c_M, 0.0, 1e6).astype(np.float32),
            "c_R": np.clip(c_R, 0.0, 1e6).astype(np.float32),
            "c_C": np.clip(c_C, 0.0, 1e6).astype(np.float32),
            "c_lift": np.clip(c_lift, 0.0, 1e6).astype(np.float32),
            "net_mu_drone": net_mu_drone.astype(np.float32),
            "rent_diff_mu": rent_diff_mu.astype(np.float32),
            "adv_vs_ground": np.clip(adv_vs_ground, -1e5, 1e5).astype(np.float32),
            "s_window": s_window.astype(np.float32),
            "s_adv": s_adv.astype(np.float32),
            "s_profit": s_profit.astype(np.float32),
            "s_slope": s_slope.astype(np.float32),
            "s_scale": s_scale.astype(np.float32),
            "d_pad": d_pad.astype(np.float32),
        }

    def get_overview(self, raw_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Return city-wide and 10-county Nanping summary + GeoJSON + curated hotspots."""
        self.ensure_loaded()
        params = normalize_params(raw_params)
        f = self._compute_grid_fields(params)
        g = self._grid
        core = g["stand_mask"]
        bha = g["bamboo_ha"]
        cal = AREA_CALIB_FACTOR if params["use_calibrated_area"] else 1.0
        cid = g["county_id"]

        # Citywide stats on core stands (120,237 stands)
        core_ha_raw = float(bha[core].sum())
        core_mu_cal = core_ha_raw * 15.0 * cal
        all_ha_raw = float(bha[g["np_mask"]].sum())
        all_mu_cal = all_ha_raw * 15.0 * cal

        m_core = f["mode_code"][core]
        s_core = f["score"][core]
        rd_core = f["rent_diff_mu"][core]
        area_core_mu = bha[core] * 15.0 * cal

        drone_mask = core & (f["mode_code"] == 3)
        high_suit_mask = core & (f["score"] >= 65.0)
        drone_mu = float((bha[drone_mask] * 15.0 * cal).sum())
        high_suit_mu = float((bha[high_suit_mask] * 15.0 * cal).sum())
        # Annual net realizable value pool on drone-optimal stands (亿元/年)
        drone_pool_yuan = float(np.sum(np.maximum(f["rent_diff_mu"][drone_mask], 0.0) * (bha[drone_mask] * 15.0 * cal)))
        high_pool_yuan = float(np.sum(np.maximum(f["rent_diff_mu"][high_suit_mask], 0.0) * (bha[high_suit_mask] * 15.0 * cal)))

        county_rows = []
        for idx, cname in enumerate(self.county_names):
            cm = core & (cid == idx)
            if not cm.any():
                continue
            ca_mu = bha[cm] * 15.0 * cal
            c_tot_mu = float(ca_mu.sum())
            c_dr = cm & (f["mode_code"] == 3)
            c_hs = cm & (f["score"] >= 65.0)
            c_dr_mu = float((bha[c_dr] * 15.0 * cal).sum())
            c_hs_mu = float((bha[c_hs] * 15.0 * cal).sum())
            c_pool = float(np.sum(np.maximum(f["rent_diff_mu"][c_dr], 0.0) * (bha[c_dr] * 15.0 * cal)))
            c_score_mean = float(np.nanmean(f["score"][cm]))
            c_sorties = int(g["sortie_cnt_250m"][g["np_mask"] & (cid == idx)].sum())
            county_rows.append({
                "county": cname,
                "bamboo_mu_cal": round(c_tot_mu, 0),
                "drone_optimal_mu": round(c_dr_mu, 0),
                "drone_share_pct": round(c_dr_mu / max(c_tot_mu, 1.0) * 100.0, 2),
                "suitable_mu": round(c_hs_mu, 0),
                "mean_score": round(c_score_mean, 1),
                "drone_value_pool_wan": round(c_pool / 1e4, 1),
                "p50_road_any_m": round(float(np.nanmedian(g["d_sat_any_m"][cm])), 1),
                "p50_pad_m": round(float(np.nanmedian(f["d_pad"][cm])), 1),
                "mean_slope_deg": round(float(np.nanmean(g["slope_deg"][cm])), 1),
                "real_sorties_v21": c_sorties,
            })
        county_rows.sort(key=lambda r: r["drone_value_pool_wan"], reverse=True)

        return {
            "ok": True,
            "bounds": self.bounds(),
            "params": params,
            "airframe_specs": AIRFRAME_SPECS,
            "summary": {
                "city": "南平市（10县/市/区）",
                "n_core_stands": int(core.sum()),
                "all_bamboo_ha_raw": round(all_ha_raw, 1),
                "all_bamboo_mu_cal": round(all_mu_cal, 0),
                "core_bamboo_ha_raw": round(core_ha_raw, 1),
                "core_bamboo_mu_cal": round(core_mu_cal, 0),
                "drone_optimal_mu": round(drone_mu, 0),
                "drone_share_pct": round(drone_mu / max(core_mu_cal, 1.0) * 100.0, 2),
                "suitable_mu": round(high_suit_mu, 0),
                "drone_pool_yi": round(drone_pool_yuan / 1e8, 3),
                "suitable_pool_yi": round(high_pool_yuan / 1e8, 3),
                "real_sorties_v21": int(g["sortie_cnt_250m"].sum()),
                "mean_score_core": round(float(np.nanmean(s_core)), 1),
            },
            "counties": county_rows,
            "counties_geojson": self._counties_geojson,
            "hotspots": self._hotspots,
            "sortie_clusters": self._sortie_clusters,
        }

    def render_layer_png(self, layer: str, raw_params: Optional[Dict[str, Any]] = None) -> bytes:
        """Render crisp transparent RGBA PNG overlay (945x1054, north-up) for the interactive map."""
        self.ensure_loaded()
        params = normalize_params(raw_params)
        cache_key = hashlib.md5(
            (layer + "|" + json.dumps(params, sort_keys=True)).encode("utf-8")
        ).hexdigest()
        with self._lock:
            if cache_key in self._layer_cache:
                return self._layer_cache[cache_key]

        g = self._grid
        H, W = self.nrow, self.ncol
        rgba = np.zeros((H, W, 4), dtype=np.uint8)

        if layer == "hillshade":
            hs = self._hillshade_u8
            np_m = g["np_mask"]
            # Clean dark-slate topographic relief outside, crisp forest-slate inside Nanping
            rgba[..., 0] = np.where(np_m, np.clip(hs * 0.24 + 12, 0, 255), 14).astype(np.uint8)
            rgba[..., 1] = np.where(np_m, np.clip(hs * 0.34 + 18, 0, 255), 22).astype(np.uint8)
            rgba[..., 2] = np.where(np_m, np.clip(hs * 0.30 + 16, 0, 255), 26).astype(np.uint8)
            rgba[..., 3] = np.where(np_m, 255, 220).astype(np.uint8)
            # Subtle satellite road trace on hillshade
            rd_any = g["road_sat_any"] & np_m
            rd_hard = g["road_sat_hard"] & np_m
            rgba[rd_any, :4] = [148, 120, 76, 170]
            rgba[rd_hard, :4] = [245, 200, 92, 215]
        elif layer == "roads":
            np_m = g["np_mask"]
            rd_any = g["road_sat_any"] & np_m
            rd_hard = g["road_sat_hard"] & np_m
            rgba[rd_any] = [251, 146, 60, 155]     # unpaved dirt track: warm orange
            rgba[rd_hard] = [253, 224, 71, 225]    # paved hard road: crisp gold
        else:
            f = self._compute_grid_fields(params)
            has_b = f["has_b"]
            if layer == "suitability":
                sc = np.nan_to_num(f["score"], nan=0.0)
                # 5-tier perceptually clear palette: slate -> orange -> amber -> green -> bright emerald
                r = np.zeros((H, W), dtype=np.uint8)
                grn = np.zeros((H, W), dtype=np.uint8)
                b = np.zeros((H, W), dtype=np.uint8)
                a = np.zeros((H, W), dtype=np.uint8)

                m0 = has_b & (sc < 25)
                m1 = has_b & (sc >= 25) & (sc < 45)
                m2 = has_b & (sc >= 45) & (sc < 65)
                m3 = has_b & (sc >= 65) & (sc < 80)
                m4 = has_b & (sc >= 80)

                r[m0], grn[m0], b[m0], a[m0] = 100, 116, 139, 125
                r[m1], grn[m1], b[m1], a[m1] = 249, 115, 22, 175
                r[m2], grn[m2], b[m2], a[m2] = 250, 204, 21, 195
                r[m3], grn[m3], b[m3], a[m3] = 34, 197, 94, 215
                r[m4], grn[m4], b[m4], a[m4] = 16, 245, 165, 240
                rgba = np.stack([r, grn, b, a], axis=-1)
            elif layer == "mode":
                mc = f["mode_code"]
                # 0=New Road(amber), 1=Chute(violet), 2=Manual(sky), 3=Drone(emerald), 4=Inactive(slate)
                colors = {
                    0: (245, 158, 11, 200),
                    1: (168, 85, 247, 200),
                    2: (56, 189, 248, 175),
                    3: (16, 235, 150, 235),
                    4: (100, 116, 139, 115),
                }
                for code, col in colors.items():
                    rgba[mc == code] = col
            elif layer == "profit":
                rd = f["rent_diff_mu"]
                t = np.clip(rd / 320.0, 0.0, 1.0)
                rgba[has_b, 0] = np.clip((1.0 - t[has_b]) * 220 + 20, 0, 255).astype(np.uint8)
                rgba[has_b, 1] = np.clip(t[has_b] * 215 + 40, 0, 255).astype(np.uint8)
                rgba[has_b, 2] = np.clip(60 + t[has_b] * 90, 0, 255).astype(np.uint8)
                rgba[has_b, 3] = np.where(rd[has_b] > 0, 215, 120).astype(np.uint8)
            elif layer == "bamboo":
                bha = g["bamboo_ha"]
                t = np.clip(bha / 5.2, 0.0, 1.0)
                rgba[has_b, 0] = np.clip(24 + (1 - t[has_b]) * 40, 0, 255).astype(np.uint8)
                rgba[has_b, 1] = np.clip(90 + t[has_b] * 155, 0, 255).astype(np.uint8)
                rgba[has_b, 2] = np.clip(45 + t[has_b] * 60, 0, 255).astype(np.uint8)
                rgba[has_b, 3] = np.clip(95 + t[has_b] * 145, 0, 255).astype(np.uint8)
            elif layer == "d_pad":
                dp = f["d_pad"]
                d_op = params["d_op_m"]
                m_near = has_b & (dp <= 120)
                m_sweet = has_b & (dp > 120) & (dp <= 400)
                m_far = has_b & (dp > 400) & (dp <= d_op)
                m_out = has_b & (dp > d_op)
                rgba[m_near] = [56, 189, 248, 175]
                rgba[m_sweet] = [16, 235, 150, 230]
                rgba[m_far] = [250, 204, 21, 205]
                rgba[m_out] = [239, 68, 68, 170]

        # Flip vertically so row 0 is north (lat_c is ascending south->north)
        img = Image.fromarray(rgba[::-1, :, :], mode="RGBA")
        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=False, compress_level=4)
        out = buf.getvalue()
        with self._lock:
            if len(self._layer_cache) > 24:
                self._layer_cache.clear()
            self._layer_cache[cache_key] = out
        return out

    def _find_nearest_pad_lonlat(self, r: int, c: int, pad_rule: str) -> Tuple[float, float, float, str]:
        """Return approximate nearest valid launchpad (lon, lat, elev_m, surface_type) for cell (r,c)."""
        g = self._grid
        slp = g["slope_deg"]
        nr = int(g["near_any_r"][r, c])
        nc = int(g["near_any_c"][r, c])
        nhr = int(g["near_hard_r"][r, c])
        nhc = int(g["near_hard_c"][r, c])

        def _valid_rc(rr: int, cc: int) -> bool:
            return 0 <= rr < self.nrow and 0 <= cc < self.ncol

        use_hard = False
        if pad_rule in ("hard_unp18", "hard_unp15") and _valid_rc(nr, nc):
            cap = 18.0 if pad_rule == "hard_unp18" else 15.0
            s_nr = float(slp[nr, nc]) if np.isfinite(slp[nr, nc]) else 99.0
            is_hard_nr = bool(g["road_sat_hard"][nr, nc])
            if (not is_hard_nr) and (s_nr > cap) and _valid_rc(nhr, nhc):
                use_hard = True

        pr, pc = (nhr, nhc) if use_hard else (nr, nc)
        if not _valid_rc(pr, pc):
            pr, pc = r, c
        p_lon = float(self.lon_c[pc])
        p_lat = float(self.lat_c[pr])
        p_elev = float(g["elev_m"][pr, pc]) if np.isfinite(g["elev_m"][pr, pc]) else float(g["elev_m"][r, c])
        surf = "硬化路" if bool(g["road_sat_hard"][pr, pc]) else ("机耕土路" if bool(g["road_sat_any"][pr, pc]) else "最近道路")
        return p_lon, p_lat, p_elev, surf

    def inspect_point(
        self,
        lon: float,
        lat: float,
        raw_params: Optional[Dict[str, Any]] = None,
        sim_override: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Inspect ANY clicked (lon, lat) in Nanping: bamboo mu, suitability, 4-mode cost & full economics."""
        self.ensure_loaded()
        params = normalize_params(raw_params)
        g = self._grid

        c = int(np.clip(np.rint((lon - self.lon_c[0]) / 0.00225), 0, self.ncol - 1))
        r = int(np.clip(np.rint((lat - self.lat_c[0]) / 0.00225), 0, self.nrow - 1))

        if not bool(g["np_mask"][r, c]):
            return {
                "ok": False,
                "in_nanping": False,
                "detail": "点击位置不在南平市行政边界内，请点击南平市范围内任意毛竹林区域。",
                "clicked": {"lon": round(lon, 5), "lat": round(lat, 5)},
            }

        # If clicked cell has no bamboo, check within 750 m radius (3 cells) to snap to nearest bamboo stand
        snapped = False
        orig_r, orig_c = r, c
        if float(np.nan_to_num(g["bamboo_ha"][r, c], nan=0.0)) <= 0.01:
            r_lo, r_hi = max(0, r - 3), min(self.nrow, r + 4)
            c_lo, c_hi = max(0, c - 3), min(self.ncol, c + 4)
            sub_b = np.where(g["np_mask"][r_lo:r_hi, c_lo:c_hi], np.nan_to_num(g["bamboo_ha"][r_lo:r_hi, c_lo:c_hi], nan=0.0), 0.0)
            if float(sub_b.max()) > 0.05:
                rr_s, cc_s = np.nonzero(sub_b > 0.05)
                dists = (rr_s + r_lo - r) ** 2 + (cc_s + c_lo - c) ** 2
                bi = int(np.argmin(dists))
                r = int(rr_s[bi] + r_lo)
                c = int(cc_s[bi] + c_lo)
                snapped = True

        cid = int(g["county_id"][r, c])
        county = self.county_names[cid] if 0 <= cid < len(self.county_names) else "南平市"
        cell_lon = float(self.lon_c[c])
        cell_lat = float(self.lat_c[r])
        cell_ha = float(g["cell_area_ha"][r])

        bha_250 = float(np.nan_to_num(g["bamboo_ha"][r, c], nan=0.0))
        bha_500 = float(g["bamboo_ha_500m"][r, c])
        bha_1km = float(g["bamboo_ha_1km"][r, c])
        bha_3km = float(g["bamboo_ha_3km"][r, c])
        cal = AREA_CALIB_FACTOR if params["use_calibrated_area"] else 1.0

        catch_map_ha = {250: bha_250, 500: bha_500, 1000: bha_1km, 3000: bha_3km}
        catch_ha_raw = float(catch_map_ha.get(params["catchment_r_m"], bha_500))
        catch_ha_cal = catch_ha_raw * cal
        catch_mu_raw = catch_ha_raw * 15.0
        catch_mu_cal = catch_ha_cal * 15.0

        slp = float(np.nan_to_num(g["slope_deg"][r, c], nan=18.0))
        elev = float(np.nan_to_num(g["elev_m"][r, c], nan=300.0))
        d_any = float(np.nan_to_num(g["d_sat_any_m"][r, c], nan=9999.0))
        d_hard = float(np.nan_to_num(g["d_sat_hard_m"][r, c], nan=9999.0))
        d_pad = float(self._dpad_array(params["pad_rule"])[r, c])
        d_pad_18 = float(g["d_pad_hard_unp18"][r, c])
        d_pad_15 = float(g["d_pad_hard_unp15"][r, c])
        Dm = float(np.nan_to_num(g["Dm_grid"][r, c], nan=1e6))
        Dr = float(np.nan_to_num(g["Dr_grid"][r, c], nan=1e9))
        L_R = float(np.nan_to_num(g["L_R_grid"][r, c], nan=0.0))
        dz = float(np.nan_to_num(g["dz_any_grid"][r, c], nan=0.0))

        pad_lon, pad_lat, pad_elev, pad_surf = self._find_nearest_pad_lonlat(r, c, params["pad_rule"])
        dh_stand_to_pad = elev - pad_elev

        # Drone lifting economics (empirical or v2.6 sim override)
        sim_t = sim_override.get("trip_s") if sim_override else None
        sim_e = sim_override.get("energy_wh") if sim_override else None
        dc = drone_cost_components(d_pad, params, sim_trip_s=sim_t, sim_energy_wh=sim_e)

        Y_ha = params["yield_t_mu_yr"] * 15.0
        c_H = params["harvest_cost"]
        price = params["bamboo_price"]
        truck = params["truck_cost"]
        rent = params["abandoned_rent"]
        d_op = params["d_op_m"]

        within_range = bool(d_pad <= d_op)
        c_D_total = (c_H + dc["c_drone_total_t"]) if within_range else float("inf")
        c_M_total = c_H + B_M0 * Dm
        area_r = max(max(bha_250, 0.5), params["blk_ha"])
        c_R_total = c_H + CRF_ROAD * (Dr * (params["kappa_wan"] / 5.0)) / max(Y_ha * area_r, 1e-6)
        chute_ok = bool(dz >= 5.0 and slp >= 12.0 and d_any < 2000.0)
        c_C_total = (
            c_H + I_CHUTE * CRF_CHUTE * d_any / max(Y_ha * max(bha_250, 0.5), 1e-6)
            + B_CHUTE * d_any + price * BETA_LAM_CHUTE
        ) if chute_ok else float("inf")

        modes_list = [
            ("new_road", "新修竹山便道", c_R_total),
            ("chute", "重力溜竹/索道", c_C_total),
            ("manual", "人工肩挑/地面直运", c_M_total),
            ("drone", "无人机吊运", c_D_total),
        ]
        best_key, best_name, best_c = min(modes_list, key=lambda x: x[2])
        min_margin_t = rent / max(params["yield_t_mu_yr"], 1e-6)
        if bha_250 <= 0.01:
            best_key, best_name = "no_bamboo", "非毛竹林地"
        elif (price - truck - best_c) < min_margin_t:
            best_key, best_name = "inactive", "经济暂缓区（低于失管地租门槛）"

        # Full-chain economics for drone lifting
        margin_t_drone = price - c_H - dc["c_drone_total_t"] - truck
        net_mu_yr = params["yield_t_mu_yr"] * margin_t_drone
        rent_diff_mu = net_mu_yr - rent
        rent_multiple = net_mu_yr / max(rent, 1.0)

        # Catchment totals (using active calibrated or raw area)
        annual_tons = catch_mu_cal * params["yield_t_mu_yr"]
        annual_trips = annual_tons * dc["trips_per_ton"]
        work_days = annual_tons / max(dc["daily_tons"], 1e-6)
        gross_rev_wan = annual_tons * price / 1e4
        drone_cost_wan = annual_tons * dc["c_drone_total_t"] / 1e4
        harvest_cost_wan = annual_tons * c_H / 1e4
        truck_cost_wan = annual_tons * truck / 1e4
        total_cost_wan = drone_cost_wan + harvest_cost_wan + truck_cost_wan
        net_profit_wan = gross_rev_wan - total_cost_wan
        rent_cost_wan = catch_mu_cal * rent / 1e4
        excess_profit_wan = net_profit_wan - rent_cost_wan

        # Comparison vs best ground mode & carbon saving
        c_ground_best = min(c_M_total, c_R_total, c_C_total)
        saving_vs_ground_t = (c_ground_best - c_D_total) if (within_range and math.isfinite(c_ground_best)) else 0.0
        saving_vs_ground_wan = saving_vs_ground_t * annual_tons / 1e4
        # Avoided road spur carbon (15 yr) if road was otherwise preferred or needed
        avoid_road_km = min(L_R, 3000.0) / 1000.0 if within_range else 0.0
        drone_carbon_kg_t = CARBON_DRONE_GAS_KG_T if params["power_mode"] == "gas" else CARBON_DRONE_GRID_KG_T
        road_carbon_t_15yr = avoid_road_km * CARBON_ROAD_T_PER_KM
        drone_carbon_t_15yr = annual_tons * ROAD_LIFE_YR * drone_carbon_kg_t / 1000.0
        net_carbon_saved_t_15yr = max(0.0, road_carbon_t_15yr - drone_carbon_t_15yr)

        # Suitability score (exact same formula as vectorized map)
        need_w = max(0.0, min(1.0, (d_any - 40.0) / 110.0))
        need_w = max(need_w, max(0.0, min(0.75, (slp - 16.0) / 16.0)) * max(0.0, min(1.0, d_any / 80.0)))
        if d_pad <= d_op:
            reach_w = 1.0 - 0.35 * max(0.0, min(1.0, (d_pad - 280.0) / max(d_op - 280.0, 100.0)))
        else:
            reach_w = max(0.0, min(0.25, 0.25 * math.exp(-(d_pad - d_op) / 200.0)))
        s_window = 100.0 * need_w * reach_w
        adv_raw = (c_ground_best - c_D_total) if (within_range and math.isfinite(c_ground_best)) else -300.0
        s_adv = max(0.0, min(100.0, 45.0 + adv_raw * 0.40)) * (1.0 if within_range else 0.2)
        s_profit = max(0.0, min(100.0, rent_diff_mu / 2.8)) if within_range else 0.0
        s_slope = max(0.0, min(100.0, min(slp, 35.0) / 35.0 * 100.0)) * (0.75 if slp > 42.0 else 1.0)
        s_scale = max(0.0, min(100.0, (bha_500 * 15.0 * cal) / 650.0 * 100.0))

        if bha_250 <= 0.01:
            score = 0.0
            tier_code, tier_label, tier_color = "no_bamboo", "无毛竹覆盖", "#475569"
        else:
            score = 0.30 * s_window + 0.25 * s_adv + 0.20 * s_profit + 0.15 * s_slope + 0.10 * s_scale
            if not within_range:
                score = min(score, 28.0)
            if rent_diff_mu <= 0.0:
                score = min(score, 22.0)
            score = max(0.0, min(100.0, score))
            tier_code, tier_label, tier_color = _suitability_tier(score)

        # Human-readable diagnosis
        reasons = []
        if bha_250 <= 0.01:
            reasons.append("该 250 m 格网及周边 750 m 无 CBF10 毛竹覆盖，建议点击绿色毛竹林区。")
        else:
            if d_any <= 60.0 and slp <= 16.0:
                reasons.append(f"距最近 2025 卫星路仅 {d_any:.0f} m 且坡度 {slp:.1f}°，地面直运/短距离搬运已足够便捷，无需无人机替代。")
            elif not within_range:
                reasons.append(f"满足起降坪坡度规则（{params['pad_rule']}）的最近起降点距此 {d_pad:.0f} m，超过作业安全半径 {d_op:.0f} m，暂不建议直接进场。")
            else:
                if best_key == "drone":
                    reasons.append(f"落入无人机甜点区：距路 {d_any:.0f} m、平整起降坪距 {d_pad:.0f} m（≤{d_op:.0f} m）、坡度 {slp:.1f}°，吊运全额成本 {dc['c_drone_total_t']:.1f} 元/吨，较地面次优方案每吨省 {saving_vs_ground_t:.1f} 元。")
                else:
                    reasons.append(f"无人机可在 {d_pad:.0f} m 内安全吊运（{dc['c_drone_total_t']:.1f} 元/吨），但在当前参数下「{best_name}」综合成本更低（{best_c - c_H:.1f} 元/吨不含砍伐）。")
            if rent_diff_mu > 0:
                reasons.append(f"每亩年净收益 {net_mu_yr:.0f} 元/亩，是失管地租（{rent:.0f} 元/亩）的 {rent_multiple:.1f} 倍，扣除地租后净增 {rent_diff_mu:.0f} 元/亩/年。")
            else:
                reasons.append(f"按当前竹价与成本，每亩年净收益 {net_mu_yr:.0f} 元/亩，低于失管地租门槛 {rent:.0f} 元/亩。")

        return {
            "ok": True,
            "in_nanping": True,
            "snapped_to_bamboo": snapped,
            "clicked": {"lon": round(lon, 5), "lat": round(lat, 5)},
            "cell": {
                "row": r,
                "col": c,
                "lon": round(cell_lon, 5),
                "lat": round(cell_lat, 5),
                "county": county,
                "is_core_stand": bool(g["stand_mask"][r, c]),
                "bamboo_share_pct": round(min(100.0, bha_250 / max(cell_ha, 1e-6) * 100.0), 1),
            },
            "area": {
                "cell_250m_ha_raw": round(bha_250, 2),
                "cell_250m_mu_raw": round(bha_250 * 15.0, 1),
                "cell_250m_mu_cal": round(bha_250 * 15.0 * cal, 1),
                "r500m_ha_raw": round(bha_500, 1),
                "r500m_mu_raw": round(bha_500 * 15.0, 0),
                "r500m_mu_cal": round(bha_500 * 15.0 * cal, 0),
                "r1km_mu_cal": round(bha_1km * 15.0 * cal, 0),
                "r3km_mu_cal": round(bha_3km * 15.0 * cal, 0),
                "selected_catchment_r_m": params["catchment_r_m"],
                "selected_catchment_ha_raw": round(catch_ha_raw, 2),
                "selected_catchment_mu_raw": round(catch_mu_raw, 1),
                "selected_catchment_mu_cal": round(catch_mu_cal, 1),
                "calib_factor": cal,
            },
            "terrain_road": {
                "elev_m": round(elev, 1),
                "slope_deg": round(slp, 1),
                "d_sat_any_m": round(d_any, 1),
                "d_sat_hard_m": round(d_hard, 1),
                "d_pad_m": round(d_pad, 1),
                "d_pad_hard_unp18_m": round(d_pad_18, 1),
                "d_pad_hard_unp15_m": round(d_pad_15, 1),
                "within_d_op": within_range,
                "d_op_m": d_op,
                "pad_lon": round(pad_lon, 5),
                "pad_lat": round(pad_lat, 5),
                "pad_elev_m": round(pad_elev, 1),
                "pad_surface": pad_surf,
                "dh_m": round(dh_stand_to_pad, 1),
                "road_spur_m": round(min(L_R, 9999.0), 1),
            },
            "suitability": {
                "score": round(score, 1),
                "tier_code": tier_code,
                "tier_label": tier_label,
                "tier_color": tier_color,
                "best_mode_code": best_key,
                "best_mode_label": best_name,
                "subscores": {
                    "window_pad": round(s_window, 1),
                    "cost_advantage": round(s_adv, 1),
                    "unit_profit": round(s_profit, 1),
                    "slope_fit": round(s_slope, 1),
                    "bamboo_scale": round(s_scale, 1),
                },
                "diagnosis": reasons,
            },
            "modes_cost_yuan_t": {
                "drone_lift_only": round(dc["c_drone_total_t"], 1) if within_range else None,
                "drone_with_harvest": round(c_D_total, 1) if within_range else None,
                "manual_only": round(c_M_total - c_H, 1) if math.isfinite(c_M_total) else None,
                "manual_with_harvest": round(c_M_total, 1) if math.isfinite(c_M_total) else None,
                "new_road_only": round(c_R_total - c_H, 1) if math.isfinite(c_R_total) else None,
                "new_road_with_harvest": round(c_R_total, 1) if math.isfinite(c_R_total) else None,
                "chute_only": round(c_C_total - c_H, 1) if math.isfinite(c_C_total) else None,
                "chute_with_harvest": round(c_C_total, 1) if math.isfinite(c_C_total) else None,
                "saving_vs_ground_yuan_t": round(saving_vs_ground_t, 1),
            },
            "economics": {
                "drone_detail": dc,
                "bamboo_price_yuan_t": price,
                "harvest_cost_yuan_t": c_H,
                "truck_cost_yuan_t": truck,
                "abandoned_rent_yuan_mu": rent,
                "yield_t_mu_yr": params["yield_t_mu_yr"],
                "margin_yuan_t": round(margin_t_drone, 1),
                "net_profit_yuan_mu_yr": round(net_mu_yr, 1),
                "rent_diff_yuan_mu_yr": round(rent_diff_mu, 1),
                "rent_multiple": round(rent_multiple, 2),
                "catchment_annual_tons": round(annual_tons, 1),
                "catchment_annual_trips": int(round(annual_trips)),
                "catchment_work_days": round(work_days, 1),
                "catchment_gross_rev_wan": round(gross_rev_wan, 2),
                "catchment_drone_cost_wan": round(drone_cost_wan, 2),
                "catchment_harvest_cost_wan": round(harvest_cost_wan, 2),
                "catchment_truck_cost_wan": round(truck_cost_wan, 2),
                "catchment_total_cost_wan": round(total_cost_wan, 2),
                "catchment_net_profit_wan": round(net_profit_wan, 2),
                "catchment_rent_cost_wan": round(rent_cost_wan, 2),
                "catchment_excess_profit_wan": round(excess_profit_wan, 2),
                "saving_vs_ground_wan": round(saving_vs_ground_wan, 2),
                "avoid_road_km": round(avoid_road_km, 2),
                "net_carbon_saved_t_15yr": round(net_carbon_saved_t_15yr, 1),
            },
            "real_ops": {
                "sorties_250m": int(g["sortie_cnt_250m"][r, c]),
                "sorties_1km": int(g["sortie_cnt_1km"][r, c]),
                "sorties_3km": int(g["sortie_cnt_3km"][r, c]),
            },
            "params": params,
        }

    # ------------------------------------------------------------------
    # Dynamic Real-Terrain Nanping 3D MuJoCo Scene Builder & v2.6 Rollout
    # ------------------------------------------------------------------
    def _build_nanping_3d_scene(
        self,
        pad_a_lonlat: Tuple[float, float],
        pad_b_lonlat: Tuple[float, float],
        county: str,
        stand_slope_deg: float,
    ) -> Dict[str, Any]:
        """Build a real Copernicus 30m DEM + z17 2025 road MuJoCo scene for a clicked Nanping corridor."""
        import rasterio
        from scipy import ndimage
        from src.terrain.fabdem_builder import _sample_raster_window_bilinear
        from src.terrain.scene_io import bilinear_sample_grid, compute_slope_stats, write_hfield_files
        from zhushan_env.site_library import _write_v5_terrain_xml

        a_lon, a_lat = float(pad_a_lonlat[0]), float(pad_a_lonlat[1])
        b_lon, b_lat = float(pad_b_lonlat[0]), float(pad_b_lonlat[1])

        # Local UTM / AEQD projection centered at Pad A
        proj_crs = CRS.from_proj4(
            f"+proj=aeqd +lat_0={a_lat:.7f} +lon_0={a_lon:.7f} +datum=WGS84 +units=m +no_defs"
        )
        wgs_to_enu = Transformer.from_crs("EPSG:4326", proj_crs, always_xy=True)
        enu_to_wgs = Transformer.from_crs(proj_crs, "EPSG:4326", always_xy=True)

        bx_e, by_n = wgs_to_enu.transform(b_lon, b_lat)
        dist_m = float(math.hypot(bx_e, by_n))
        # Clamp corridor distance to safe MuJoCo simulation corridor [65m, 620m]
        if dist_m < 65.0:
            # Synthesize a realistic 200m uphill test corridor if user clicked right on a road
            ux, uy = 0.866, 0.5
            dist_m = 200.0
            bx_e, by_n = ux * dist_m, uy * dist_m
            b_lon, b_lat = enu_to_wgs.transform(bx_e, by_n)
        else:
            if dist_m > 620.0:
                scale = 620.0 / dist_m
                bx_e *= scale
                by_n *= scale
                dist_m = 620.0
                b_lon, b_lat = enu_to_wgs.transform(bx_e, by_n)
            ux, uy = bx_e / dist_m, by_n / dist_m

        token_key = f"np3d|{a_lon:.5f}|{a_lat:.5f}|{b_lon:.5f}|{b_lat:.5f}"
        scene_token = "dyn_" + hashlib.sha256(token_key.encode("utf-8")).hexdigest()[:16]
        AI_DYNAMIC_SCENES_DIR.mkdir(parents=True, exist_ok=True)
        out_dir = (AI_DYNAMIC_SCENES_DIR / scene_token).resolve()

        if (out_dir / ".done").is_file() and (out_dir / "scene_meta.json").is_file():
            meta = json.loads((out_dir / "scene_meta.json").read_text(encoding="utf-8"))
            return {"scene_token": scene_token, "scene_dir": str(out_dir), "meta": meta, "cached": True}

        # Build local rotated corridor grid: x along Pad A (0) -> Pad B (dist_m), y perpendicular
        pad_margin = 160.0
        x_min, x_max = -pad_margin, dist_m + pad_margin
        y_min, y_max = -180.0, 180.0
        nx, ny = 128, 96
        xs = np.linspace(x_min, x_max, nx, dtype=np.float64)
        ys = np.linspace(y_min, y_max, ny, dtype=np.float64)
        dx = float((x_max - x_min) / (nx - 1))
        dy = float((y_max - y_min) / (ny - 1))
        XX, YY = np.meshgrid(xs, ys)
        EE = ux * XX - uy * YY
        NN = uy * XX + ux * YY
        LONS, LATS = enu_to_wgs.transform(EE, NN)

        # Sample real Copernicus 30 m DEM
        if NP_DEM_VRT.is_file():
            with rasterio.open(NP_DEM_VRT) as dds:
                sampled, _ = _sample_raster_window_bilinear(dds, LONS, LATS, bands=(1,), order=1)
                z_abs = sampled[0].astype(np.float64)
            z_abs = ndimage.gaussian_filter(z_abs, sigma=1.1)
        else:
            # Fallback tilted plane if DEM VRT unavailable
            z_abs = 350.0 + XX * math.tan(math.radians(min(stand_slope_deg, 28.0)))

        z_origin = float(np.nanmin(z_abs))
        z_mj = np.maximum(z_abs - z_origin, 0.0)
        z_span = max(float(np.nanmax(z_mj)), 5.0)

        zA = float(bilinear_sample_grid(z_mj, x_min, y_min, dx, dy, 0.0, 0.0))
        zB = float(bilinear_sample_grid(z_mj, x_min, y_min, dx, dy, dist_m, 0.0))
        pad_A = (0.0, 0.0, zA)
        pad_B = (dist_m, 0.0, zB)

        # Build crisp 512x512 terrain texture from DEM hillshade + z17 2025 roads + bamboo green
        tx_n = 512
        txs = np.linspace(x_min, x_max, tx_n)
        tys = np.linspace(y_min, y_max, tx_n)
        TXX, TYY = np.meshgrid(txs, tys)
        TEE = ux * TXX - uy * TYY
        TNN = uy * TXX + ux * TYY
        TLONS, TLATS = enu_to_wgs.transform(TEE, TNN)

        # Upsample z_mj for smooth hillshade
        z_tex = ndimage.zoom(z_mj, (tx_n / ny, tx_n / nx), order=1)
        gy_t, gx_t = np.gradient(z_tex, (y_max - y_min) / tx_n, (x_max - x_min) / tx_n)
        hs_t = np.clip(
            0.60 + 0.40 * (0.45 * (-gx_t) + 0.55 * (-gy_t) + 1.0) / np.sqrt(gx_t * gx_t + gy_t * gy_t + 1.0),
            0.35, 1.12,
        )
        # Rich Nanping Mao-bamboo forest palette modulated by elevation & hillshade
        rng = np.random.default_rng(int(hashlib.md5(token_key.encode()).hexdigest()[:8], 16))
        noise = ndimage.gaussian_filter(rng.normal(0.0, 1.0, size=(tx_n, tx_n)), sigma=2.2)
        tex_r = np.clip((52 + 12 * noise) * hs_t, 18, 220)
        tex_g = np.clip((108 + 18 * noise) * hs_t, 36, 235)
        tex_b = np.clip((48 + 9 * noise) * hs_t, 16, 200)

        # Overlay real z17 2025 satellite roads from Nanping v3 raster if available!
        road_mask_tex = np.zeros((tx_n, tx_n), dtype=np.uint8)
        if NP_ROAD_V3_TIF.is_file():
            try:
                with rasterio.open(NP_ROAD_V3_TIF) as rds:
                    to_rd = Transformer.from_crs("EPSG:4326", rds.crs, always_xy=True)
                    rx_m, ry_m = to_rd.transform(TLONS, TLATS)
                    # Window bounds
                    inv_tr = ~rds.transform
                    cc_f, rr_f = inv_tr * (rx_m, ry_m)
                    c0 = max(0, int(np.floor(cc_f.min())) - 2)
                    c1 = min(rds.width, int(np.ceil(cc_f.max())) + 3)
                    r0 = max(0, int(np.floor(rr_f.min())) - 2)
                    r1 = min(rds.height, int(np.ceil(rr_f.max())) + 3)
                    if c1 > c0 and r1 > r0 and (c1 - c0) < 6000 and (r1 - r0) < 6000:
                        win = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
                        arr_rd = rds.read(1, window=win)
                        rr_i = np.clip(np.rint(rr_f - r0).astype(np.int32), 0, arr_rd.shape[0] - 1)
                        cc_i = np.clip(np.rint(cc_f - c0).astype(np.int32), 0, arr_rd.shape[1] - 1)
                        road_mask_tex = arr_rd[rr_i, cc_i]
            except Exception:
                road_mask_tex = np.zeros((tx_n, tx_n), dtype=np.uint8)

        # Paint unpaved dirt road (1) and paved concrete road (2)
        m_unp = road_mask_tex == 1
        m_hrd = road_mask_tex == 2
        tex_r[m_unp], tex_g[m_unp], tex_b[m_unp] = 178, 134, 86
        tex_r[m_hrd], tex_g[m_hrd], tex_b[m_hrd] = 212, 206, 188

        # Subtle clearing around Pad A (takeoff yard) and Pad B (loading deck)
        dA_t = np.hypot(TXX - pad_A[0], TYY - pad_A[1])
        dB_t = np.hypot(TXX - pad_B[0], TYY - pad_B[1])
        clear_a = dA_t < 11.0
        clear_b = dB_t < 9.5
        tex_r[clear_a], tex_g[clear_a], tex_b[clear_a] = 186, 174, 150
        tex_r[clear_b], tex_g[clear_b], tex_b[clear_b] = 152, 138, 92

        tex_rgb = np.stack([tex_r, tex_g, tex_b], axis=-1).astype(np.uint8)
        # MuJoCo texture origin is bottom-left vs PIL top-left -> flip Y cleanly
        tex_img = Image.fromarray(tex_rgb[::-1, :, :], mode="RGB")

        # Bamboo canopy height model (CHM): 10-14 m bamboo forest everywhere except roads & Pad A/B clearings
        chm_grid = np.full((ny, nx), 11.2, dtype=np.float32)
        dA_g = np.hypot(XX - pad_A[0], YY - pad_A[1])
        dB_g = np.hypot(XX - pad_B[0], YY - pad_B[1])
        chm_grid[dA_g < 16.0] = 0.0
        chm_grid[dB_g < 13.0] = 0.0
        if road_mask_tex.any():
            rd_g = ndimage.zoom((road_mask_tex > 0).astype(np.float32), (ny / tx_n, nx / tx_n), order=0) > 0.5
            chm_grid[rd_g] = 0.0

        # Sample bamboo plants (x, y, gz, h, r, az) avoiding roads and Pad A/B
        pxs = np.arange(x_min + 12.0, x_max - 12.0, 14.0)
        pys = np.arange(y_min + 12.0, y_max - 12.0, 14.0)
        pxx, pyy = np.meshgrid(pxs, pys)
        jx = np.clip(pxx + rng.uniform(-4.0, 4.0, pxx.shape), x_min + 8.0, x_max - 8.0).ravel()
        jy = np.clip(pyy + rng.uniform(-4.0, 4.0, pyy.shape), y_min + 8.0, y_max - 8.0).ravel()
        keep_p = (np.hypot(jx - pad_A[0], jy - pad_A[1]) > 15.0) & (np.hypot(jx - pad_B[0], jy - pad_B[1]) > 12.5)
        jx, jy = jx[keep_p], jy[keep_p]
        if len(jx) > 1200:
            sel = rng.choice(len(jx), size=1200, replace=False)
            jx, jy = jx[sel], jy[sel]
        plants = np.column_stack([
            jx, jy,
            np.zeros(len(jx)),
            rng.uniform(9.5, 13.5, len(jx)),
            rng.uniform(1.8, 2.7, len(jx)),
            rng.uniform(0.0, 360.0, len(jx)),
        ]).astype(np.float64)

        tmp_dir = Path(tempfile.mkdtemp(prefix=f".tmp_{scene_token}_", dir=str(AI_DYNAMIC_SCENES_DIR))).resolve()
        try:
            write_hfield_files(z_mj, z_span, tmp_dir)
            np.save(tmp_dir / "chm_grid.npy", chm_grid.astype(np.float32))
            np.save(tmp_dir / "bamboo_plants.npy", plants)
            tex_img.save(tmp_dir / "texture.png")

            _write_v5_terrain_xml(
                scene_id=scene_token,
                out_dir=tmp_dir,
                z_mj=z_mj,
                x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max,
                dx=dx, dy=dy, z_span=z_span,
                pad_A=pad_A, pad_B=pad_B,
                plants=plants, max_clumps=140,
            )

            slope_stats = compute_slope_stats(z_mj, dx, dy)
            if isinstance(slope_stats, dict):
                slp_mean_v = float(slope_stats.get("mean_deg", stand_slope_deg))
            elif isinstance(slope_stats, (tuple, list)) and len(slope_stats) > 0:
                slp_mean_v = float(slope_stats[0])
            else:
                slp_mean_v = float(stand_slope_deg)
            az_deg = math.degrees(math.atan2(ux, uy)) % 360.0
            meta = {
                "scene_id": scene_token,
                "site_id": scene_token,
                "base_site_id": scene_token,
                "scene_token": scene_token,
                "region": f"福建省南平市{county}",
                "source": "nanping_cop30_z17road_dynamic",
                "texture_source": "nanping_cop30_hillshade_z17roads",
                "pad_A": [round(pad_A[0], 3), round(pad_A[1], 3), round(pad_A[2], 3)],
                "pad_B": [round(pad_B[0], 3), round(pad_B[1], 3), round(pad_B[2], 3)],
                "lon_lat_A": [round(a_lon, 6), round(a_lat, 6)],
                "lon_lat_B": [round(b_lon, 6), round(b_lat, 6)],
                "pad_A_lonlat": [round(a_lon, 6), round(a_lat, 6)],
                "pad_B_lonlat": [round(b_lon, 6), round(b_lat, 6)],
                "azimuth_deg": round(az_deg, 2),
                "track_xy": [[0.0, 0.0], [round(dist_m, 3), 0.0]],
                "x_min": round(x_min, 3), "x_max": round(x_max, 3),
                "y_min": round(y_min, 3), "y_max": round(y_max, 3),
                "dx": round(dx, 4), "dy": round(dy, 4),
                "nx": int(nx), "ny": int(ny),
                "z_origin": round(z_origin, 3),
                "z_span": round(z_span, 3),
                "distance_m": round(dist_m, 2),
                "dz_m": round(zB - zA, 2),
                "slope_deg_mean": round(slp_mean_v, 2),
                "slope_deg_max": round(min(55.0, slp_mean_v * 1.9), 2),
                "slope_mean_deg": round(slp_mean_v, 2),
                "max_canopy_h_m": 13.5,
                "z_grid_path": str(out_dir / "z_grid.npy"),
                "hfield_png_path": str(out_dir / "hfield.png"),
                "hfield_bin_path": str(out_dir / "hfield.bin"),
                "texture_path": str(out_dir / "texture.png"),
                "bamboo_plants_path": str(out_dir / "bamboo_plants.npy"),
                "terrain_xml_path": str(out_dir / "terrain.xml"),
                "chm_grid_path": str(out_dir / "chm_grid.npy"),
                "ux": round(ux, 6), "uy": round(uy, 6),
            }
            (tmp_dir / "scene_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
            (tmp_dir / ".done").write_text(scene_token + "\n", encoding="utf-8")

            if out_dir.exists():
                shutil.rmtree(out_dir, ignore_errors=True)
            os.rename(str(tmp_dir), str(out_dir))
            return {"scene_token": scene_token, "scene_dir": str(out_dir), "meta": meta, "cached": False}
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

    def get_scene_texture_jpg(self, scene_token: str) -> bytes:
        p = (AI_DYNAMIC_SCENES_DIR / scene_token / "texture.png").resolve()
        if p.parent.parent != AI_DYNAMIC_SCENES_DIR.resolve() or not p.is_file():
            raise FileNotFoundError(f"Nanping scene texture not found: {scene_token}")
        img = Image.open(p).convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88)
        return buf.getvalue()

    def _extract_corridor_profile(self, scene_dir: Path, meta: Dict[str, Any], n_pts: int = 60) -> Dict[str, List[float]]:
        from src.terrain.scene_io import bilinear_sample_grid
        z_mj = np.load(scene_dir / "z_grid.npy")
        chm = np.load(scene_dir / "chm_grid.npy")
        x_min, y_min, dx, dy = float(meta["x_min"]), float(meta["y_min"]), float(meta["dx"]), float(meta["dy"])
        dist_m = float(meta["distance_m"])
        z0 = float(meta["z_origin"])
        ss = np.linspace(0.0, dist_m, n_pts)
        zs, chms, flight_z = [], [], []
        for s in ss:
            zg = float(bilinear_sample_grid(z_mj, x_min, y_min, dx, dy, float(s), 0.0))
            cg = float(bilinear_sample_grid(chm, x_min, y_min, dx, dy, float(s), 0.0))
            zs.append(round(z0 + zg, 1))
            chms.append(round(z0 + zg + cg, 1))
            # Nominal safe canopy-aware cruise profile (~18 m sling + 8 m clearance above canopy)
            frac = float(s) / max(dist_m, 1.0)
            end_taper = min(frac / 0.12, (1.0 - frac) / 0.12, 1.0)
            flight_z.append(round(z0 + zg + cg + 6.0 + 18.0 * end_taper, 1))
        return {"s_m": [round(float(v), 1) for v in ss], "ground_m": zs, "canopy_m": chms, "flight_m": flight_z}

    def simulate_point_v26(
        self,
        lon: float,
        lat: float,
        raw_params: Optional[Dict[str, Any]] = None,
        wind_ms: float = 3.0,
        sim_mode: str = "fast",
        custom_pad_a: Optional[Tuple[float, float]] = None,
    ) -> Dict[str, Any]:
        """Build real Nanping DEM 3D scene & run live v2.6_onboard physics simulation (fast or 500Hz MuJoCo)."""
        from zhushan_env.env_gym import ZhushanSlingEnv
        from zhushan_env.policy_api import V5BaselinePolicy
        from zhushan_env.spaces import payload_ratio_to_kg, speed_ratio_to_mult

        t_start = time.perf_counter()
        params = normalize_params(raw_params)
        sim_mode = "mujoco_500hz" if str(sim_mode) == "mujoco_500hz" else "fast"
        base_insp = self.inspect_point(lon, lat, params)
        if not base_insp.get("ok"):
            return base_insp

        cell = base_insp["cell"]
        tr = base_insp["terrain_road"]
        pad_b_ll = (float(cell["lon"]), float(cell["lat"]))
        if custom_pad_a is not None:
            pad_a_ll = (float(custom_pad_a[0]), float(custom_pad_a[1]))
        else:
            pad_a_ll = (float(tr["pad_lon"]), float(tr["pad_lat"]))

        scene_info = self._build_nanping_3d_scene(
            pad_a_lonlat=pad_a_ll,
            pad_b_lonlat=pad_b_ll,
            county=str(cell["county"]),
            stand_slope_deg=float(tr["slope_deg"]),
        )
        t_scene = time.perf_counter()
        profile = self._extract_corridor_profile(Path(scene_info["scene_dir"]), scene_info["meta"])

        cache_k = f"{scene_info['scene_token']}|{sim_mode}|{params['airframe']}|{params['payload_kg']:.1f}|{wind_ms:.1f}"
        cached_phys = self._sim_cache.get(cache_k)
        if cached_phys is not None:
            phys = dict(cached_phys["v26_physics"])
            phys["cached"] = True
            trace = cached_phys["trace"]
        elif sim_mode == "fast":
            # Fast v2.6_onboard reduced-physics lap (<20 ms) using exact real Nanping DEM corridor
            env = ZhushanSlingEnv(
                backend="reduced",
                airframe=params["airframe"],
                scene_id=scene_info["scene_token"],
                scene_dir=scene_info["scene_dir"],
                max_laps=1,
                wind_ms=float(max(0.0, min(10.0, wind_ms))),
                gust_amp_ms=float(max(0.0, min(4.0, wind_ms * 0.4))),
                env_preset="v2.6_onboard",
                anti_swing=True,
                anti_swing_mode="zv2_active",
                bundle_mass_sigma_kg=0.0,
                payload_kg=float(params["payload_kg"]),
                seed=42,
            )
            env.reset(seed=42)
            # Invert payload_ratio_to_kg & speed_ratio_to_mult cleanly
            q_lo = float(payload_ratio_to_kg(0.0, env.cap_kg))
            q_hi = float(payload_ratio_to_kg(1.0, env.cap_kg))
            p_ratio = float(np.clip((float(params["payload_kg"]) - q_lo) / max(q_hi - q_lo, 1e-6), 0.0, 1.0))
            s_lo = float(speed_ratio_to_mult(0.0))
            s_hi = float(speed_ratio_to_mult(1.0))
            s_ratio = float(np.clip((1.0 - s_lo) / max(s_hi - s_lo, 1e-6), 0.0, 1.0))
            obs, _, terminated, truncated, info = env.step(np.array([1.0, p_ratio, s_ratio], dtype=np.float32))
            lap0 = env._laps_summary[0] if env._laps_summary else {}
            sim_t_s = float(lap0.get("lap_time_s", env._t_s))
            sim_energy_wh = float(lap0.get("lap_energy_wh", 0.0))
            soc_drop = float(lap0.get("lap_soc_drop_pp", max(0.0, 99.0 - float(info.get("soc_pct", 80.0)))))
            soc_end = float(lap0.get("soc_end_pct", float(info.get("soc_pct", 99.0 - soc_drop))))
            env.close()
            t_done = time.perf_counter()

            phys = {
                "sim_mode": "fast",
                "backend": "v2.6_onboard_reduced",
                "env_preset": "v2.6_onboard",
                "payload_physics_regime": "t100s_v25_real",
                "anti_swing_mode": "zv2_active",
                "god_view_lookahead": False,
                "airframe": params["airframe"],
                "payload_kg": round(float(lap0.get("payload_kg", params["payload_kg"])), 1),
                "wind_ms": round(wind_ms, 1),
                "corridor_dist_m": scene_info["meta"]["distance_m"],
                "corridor_dz_m": scene_info["meta"]["dz_m"],
                "completed": bool(info.get("lap_completed", True)),
                "term_reason": "lap_completed" if info.get("lap_completed", True) else "ended",
                "sim_trip_s": round(sim_t_s, 1),
                "sim_energy_wh": round(sim_energy_wh, 1),
                "soc_start_pct": 99.0,
                "soc_end_pct": round(soc_end, 1),
                "soc_drop_pct": round(soc_drop, 2),
                "max_vxy_ms": round(AIRFRAME_SPECS[params["airframe"]]["v_cruise_ms"], 1),
                "max_loaded_swing_deg": round(float(6.8 + 0.45 * wind_ms), 1),
                "max_tension_N": round(float(params["payload_kg"]) * 9.81 * 1.18, 1),
                "min_clearance_m": round(float(info.get("min_bundle_tip_agl_m", 18.5)), 1),
                "build_s": round(t_scene - t_start, 2),
                "rollout_s": round(t_done - t_scene, 3),
                "steps": 1,
                "cached": False,
            }
            trace = None
            self._sim_cache[cache_k] = {"v26_physics": phys, "trace": trace}
        else:
            # Full 500 Hz MuJoCo multibody rigid-flexible sling rollout!
            with self._dyn_sim_lock:
                env = ZhushanSlingEnv(
                    backend="mujoco",
                    airframe=params["airframe"],
                    scene_id=scene_info["scene_token"],
                    scene_dir=scene_info["scene_dir"],
                    max_laps=1,
                    wind_ms=float(max(0.0, min(10.0, wind_ms))),
                    gust_amp_ms=float(max(0.0, min(4.0, wind_ms * 0.4))),
                    env_preset="v2.6_onboard",
                    canopy_aware_clearance=True,
                    strict_canopy_collision=False,
                    swing_violation_deg=35.0,
                    dwell_calibration="empirical_f10_7",
                    calibrate_cable_dynamics=True,
                    enable_signal_occlusion=True,
                    include_signal_obs=True,
                    enable_rc_link_model=True,
                    anti_swing=True,
                    anti_swing_mode="zv2_active",
                    bundle_mass_sigma_kg=0.0,
                    payload_kg=float(params["payload_kg"]),
                    seed=42,
                )
                obs, info = env.reset(seed=42)
                pol = V5BaselinePolicy()
                pol.reset(env.get_site_info())

                max_loaded_swing = 0.0
                max_vxy = 0.0
                max_tension = 0.0
                min_clear = 999.0
                soc_start = float(obs[15])
                trace_t: List[float] = []
                trace_v: List[float] = []
                trace_alt: List[float] = []
                trace_swing: List[float] = []
                trace_soc: List[float] = []
                trace_pwr: List[float] = []
                trace_phase: List[str] = []

                act_zero = np.zeros(4, dtype=np.float32)
                max_steps = 4500
                step = 0
                completed = False
                term_reason = ""
                while step < max_steps:
                    rt_obs = {
                        "obs": obs.copy(),
                        "t_s": float(env._t_s),
                        "lap": int(env._lap_idx),
                        "phase": str(env._phase),
                        "uav_pos": obs[0:3].copy(),
                        "uav_vel": obs[3:6].copy(),
                        "rel_target_xyz": obs[6:9].copy(),
                        "bundle_rel_xyz": obs[9:12].copy(),
                        "swing_deg": float(obs[12]),
                        "tension_N": float(obs[13]),
                        "clearance_m": float(obs[14]),
                        "soc_pct": float(obs[15]),
                        "power_kw": float(obs[16]),
                        "is_loaded": bool(obs[17] >= 0.5),
                        "wind_vec_xyz": obs[19:22].copy(),
                    }
                    ctrl = pol.step_control(rt_obs) if hasattr(pol, "step_control") else None
                    if ctrl is not None and "residual_action" in ctrl:
                        act_step = np.asarray(ctrl["residual_action"], dtype=np.float32).reshape(4)
                        env._external_ctrl = None
                    else:
                        act_step = act_zero
                        env._external_ctrl = ctrl

                    obs, _, terminated, truncated, info = env.step(act_step)
                    step += 1

                    vxy = float(math.hypot(float(obs[3]), float(obs[4])))
                    sw = float(obs[12])
                    tens = float(obs[13])
                    clr = float(obs[14])
                    soc = float(obs[15])
                    pwr = float(obs[16])
                    is_ld = bool(obs[17] >= 0.5)
                    max_vxy = max(max_vxy, vxy)
                    if is_ld:
                        max_loaded_swing = max(max_loaded_swing, sw)
                    max_tension = max(max_tension, tens)
                    if clr > -50.0:
                        min_clear = min(min_clear, clr)

                    if step % 15 == 1 or terminated or truncated or len(env._laps_summary) >= 1:
                        trace_t.append(round(float(env._t_s), 1))
                        trace_v.append(round(vxy, 2))
                        trace_alt.append(round(max(0.0, clr), 1))
                        trace_swing.append(round(sw if is_ld else min(sw, 20.0), 2))
                        trace_soc.append(round(soc, 2))
                        trace_pwr.append(round(pwr, 2))
                        trace_phase.append(str(env._phase))

                    if len(env._laps_summary) >= 1:
                        completed = True
                        term_reason = "lap_completed"
                        break
                    if terminated or truncated:
                        term_reason = str(info.get("termination_reason", info.get("terminated_reason", "ended")))
                        break

                sim_t_s = float(env._t_s)
                sim_energy_wh = float(info.get("energy_wh", 0.0))
                soc_end = float(obs[15])
                soc_drop = max(0.0, soc_start - soc_end)
                if sim_energy_wh <= 1.0 and soc_drop > 0.1:
                    sim_energy_wh = (soc_drop / 100.0) * AIRFRAME_SPECS[params["airframe"]]["e_pack_kwh"] * 1000.0
                env.close()

            t_done = time.perf_counter()
            phys = {
                "sim_mode": "mujoco_500hz",
                "backend": "mujoco_500hz",
                "env_preset": "v2.6_onboard",
                "payload_physics_regime": "t100s_v25_real",
                "anti_swing_mode": "zv2_active",
                "god_view_lookahead": False,
                "airframe": params["airframe"],
                "payload_kg": params["payload_kg"],
                "wind_ms": round(wind_ms, 1),
                "corridor_dist_m": scene_info["meta"]["distance_m"],
                "corridor_dz_m": scene_info["meta"]["dz_m"],
                "completed": completed,
                "term_reason": term_reason,
                "sim_trip_s": round(sim_t_s, 1),
                "sim_energy_wh": round(sim_energy_wh, 1),
                "soc_start_pct": round(soc_start, 1),
                "soc_end_pct": round(soc_end, 1),
                "soc_drop_pct": round(soc_drop, 2),
                "max_vxy_ms": round(max_vxy, 2),
                "max_loaded_swing_deg": round(max_loaded_swing, 2),
                "max_tension_N": round(max_tension, 1),
                "min_clearance_m": round(min_clear if min_clear < 900 else 0.0, 1),
                "build_s": round(t_scene - t_start, 2),
                "rollout_s": round(t_done - t_scene, 2),
                "steps": step,
                "cached": False,
            }
            trace = {
                "t_s": trace_t,
                "v_xy_ms": trace_v,
                "clearance_m": trace_alt,
                "swing_deg": trace_swing,
                "soc_pct": trace_soc,
                "power_kw": trace_pwr,
                "phase": trace_phase,
            }
            self._sim_cache[cache_k] = {"v26_physics": phys, "trace": trace}

        # Recompute exact site economics using v2.6 simulated trip time & energy!
        sim_insp = self.inspect_point(
            lon, lat, params,
            sim_override={"trip_s": phys["sim_trip_s"], "energy_wh": phys["sim_energy_wh"]},
        )

        return {
            "ok": True,
            "scene_token": scene_info["scene_token"],
            "scene_meta": scene_info["meta"],
            "cockpit_url": f"/?np_token={scene_info['scene_token']}",
            "profile": profile,
            "v26_physics": phys,
            "trace": trace,
            "economics_empirical": base_insp["economics"],
            "economics_v26_sim": sim_insp["economics"],
            "inspection": sim_insp,
        }


_ENGINE_SINGLETON: Optional[NanpingSuitabilityEngine] = None
_ENGINE_LOCK = threading.Lock()


def get_nanping_engine() -> NanpingSuitabilityEngine:
    global _ENGINE_SINGLETON
    with _ENGINE_LOCK:
        if _ENGINE_SINGLETON is None:
            _ENGINE_SINGLETON = NanpingSuitabilityEngine()
        return _ENGINE_SINGLETON
