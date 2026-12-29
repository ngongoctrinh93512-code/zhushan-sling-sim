"""Zhushan v2.1 trajectory utils, parallel batch eval, acceptance gates, and plots."""

from .acceptance_gate import (
    compute_controlled_slope_direction_stats,
    evaluate_acceptance,
)
from .batch_runner import (
    compute_full_v2_gate4_stats,
    load_table4_econ_params,
    load_zhushan_v2_tracks,
    run_exp1_empirical_validation,
    run_exp2_envelope_ablation,
    run_exp3_econ_vstar,
    run_parallel_sims,
    select_representative_routes,
    summarize_exp2_envelope,
)
from .dataset_extractor import (
    assign_bins,
    build_benchmark_100_routes,
    extract_pingshan_routes,
    haversine_m,
    sample_dem_profiles,
    verify_tracks_from_sqlite,
)
from .kml_track_utils import (
    compute_cte_metrics,
    project_kml_to_enu,
)
from .report_plots import (
    generate_all_figures,
    plot_fig1_v2_track_and_duration,
    plot_fig2_v2_battery_and_slope_direction,
    plot_fig3_antiswing_timeseries,
    plot_fig4_slope_wind_envelope_and_vstar,
)

__all__ = [
    "assign_bins",
    "build_benchmark_100_routes",
    "compute_controlled_slope_direction_stats",
    "compute_cte_metrics",
    "compute_full_v2_gate4_stats",
    "evaluate_acceptance",
    "extract_pingshan_routes",
    "generate_all_figures",
    "haversine_m",
    "load_table4_econ_params",
    "load_zhushan_v2_tracks",
    "plot_fig1_v2_track_and_duration",
    "plot_fig2_v2_battery_and_slope_direction",
    "plot_fig3_antiswing_timeseries",
    "plot_fig4_slope_wind_envelope_and_vstar",
    "project_kml_to_enu",
    "run_exp1_empirical_validation",
    "run_exp2_envelope_ablation",
    "run_exp3_econ_vstar",
    "run_parallel_sims",
    "sample_dem_profiles",
    "select_representative_routes",
    "summarize_exp2_envelope",
    "verify_tracks_from_sqlite",
]
