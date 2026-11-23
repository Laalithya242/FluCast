"""FluCast: Runner for Phase 2 Exploratory Data Analysis & STL Decomposition.

Executes:
1. Descriptive statistical profiling of all surveillance indicators
2. Generation and export of Figures 1 through 7 to reports/figures/
3. Season-by-season peak magnitude and timing table
4. STL decomposition with variance explained breakdown
"""

import json
from pathlib import Path
import pandas as pd

from src.decomposition import (
    calculate_variance_explained,
    compute_descriptive_statistics,
    compute_season_peak_metrics,
    extract_region_series,
    perform_stl_decomposition,
)
from src.visualization import (
    plot_all_regions_grid,
    plot_mmwr_week_distribution,
    plot_national_ili_trajectory,
    plot_season_peak_comparison,
    plot_seasonal_overlay,
    plot_selected_regions_comparison,
    plot_stl_decomposition,
)


def run_phase_2_eda():
    print("=" * 80)
    print("FluCast Phase 2: Exploratory Data Analysis & Time-Series Decomposition")
    print("=" * 80)

    # 1. Load validated cleaned dataset
    data_path = "data/processed/ilinet_cleaned.csv"
    print(f"\n[Step 1/5] Loading validated dataset from {data_path}...")
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df):,} records across {df['region_code'].nunique()} jurisdictions.")

    # 2. Descriptive statistics
    print("\n[Step 2/5] Computing descriptive statistics for surveillance metrics...")
    stats_df = compute_descriptive_statistics(df)
    print(stats_df[["count", "mean", "std", "median", "iqr", "min", "max", "skewness"]].to_string())

    # Save descriptive statistics table
    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    stats_df.to_csv(reports_dir / "descriptive_statistics.csv")
    print(f"Saved descriptive statistics to {reports_dir / 'descriptive_statistics.csv'}")

    # 3. Seasonal Peak & Timing Analysis (National)
    print("\n[Step 3/5] Analyzing season-by-season peaks and timing...")
    peaks_df = compute_season_peak_metrics(df, region_code="nat")
    print(peaks_df[["season", "peak_weighted_ili", "peak_mmwr_week", "peak_date", "severity_category"]].to_string(index=False))
    peaks_df.to_csv(reports_dir / "season_peaks_national.csv", index=False)

    # 4. STL Decomposition on National Series
    print("\n[Step 4/5] Performing STL Decomposition on US National series (period=52)...")
    nat_series = extract_region_series(df, region_code="nat")
    stl_result = perform_stl_decomposition(nat_series, period=52, seasonal=13, robust=True)
    variance_info = calculate_variance_explained(stl_result)
    print("STL Variance Decomposition:")
    print(f"  - Observed Variance: {variance_info['var_observed']}")
    print(f"  - Trend Component:    {variance_info['pct_trend']}%")
    print(f"  - Seasonal Component: {variance_info['pct_seasonal']}%")
    print(f"  - Residual Component: {variance_info['pct_residual']}%")

    with open(reports_dir / "stl_variance_national.json", "w", encoding="utf-8") as f:
        json.dump(variance_info, f, indent=2)

    # 5. Generate and save publication figures
    print("\n[Step 5/5] Generating publication-grade figures in reports/figures/...")
    fig_dir = Path("reports/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    f1 = fig_dir / "fig1_national_ili_trajectory.png"
    plot_national_ili_trajectory(df, save_path=str(f1))
    print(f"  -> Generated: {f1}")

    f2 = fig_dir / "fig2_regional_grid.png"
    plot_all_regions_grid(df, save_path=str(f2))
    print(f"  -> Generated: {f2}")

    f3 = fig_dir / "fig3_regional_comparison_selected.png"
    plot_selected_regions_comparison(df, save_path=str(f3))
    print(f"  -> Generated: {f3}")

    f4 = fig_dir / "fig4_seasonal_overlay_national.png"
    plot_seasonal_overlay(df, region_code="nat", save_path=str(f4))
    print(f"  -> Generated: {f4}")

    f5 = fig_dir / "fig5_mmwr_week_distribution.png"
    plot_mmwr_week_distribution(df, region_code="nat", save_path=str(f5))
    print(f"  -> Generated: {f5}")

    f6 = fig_dir / "fig6_season_peak_comparison.png"
    plot_season_peak_comparison(peaks_df, save_path=str(f6))
    print(f"  -> Generated: {f6}")

    f7 = fig_dir / "fig7_stl_decomposition_national.png"
    plot_stl_decomposition(stl_result, variance_info, title="US National % Weighted ILI", save_path=str(f7))
    print(f"  -> Generated: {f7}")

    print("\n" + "=" * 80)
    print("Phase 2 Analysis Completed Successfully.")
    print("=" * 80)


if __name__ == "__main__":
    run_phase_2_eda()
