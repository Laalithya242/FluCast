"""FluCast: Runner for Phase 3 Stationarity, Autocorrelation & Regional Relationships.

Executes:
1. Unit root testing (ADF & KPSS) across all 11 jurisdictions
2. Differencing variance optimization
3. ACF & PACF extraction and Box-Jenkins order identification
4. Cross-regional correlation matrix and heatmap
5. Lead-lag cross-correlation function (CCF) analysis
6. Export of diagnostic figures 8 through 11 and summary CSV reports
"""

import os
from pathlib import Path
import pandas as pd
import numpy as np

# Ensure clean cache path
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib_cache"

from src.time_series_stats import (
    apply_differencing,
    evaluate_stationarity_suite,
    run_adf_test,
    run_kpss_test,
)
from src.cross_correlation import (
    analyze_all_lead_lags_vs_benchmark,
    build_regional_pivot_table,
    compute_cross_region_correlation,
    compute_lead_lag_ccf,
)
from src.visualization import (
    plot_acf_pacf_grid,
    plot_differencing_comparison,
    plot_lead_lag_ccf_curves,
    plot_regional_correlation_heatmap,
)


def run_phase_3_analysis():
    print("=" * 80)
    print("FluCast Phase 3: Stationarity, Autocorrelation & Regional Relationships")
    print("=" * 80)

    # 1. Load validated cleaned dataset
    data_path = "data/processed/ilinet_cleaned.csv"
    print(f"\n[Step 1/6] Loading validated dataset from {data_path}...")
    df = pd.read_csv(data_path)

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = Path("reports/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 2. Comprehensive Stationarity Suite (ADF Tests)
    print("\n[Step 2/6] Running Augmented Dickey-Fuller (ADF) suite across all 11 jurisdictions...")
    adf_results = evaluate_stationarity_suite(df, target_col="weighted_ili", seasonal_period=52)
    adf_csv_path = reports_dir / "adf_test_results.csv"
    adf_results.to_csv(adf_csv_path, index=False)
    print(f"Saved ADF test results to {adf_csv_path}")

    # Display National summary
    nat_adf = adf_results[adf_results["region_code"] == "nat"]
    print("\nUS National Stationarity Diagnostics:")
    print(nat_adf[["transformation", "d", "D", "variance", "adf_statistic", "p_value", "decision"]].to_string(index=False))

    # 3. Differencing Series for National
    print("\n[Step 3/6] Generating differencing transformations and diagnostics...")
    sub_nat = df[df["region_code"] == "nat"].sort_values("week_end")
    raw_series = sub_nat.set_index(pd.to_datetime(sub_nat["week_end"]))["weighted_ili"]

    diff1 = apply_differencing(raw_series, d=1, D=0)
    diff_seas = apply_differencing(raw_series, d=0, D=1, s=52)
    diff_both = apply_differencing(raw_series, d=1, D=1, s=52)

    f8 = fig_dir / "fig8_stationarity_differencing.png"
    plot_differencing_comparison(raw_series, diff1, diff_seas, diff_both, save_path=str(f8))
    print(f"  -> Generated: {f8}")

    # 4. ACF & PACF Diagnostics
    print("\n[Step 4/6] Computing Autocorrelation (ACF) & Partial Autocorrelation (PACF)...")
    f9 = fig_dir / "fig9_acf_pacf_diagnostics.png"
    plot_acf_pacf_grid(raw_series, diff_both, max_lags=60, save_path=str(f9))
    print(f"  -> Generated: {f9}")

    # 5. Cross-Region Correlation Matrix
    print("\n[Step 5/6] Analyzing cross-regional correlation and transmission synchrony...")
    pivot_df = build_regional_pivot_table(df, target_col="weighted_ili")
    corr_matrix = compute_cross_region_correlation(pivot_df)
    corr_csv_path = reports_dir / "regional_cross_correlation.csv"
    corr_matrix.to_csv(corr_csv_path)
    print(f"Saved correlation matrix to {corr_csv_path}")

    f10 = fig_dir / "fig10_regional_correlation_heatmap.png"
    plot_regional_correlation_heatmap(corr_matrix, save_path=str(f10))
    print(f"  -> Generated: {f10}")

    # 6. Lead-Lag Cross-Correlation (CCF) Analysis
    print("\n[Step 6/6] Quantifying regional lead-lag offsets...")
    lead_lag_summary = analyze_all_lead_lags_vs_benchmark(pivot_df, benchmark_col="nat", max_lag=8)
    lead_lag_csv_path = reports_dir / "lead_lag_summary.csv"
    lead_lag_summary.to_csv(lead_lag_csv_path, index=False)
    print(f"Saved lead-lag summary to {lead_lag_csv_path}")
    print("\nRegional Lead-Lag Offsets Relative to US National Benchmark:")
    print(lead_lag_summary.to_string(index=False))

    # Compute key regional pairwise CCF curves for visualization
    pairwise_ccfs = {
        "HHS 4 (Atlanta) vs HHS 1 (Boston)": compute_lead_lag_ccf(pivot_df["hhs4"], pivot_df["hhs1"], max_lag=6),
        "HHS 6 (Dallas) vs HHS 1 (Boston)": compute_lead_lag_ccf(pivot_df["hhs6"], pivot_df["hhs1"], max_lag=6),
        "HHS 4 (Atlanta) vs US National": compute_lead_lag_ccf(pivot_df["hhs4"], pivot_df["nat"], max_lag=6),
        "HHS 9 (San Francisco) vs US National": compute_lead_lag_ccf(pivot_df["hhs9"], pivot_df["nat"], max_lag=6),
    }
    f11 = fig_dir / "fig11_lead_lag_cross_correlation.png"
    plot_lead_lag_ccf_curves(pairwise_ccfs, save_path=str(f11))
    print(f"  -> Generated: {f11}")

    print("\n" + "=" * 80)
    print("Phase 3 Analysis Completed Successfully.")
    print("=" * 80)


if __name__ == "__main__":
    run_phase_3_analysis()
