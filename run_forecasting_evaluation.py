"""FluCast: Runner for Phase 4 Statistical Forecasting Models & Chronological Evaluation.

Executes:
1. Chronological train/test evaluation (Train: 2010–2023, Test: 2023–2024, H=52 weeks)
2. Evaluation of Baselines (Naive, Seasonal Naive), Holt-Winters, and SARIMA candidate grid
3. Multi-regional evaluation across all 11 surveillance jurisdictions
4. Residual diagnostics (Ljung-Box white-noise test, bias, normality)
5. COVID-19 training sensitivity comparison (Full History vs Kalman-masked)
6. Export of Figures 12 through 15 and summary CSV reports
"""

import json
import os
from pathlib import Path
import pandas as pd
import numpy as np

os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib_cache"

from src.models import (
    evaluate_candidate_models_on_series,
    evaluate_models_across_all_regions,
    fit_predict_sarima,
    fit_predict_xgboost,
    tune_xgboost_hyperparameters,
    XGB_FEATURE_COLS,
)
from src.evaluation import (
    calculate_metrics,
    chronological_train_test_split,
    compute_residual_diagnostics,
)
from src.visualization import (
    plot_covid_sensitivity_forecast,
    plot_forecast_comparison,
    plot_regional_forecast_grid,
    plot_residual_diagnostics,
    plot_xgboost_vs_classical_comparison,
)


def run_phase_4_forecasting():
    print("=" * 80)
    print("FluCast Phase 4: Statistical & Advanced Forecasting Models Evaluation")
    print("=" * 80)

    data_path = "data/processed/ilinet_cleaned.csv"
    print(f"\n[Step 1/6] Loading validated dataset from {data_path}...")
    df = pd.read_csv(data_path)

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = Path("reports/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. National Evaluation
    print("\n[Step 2/6] Evaluating candidate forecasting models on US National series...")
    print("Chronological Setup: Train = 2010-10-09 to 2023-09-30 | Test = 2023-10-07 to 2024-09-28 (H=52 wks)")

    sub_nat = df[df["region_code"] == "nat"].sort_values("week_end")
    nat_series = sub_nat.set_index(pd.to_datetime(sub_nat["week_end"]))["weighted_ili"].asfreq("W-SAT")
    covid_mask = sub_nat.set_index(pd.to_datetime(sub_nat["week_end"]))["is_covid_anomaly"]

    train_nat, test_nat = chronological_train_test_split(nat_series, split_date="2023-09-30", test_end="2024-09-28")

    # Hyperparameter tuning for XGBoost on chronological validation split (2022-2023 season)
    print("\n--- Tuning XGBoost Hyperparameters via Chronological Validation (2022-2023 season) ---")
    best_xgb_params, xgb_tuning_df = tune_xgboost_hyperparameters(train_nat, val_horizon=52)
    xgb_params_path = reports_dir / "xgboost_best_params.json"
    with open(xgb_params_path, "w", encoding="utf-8") as f:
        json.dump(best_xgb_params, f, indent=2)
    xgb_tuning_csv = reports_dir / "xgboost_tuning_results.csv"
    xgb_tuning_df.to_csv(xgb_tuning_csv, index=False)
    print(f"  -> Saved best XGBoost hyperparameters to {xgb_params_path}: {best_xgb_params}")
    print(f"  -> Saved hyperparameter tuning results (72 combinations) to {xgb_tuning_csv}")

    # Evaluate all candidate models (now including XGBoost) on test set
    nat_eval_df, nat_preds, test_series = evaluate_candidate_models_on_series(
        nat_series,
        split_date="2023-09-30",
        test_end="2024-09-28",
        covid_mask=covid_mask,
    )
    nat_csv_path = reports_dir / "model_comparison_national.csv"
    nat_eval_df.to_csv(nat_csv_path, index=False)
    print(f"Saved National model comparison to {nat_csv_path}")
    print("\nUS National Out-of-Sample Scoreboard (H=52 weeks):")
    print(nat_eval_df.to_string(index=False))

    # Save dedicated XGBoost forecast CSV
    xgb_pred_series = nat_preds["XGBoost"]
    xgb_forecast_df = pd.DataFrame({
        "week_end": test_series.index.strftime("%Y-%m-%d"),
        "actual": test_series.values,
        "forecast_xgboost": xgb_pred_series.values,
        "residual": test_series.values - xgb_pred_series.values,
        "abs_error": np.abs(test_series.values - xgb_pred_series.values),
    })
    xgb_fc_path = reports_dir / "xgboost_forecast_national.csv"
    xgb_forecast_df.to_csv(xgb_fc_path, index=False)
    print(f"Saved XGBoost 52-week national forecast to {xgb_fc_path}")

    # Train XGBoost on train_nat to extract feature importances
    _, xgb_model = fit_predict_xgboost(train_nat, horizon=len(test_series), params=best_xgb_params)
    feat_importances = pd.Series(xgb_model.feature_importances_, index=XGB_FEATURE_COLS, name="importance").sort_values(ascending=False)
    feat_imp_path = reports_dir / "xgboost_feature_importances.csv"
    feat_importances.to_csv(feat_imp_path, header=True)
    print(f"Saved XGBoost feature importances to {feat_imp_path}")

    # Figure 12: National Forecast Comparison (All Models including XGBoost)
    f12 = fig_dir / "fig12_forecast_comparison_national.png"
    plot_forecast_comparison(test_series, nat_preds, title="US National Out-of-Sample Forecast (2023–2024)", save_path=str(f12))
    print(f"  -> Generated: {f12}")

    # Figure 20: Dedicated XGBoost vs Classical Comparison & Feature Importance
    f20 = fig_dir / "fig20_xgboost_vs_classical.png"
    plot_xgboost_vs_classical_comparison(test_series, nat_preds, feature_importances=feat_importances, save_path=str(f20))
    print(f"  -> Generated: {f20}")

    # 2. Multi-Region Evaluation
    print("\n[Step 3/6] Evaluating model suite across all 11 jurisdictions...")
    regional_eval_df, all_regional_preds = evaluate_models_across_all_regions(
        df,
        split_date="2023-09-30",
        test_end="2024-09-28",
    )
    regional_csv_path = reports_dir / "model_comparison_all_regions.csv"
    regional_eval_df.to_csv(regional_csv_path, index=False)
    print(f"Saved all-regions comparison to {regional_csv_path}")

    # Determine best model per region
    best_per_region = regional_eval_df.sort_values(["region_code", "rmse"]).groupby("region_code").first().reset_index()
    print("\nBest Performing Model by Jurisdiction:")
    print(best_per_region[["region_code", "model", "mae", "rmse", "rel_mae_pct"]].to_string(index=False))

    # Figure 13: Regional Forecast Grid
    f13 = fig_dir / "fig13_sarima_vs_holtwinters_regional.png"
    plot_regional_forecast_grid(df, all_regional_preds, selected_regions=["nat", "hhs1", "hhs4", "hhs6"], save_path=str(f13))
    print(f"  -> Generated: {f13}")

    # 3. Residual Diagnostics on Top Models
    print("\n[Step 4/6] Conducting residual diagnostics across top models (Holt-Winters, SARIMA, XGBoost)...")
    hw_preds = nat_preds["Holt_Winters"]
    res_diag = compute_residual_diagnostics(test_series, hw_preds, lags=10)

    sar_preds = nat_preds["SARIMA(1,1,1)(0,1,1)"]
    sar_diag = compute_residual_diagnostics(test_series, sar_preds, lags=10)

    xgb_preds = nat_preds["XGBoost"]
    xgb_diag = compute_residual_diagnostics(test_series, xgb_preds, lags=10)

    diag_summary = pd.DataFrame([
        {
            "model": "Holt-Winters Additive Damped",
            "mean_error_bias": res_diag["mean"],
            "std_error": res_diag["std"],
            "skewness": res_diag["skewness"],
            "kurtosis": res_diag["kurtosis"],
            "ljung_box_stat": res_diag["ljung_box_stat"],
            "ljung_box_pvalue": res_diag["ljung_box_pvalue"],
            "autocorrelation_decision": res_diag["conclusion"],
        },
        {
            "model": "SARIMA(1,1,1)x(0,1,1)52",
            "mean_error_bias": sar_diag["mean"],
            "std_error": sar_diag["std"],
            "skewness": sar_diag["skewness"],
            "kurtosis": sar_diag["kurtosis"],
            "ljung_box_stat": sar_diag["ljung_box_stat"],
            "ljung_box_pvalue": sar_diag["ljung_box_pvalue"],
            "autocorrelation_decision": sar_diag["conclusion"],
        },
        {
            "model": "XGBoost Regressor",
            "mean_error_bias": xgb_diag["mean"],
            "std_error": xgb_diag["std"],
            "skewness": xgb_diag["skewness"],
            "kurtosis": xgb_diag["kurtosis"],
            "ljung_box_stat": xgb_diag["ljung_box_stat"],
            "ljung_box_pvalue": xgb_diag["ljung_box_pvalue"],
            "autocorrelation_decision": xgb_diag["conclusion"],
        },
    ])
    diag_csv_path = reports_dir / "residual_diagnostics.csv"
    diag_summary.to_csv(diag_csv_path, index=False)
    print(f"Saved residual diagnostics to {diag_csv_path}")
    print(diag_summary.to_string(index=False))

    f14 = fig_dir / "fig14_residual_diagnostics.png"
    plot_residual_diagnostics(test_series, hw_preds, model_name="Holt-Winters", save_path=str(f14))
    print(f"  -> Generated: {f14}")

    f21 = fig_dir / "fig21_residual_diagnostics_xgboost.png"
    plot_residual_diagnostics(test_series, xgb_preds, model_name="XGBoost", save_path=str(f21))
    print(f"  -> Generated: {f21}")

    # 4. COVID-19 Sensitivity Comparison
    print("\n[Step 5/6] Performing COVID-19 training sensitivity analysis...")
    train_nat, test_nat = chronological_train_test_split(nat_series, split_date="2023-09-30", test_end="2024-09-28")

    # Fit Full History SARIMA
    pred_full, _, _ = fit_predict_sarima(train_nat, len(test_nat), order=(1, 1, 1), seasonal_order=(0, 1, 1, 52), mask_covid=False)
    pred_full.index = test_nat.index

    # Fit Masked History SARIMA (Kalman missing value state-space)
    pred_masked, _, _ = fit_predict_sarima(train_nat, len(test_nat), order=(1, 1, 1), seasonal_order=(0, 1, 1, 52), mask_covid=True, covid_mask=covid_mask)
    pred_masked.index = test_nat.index

    m_full = calculate_metrics(test_nat, pred_full)
    m_masked = calculate_metrics(test_nat, pred_masked)

    covid_comp_df = pd.DataFrame([
        {"training_strategy": "Full History (Includes 2020–21 Disruption)", "mae": m_full["mae"], "mse": m_full["mse"], "rmse": m_full["rmse"], "bias": m_full["mfe_bias"]},
        {"training_strategy": "Kalman-Masked (Excludes COVID Shock from Likelihood)", "mae": m_masked["mae"], "mse": m_masked["mse"], "rmse": m_masked["rmse"], "bias": m_masked["mfe_bias"]},
    ])
    covid_csv_path = reports_dir / "covid_sensitivity_comparison.csv"
    covid_comp_df.to_csv(covid_csv_path, index=False)
    print(f"Saved COVID sensitivity comparison to {covid_csv_path}")
    print(covid_comp_df.to_string(index=False))

    f15 = fig_dir / "fig15_covid_sensitivity_forecast.png"
    plot_covid_sensitivity_forecast(test_nat, pred_full, pred_masked, save_path=str(f15))
    print(f"  -> Generated: {f15}")

    print("\n" + "=" * 80)
    print("Phase 4 Forecasting Evaluation Completed Successfully.")
    print("=" * 80)


if __name__ == "__main__":
    run_phase_4_forecasting()
