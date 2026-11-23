"""FluCast: Explainable Early-Warning System & Historical Backtesting (Phase 5).

This module implements:
1. Dynamic Seasonal Baseline: Cyclical Serfling harmonic regression with iterative
   non-epidemic clipping and trend adjustment, plus non-parametric weekly baselines.
2. Multi-Level State Classification:
   - Normal (🟢): y_t < Watch Threshold (Expected seasonal background)
   - Watch  (🟡): y_t >= Watch Threshold or isolated 1-week spike above Alert Threshold
   - Alert  (🔴): y_t >= Alert Threshold for >= 2 consecutive weeks (Persistence Rule)
3. Persistence Rule: Requires 2 consecutive weeks above the alert threshold to confirm
   a sustained epidemic surge, preventing false alarms from single-week reporting anomalies.
4. Chronological Backtesting: Rigorous historical evaluation across 15 surveillance seasons
   (2010-2011 through 2024-2025) measuring lead times before peak, alert durations,
   detection rates, and false alarm rates.
5. Explicit COVID-19 Anomaly Handling: Excludes 2020-2021 lockdown-suppressed data from
   baseline estimation to prevent threshold deflation, while backtesting on the full timeline.
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


def fit_serfling_dynamic_baseline(
    df: pd.DataFrame,
    target_col: str = "weighted_ili",
    exclude_covid: bool = True,
    max_iter: int = 10,
    convergence_tol: float = 1e-4,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Fits an iterative cyclical harmonic Serfling regression baseline.

    The Serfling model is the historical standard in CDC and WHO influenza surveillance:
        mu(t) = beta_0 + beta_1 * t + sum_{k=1}^2 [ a_k * cos(2*pi*k*w / 52.18) + b_k * sin(2*pi*k*w / 52.18) ]

    Epidemic weeks and extreme outliers are iteratively trimmed (residuals > 1.645 * sigma)
    so the baseline represents true non-epidemic background transmission.

    Parameters
    ----------
    df : pd.DataFrame
        Surveillance time series containing 'week', 'week_end', and target_col.
    target_col : str
        Target column name (default 'weighted_ili').
    exclude_covid : bool
        If True, excludes 2020-2021 COVID pandemic anomaly from baseline training.
    max_iter : int
        Maximum iterations for outlier clipping.
    convergence_tol : float
        Tolerance for residual standard deviation change.

    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, Any]]
        (df_with_baseline, metadata_dict)
    """
    df_sorted = df.sort_values("week_end").copy()

    # Training subset for baseline estimation
    if exclude_covid and "is_covid_anomaly" in df_sorted.columns:
        train_mask = ~df_sorted["is_covid_anomaly"].astype(bool)
    else:
        train_mask = pd.Series(True, index=df_sorted.index)

    train_df = df_sorted[train_mask].copy()

    # Time feature: normalized years from dataset start
    start_date = pd.to_datetime(df_sorted["week_end"].min())
    t_train = (pd.to_datetime(train_df["week_end"]) - start_date).dt.days / 365.25
    w_train = train_df["week"].values

    # Fourier seasonal harmonics (annual: k=1, semi-annual: k=2)
    omega = 2.0 * np.pi / 52.1775
    cos1_train = np.cos(omega * w_train)
    sin1_train = np.sin(omega * w_train)
    cos2_train = np.cos(2.0 * omega * w_train)
    sin2_train = np.sin(2.0 * omega * w_train)

    X_train = np.column_stack([np.ones(len(train_df)), t_train, cos1_train, sin1_train, cos2_train, sin2_train])
    y_train = train_df[target_col].values

    # Iterative OLS: drop epidemic weeks (residual > 1.645 * sigma)
    inlier_mask = np.ones(len(y_train), dtype=bool)
    prev_sigma = np.inf
    beta = None
    sigma = None
    converged_iter = 0

    for iteration in range(1, max_iter + 1):
        beta, _, _, _ = np.linalg.lstsq(X_train[inlier_mask], y_train[inlier_mask], rcond=None)
        pred = X_train @ beta
        res = y_train - pred
        sigma = float(np.std(res[inlier_mask]))

        new_inlier_mask = res <= 1.645 * sigma
        converged_iter = iteration

        if np.array_equal(inlier_mask, new_inlier_mask) or abs(prev_sigma - sigma) < convergence_tol:
            break

        inlier_mask = new_inlier_mask
        prev_sigma = sigma

    # Project fitted baseline & thresholds onto the ENTIRE time series
    t_all = (pd.to_datetime(df_sorted["week_end"]) - start_date).dt.days / 365.25
    w_all = df_sorted["week"].values
    cos1_all = np.cos(omega * w_all)
    sin1_all = np.sin(omega * w_all)
    cos2_all = np.cos(2.0 * omega * w_all)
    sin2_all = np.sin(2.0 * omega * w_all)
    X_all = np.column_stack([np.ones(len(df_sorted)), t_all, cos1_all, sin1_all, cos2_all, sin2_all])

    baseline = X_all @ beta
    # Guard against negative baseline if data is close to zero
    baseline = np.clip(baseline, 0.2, None)

    # Statistical Thresholds:
    # Watch: mu + 1.282 * sigma (~90th percentile under normality / one-tailed p=0.10)
    # Alert: mu + 1.645 * sigma (~95th percentile under normality / one-tailed p=0.05)
    watch_threshold = baseline + 1.282 * sigma
    alert_threshold = baseline + 1.645 * sigma

    df_sorted["baseline"] = baseline
    df_sorted["watch_threshold"] = watch_threshold
    df_sorted["alert_threshold"] = alert_threshold
    df_sorted["baseline_residual_std"] = sigma

    meta = {
        "model_type": "Serfling Iterative Harmonic Regression",
        "beta_coefficients": beta.tolist(),
        "residual_sigma": sigma,
        "iterations": converged_iter,
        "non_epidemic_weeks_used": int(inlier_mask.sum()),
        "total_training_weeks": len(train_df),
        "inlier_fraction": float(inlier_mask.mean()),
        "covid_excluded": exclude_covid,
    }

    return df_sorted, meta


def compute_empirical_dynamic_baseline(
    df: pd.DataFrame,
    target_col: str = "weighted_ili",
    exclude_covid: bool = True,
    trim_quantile: float = 0.90,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Computes a non-parametric dynamic seasonal baseline based on weekly trimmed statistics.

    For each MMWR week w (1..53), calculates the trimmed mean and standard deviation
    across a 3-week circular moving window [w-1, w, w+1] of historical reference years.

    Parameters
    ----------
    df : pd.DataFrame
        Surveillance time series.
    target_col : str
        Target column.
    exclude_covid : bool
        If True, excludes 2020-2021 COVID pandemic anomaly.
    trim_quantile : float
        Top quantile to trim to prevent severe epidemics from inflating the baseline.

    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, Any]]
        (df_with_baseline, metadata)
    """
    df_sorted = df.sort_values("week_end").copy()

    if exclude_covid and "is_covid_anomaly" in df_sorted.columns:
        ref_df = df_sorted[~df_sorted["is_covid_anomaly"].astype(bool)].copy()
    else:
        ref_df = df_sorted.copy()

    baseline_dict: Dict[int, Dict[str, float]] = {}

    for w in range(1, 54):
        # 3-week circular neighborhood
        if w == 1:
            neighbors = [52, 1, 2]
        elif w == 52:
            neighbors = [51, 52, 1]
        elif w == 53:
            neighbors = [52, 53, 1]
        else:
            neighbors = [w - 1, w, w + 1]

        pool = ref_df[ref_df["week"].isin(neighbors)][target_col]
        if len(pool) > 0:
            q_cut = pool.quantile(trim_quantile)
            trimmed = pool[pool <= q_cut]
            mu = float(trimmed.mean())
            sig = float(trimmed.std()) if len(trimmed) > 1 else 0.5
        else:
            mu = float(ref_df[target_col].mean())
            sig = float(ref_df[target_col].std())

        baseline_dict[w] = {
            "baseline": max(mu, 0.2),
            "watch_threshold": max(mu + 1.282 * sig, 0.5),
            "alert_threshold": max(mu + 1.645 * sig, 0.8),
            "baseline_residual_std": sig,
        }

    base_lookup = pd.DataFrame.from_dict(baseline_dict, orient="index").reset_index().rename(columns={"index": "week"})

    df_merged = df_sorted.merge(base_lookup, on="week", how="left")
    meta = {
        "model_type": "Empirical Trimmed 3-Week Moving Window",
        "trim_quantile": trim_quantile,
        "covid_excluded": exclude_covid,
    }
    return df_merged, meta


def apply_early_warning_states(
    df: pd.DataFrame,
    target_col: str = "weighted_ili",
    persistence_k: int = 2,
) -> pd.DataFrame:
    """Applies the 3-state early-warning classification with the persistence rule.

    State Definitions:
    - Normal (🟢): y_t < Watch Threshold (Expected seasonal level)
    - Watch  (🟡): y_t >= Watch Threshold, OR y_t >= Alert Threshold for only 1 week
    - Alert  (🔴): y_t >= Alert Threshold for >= persistence_k consecutive weeks

    The persistence rule eliminates transient reporting spikes (holiday backlogs, data dumps)
    while ensuring sustained surges are rapidly confirmed within 2 weeks.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with baseline, watch_threshold, and alert_threshold.
    target_col : str
        Target column name.
    persistence_k : int
        Number of consecutive weeks required above alert_threshold to declare Alert (default 2).

    Returns
    -------
    pd.DataFrame
        DataFrame with added columns:
        - raw_watch: bool
        - raw_alert: bool
        - alert_run_length: int
        - state: str ('Normal', 'Watch', 'Alert')
        - state_code: int (0 for Normal, 1 for Watch, 2 for Alert)
        - z_score: float (normalized deviation from dynamic baseline)
    """
    res = df.sort_values("week_end").copy()

    y = res[target_col].values
    watch_th = res["watch_threshold"].values
    alert_th = res["alert_threshold"].values
    baseline = res["baseline"].values
    sigma = res["baseline_residual_std"].values

    raw_watch = y >= watch_th
    raw_alert = y >= alert_th
    z_score = np.where(sigma > 0, (y - baseline) / sigma, 0.0)

    n = len(res)
    states: List[str] = []
    state_codes: List[int] = []
    run_lengths: List[int] = []

    current_alert_run = 0

    for i in range(n):
        if raw_alert[i]:
            current_alert_run += 1
        else:
            current_alert_run = 0

        run_lengths.append(current_alert_run)

        # Persistence rule: Alert declared only if run length >= persistence_k
        if current_alert_run >= persistence_k:
            states.append("Alert")
            state_codes.append(2)
        elif raw_watch[i] or current_alert_run > 0:
            states.append("Watch")
            state_codes.append(1)
        else:
            states.append("Normal")
            state_codes.append(0)

    res["raw_watch"] = raw_watch
    res["raw_alert"] = raw_alert
    res["alert_run_length"] = run_lengths
    res["state"] = states
    res["state_code"] = state_codes
    res["z_score"] = np.round(z_score, 3)

    return res


def evaluate_season_early_warning(
    season_df: pd.DataFrame,
    target_col: str = "weighted_ili",
) -> Dict[str, Any]:
    """Evaluates early warning performance for a single surveillance season.

    Calculates:
    - Observed peak magnitude, week, and date
    - First alert week, date, and magnitude
    - Early warning lead time: Peak Date - First Alert Date (in weeks)
    - Total alert weeks, watch weeks, normal weeks
    - Alert classification (True Positive Early Warning, Sub-epidemic, Late Alert, Off-Season)

    Parameters
    ----------
    season_df : pd.DataFrame
        Surveillance data for one season, sorted by week_end, with states assigned.
    target_col : str
        Target column name.

    Returns
    -------
    Dict[str, Any]
        Dictionary of season evaluation metrics.
    """
    sub = season_df.sort_values("week_end").copy()
    season_name = str(sub["season"].iloc[0])
    is_covid = bool(sub["is_covid_anomaly"].any()) if "is_covid_anomaly" in sub.columns else False

    # 1. Seasonal Peak
    peak_idx = sub[target_col].idxmax()
    peak_row = sub.loc[peak_idx]
    peak_val = float(peak_row[target_col])
    peak_week = int(peak_row["week"])
    peak_date = str(peak_row["week_end"])
    peak_dt = pd.to_datetime(peak_date)

    # 2. State counts
    state_counts = sub["state"].value_counts()
    n_normal = int(state_counts.get("Normal", 0))
    n_watch = int(state_counts.get("Watch", 0))
    n_alert = int(state_counts.get("Alert", 0))

    # 3. First Alert Event
    alert_rows = sub[sub["state"] == "Alert"]

    if len(alert_rows) > 0:
        first_alert_row = alert_rows.iloc[0]
        first_alert_date = str(first_alert_row["week_end"])
        first_alert_week = int(first_alert_row["week"])
        first_alert_val = float(first_alert_row[target_col])
        first_alert_dt = pd.to_datetime(first_alert_date)

        # Lead time in weeks: peak date - first alert date
        lead_time_weeks = int(round((peak_dt - first_alert_dt).days / 7.0))

        # Classification
        if lead_time_weeks > 0:
            classification = "True Positive (Timely Early Warning)"
        elif lead_time_weeks == 0:
            classification = "Coincident (Alert on Peak Week)"
        else:
            classification = "Late Warning (Alert Post-Peak)"
    else:
        first_alert_date = None
        first_alert_week = None
        first_alert_val = None
        lead_time_weeks = None

        if is_covid or peak_val < 2.5:
            classification = "Correct True Negative (Sub-Epidemic / Suppressed)"
        else:
            classification = "False Negative (Missed Epidemic)"

    # Check for off-season alerts (weeks 21 to 39)
    off_season_alerts = sub[(sub["state"] == "Alert") & (sub["week"].between(21, 39))]
    n_off_season_alert_weeks = len(off_season_alerts)
    has_off_season_alert = n_off_season_alert_weeks > 0

    return {
        "season": season_name,
        "peak_value": round(peak_val, 2),
        "peak_week": peak_week,
        "peak_date": peak_date,
        "first_alert_week": first_alert_week,
        "first_alert_date": first_alert_date,
        "first_alert_value": round(first_alert_val, 2) if first_alert_val is not None else None,
        "lead_time_weeks": lead_time_weeks,
        "alert_weeks": n_alert,
        "watch_weeks": n_watch,
        "normal_weeks": n_normal,
        "off_season_alert_weeks": n_off_season_alert_weeks,
        "has_off_season_alert": has_off_season_alert,
        "classification": classification,
        "is_covid_anomaly": is_covid,
    }


def backtest_early_warning_jurisdiction(
    df: pd.DataFrame,
    region_code: str = "nat",
    baseline_type: str = "serfling",
    persistence_k: int = 2,
    target_col: str = "weighted_ili",
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Runs complete historical early-warning backtest for a specific jurisdiction.

    Parameters
    ----------
    df : pd.DataFrame
        Full surveillance dataset.
    region_code : str
        Region code ('nat', 'hhs1', ..., 'hhs10').
    baseline_type : str
        'serfling' (iterative harmonic regression) or 'empirical' (weekly trimmed window).
    persistence_k : int
        Consecutive weeks required for alert (default 2).
    target_col : str
        Target variable name.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]
        - df_scored: Full weekly time series with baseline, thresholds, and states.
        - season_eval_df: Season-by-season performance table.
        - summary_metrics: Aggregate metrics across all non-COVID seasons.
    """
    sub = df[df["region_code"] == region_code].sort_values("week_end").copy()
    if sub.empty:
        raise ValueError(f"Region code '{region_code}' not found in dataset.")

    region_name = str(sub["region_name"].iloc[0])

    # 1. Fit Dynamic Baseline
    if baseline_type.lower() == "serfling":
        df_base, meta = fit_serfling_dynamic_baseline(sub, target_col=target_col, exclude_covid=True)
    else:
        df_base, meta = compute_empirical_dynamic_baseline(sub, target_col=target_col, exclude_covid=True)

    # 2. Apply States with Persistence Rule
    df_scored = apply_early_warning_states(df_base, target_col=target_col, persistence_k=persistence_k)

    # 3. Season-by-Season Evaluation
    seasons = sorted(df_scored["season"].unique())
    season_rows: List[Dict[str, Any]] = []

    for s in seasons:
        s_df = df_scored[df_scored["season"] == s]
        metrics = evaluate_season_early_warning(s_df, target_col=target_col)
        metrics["region_code"] = region_code
        metrics["region_name"] = region_name
        season_rows.append(metrics)

    season_eval_df = pd.DataFrame(season_rows)

    # 4. Aggregate Summary Metrics (Evaluating Non-COVID Epidemic Seasons)
    non_covid = season_eval_df[~season_eval_df["is_covid_anomaly"]].copy()
    leads = non_covid["lead_time_weeks"].dropna()

    timely_alerts = (leads > 0).sum()
    coincident_alerts = (leads == 0).sum()
    late_alerts = (leads < 0).sum()
    total_eval_seasons = len(non_covid)
    detected_epidemics = timely_alerts + coincident_alerts

    mean_lead = float(leads[leads >= 0].mean()) if len(leads[leads >= 0]) > 0 else 0.0
    median_lead = float(leads[leads >= 0].median()) if len(leads[leads >= 0]) > 0 else 0.0
    overall_mean_lead = float(leads.mean()) if len(leads) > 0 else 0.0

    summary_metrics = {
        "region_code": region_code,
        "region_name": region_name,
        "baseline_type": meta["model_type"],
        "persistence_k": persistence_k,
        "total_seasons": len(season_eval_df),
        "non_covid_seasons": total_eval_seasons,
        "timely_warnings": int(timely_alerts),
        "coincident_warnings": int(coincident_alerts),
        "late_warnings": int(late_alerts),
        "detection_rate_pct": round(float(detected_epidemics / total_eval_seasons * 100), 1),
        "mean_lead_time_weeks": round(mean_lead, 2),
        "median_lead_time_weeks": round(median_lead, 1),
        "overall_mean_lead_weeks": round(overall_mean_lead, 2),
        "total_alert_weeks": int(season_eval_df["alert_weeks"].sum()),
        "total_watch_weeks": int(season_eval_df["watch_weeks"].sum()),
        "total_normal_weeks": int(season_eval_df["normal_weeks"].sum()),
        "off_season_alert_weeks": int(season_eval_df["off_season_alert_weeks"].sum()),
        "covid_season_alert_weeks": int(season_eval_df[season_eval_df["is_covid_anomaly"]]["alert_weeks"].sum()),
    }

    return df_scored, season_eval_df, summary_metrics


def backtest_all_jurisdictions(
    df: pd.DataFrame,
    baseline_type: str = "serfling",
    persistence_k: int = 2,
    target_col: str = "weighted_ili",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Runs backtesting across US National and all 10 HHS Regions.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        - all_states_df: Combined weekly time series with states across all 11 jurisdictions.
        - all_seasons_df: Combined season-by-season performance records.
        - summary_scoreboard_df: Aggregate comparative metrics table for all 11 jurisdictions.
    """
    regions = sorted(df["region_code"].unique())
    # Ensure 'nat' is first
    if "nat" in regions:
        regions.remove("nat")
        regions = ["nat"] + regions

    scored_list: List[pd.DataFrame] = []
    season_list: List[pd.DataFrame] = []
    summary_list: List[Dict[str, Any]] = []

    for reg in regions:
        scored_df, s_eval_df, summary = backtest_early_warning_jurisdiction(
            df=df,
            region_code=reg,
            baseline_type=baseline_type,
            persistence_k=persistence_k,
            target_col=target_col,
        )
        scored_list.append(scored_df)
        season_list.append(s_eval_df)
        summary_list.append(summary)

    all_states_df = pd.concat(scored_list, ignore_index=True)
    all_seasons_df = pd.concat(season_list, ignore_index=True)
    summary_scoreboard_df = pd.DataFrame(summary_list)

    return all_states_df, all_seasons_df, summary_scoreboard_df
