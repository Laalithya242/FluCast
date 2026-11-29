# FluCast: Regional Influenza-Like Illness Forecasting and Early Warning System

FluCast is a classical time-series analysis, forecasting, and explainable early-warning system designed for regional and national Influenza-Like Illness (ILI) surveillance in the United States.

## 🚀 Live Demo

**Try FluCast here:** [https://flucast-ili.streamlit.app/](https://flucast-ili.streamlit.app/)

Explore regional influenza-like illness surveillance, statistical forecasting, and the early-warning dashboard.


---

## Phase 1: Data Acquisition, Cleaning & Validation Pipeline

### 1. Data Source & Surveillance Architecture
FluCast uses official surveillance data from the **U.S. Centers for Disease Control and Prevention (CDC) Outpatient Influenza-like Illness Surveillance Network (ILINet)**, programmatically accessed via the **Delphi Epidata FluView API** (maintained by Carnegie Mellon University Delphi Research Group, a designated CDC Center of Excellence in Influenza Forecasting).

The system monitors **11 standard epidemiological jurisdictions**:
- **US National (`nat`)**: Aggregated surveillance across the entire United States.
- **HHS Regions 1–10 (`hhs1` .. `hhs10`)**: Standard U.S. Department of Health & Human Services Federal Regions:
  - **HHS Region 1 (Boston)**: CT, MA, ME, NH, RI, VT
  - **HHS Region 2 (New York)**: NJ, NY, PR, VI
  - **HHS Region 3 (Philadelphia)**: DC, DE, MD, PA, VA, WV
  - **HHS Region 4 (Atlanta)**: AL, FL, GA, KY, MS, NC, SC, TN
  - **HHS Region 5 (Chicago)**: IL, IN, MI, MN, OH, WI
  - **HHS Region 6 (Dallas)**: AR, LA, NM, OK, TX
  - **HHS Region 7 (Kansas City)**: IA, KS, MO, NE
  - **HHS Region 8 (Denver)**: CO, MT, ND, SD, UT, WY
  - **HHS Region 9 (San Francisco)**: AZ, CA, HI, NV, AS, GU, MP
  - **HHS Region 10 (Seattle)**: AK, ID, OR, WA

### 2. Primary Target Variable
- **`% WEIGHTED ILI` (`weighted_ili` / `wili`)**: The official CDC benchmark metric representing the percentage of patient visits presenting with Influenza-Like Illness (temperature of $\ge 100^\circ\text{F}$ [$37.8^\circ\text{C}$] with cough and/or sore throat), weighted by state populations to ensure unbiased regional and national aggregation.
- Secondary metrics preserved: `% UNWEIGHTED ILI` (`unweighted_ili`), `total_patients`, `num_providers`, and age bracket distributions.

### 3. Epidemiological Time Standards (MMWR Weeks)
Surveillance data is indexed by **CDC MMWR (Morbidity and Mortality Weekly Report) Weeks**:
- Each surveillance week begins on **Sunday** and ends on **Saturday**.
- Week 1 of any calendar year is the first week containing at least 4 days of that year (containing January 4th).
- Standard influenza surveillance seasons run from **Week 40 of year $Y$** through **Week 39 of year $Y+1$** (e.g., `2010-2011`).

### 4. COVID-19 Anomaly Transparency
During the 2020–2021 influenza season, extensive Non-Pharmaceutical Interventions (NPIs, masks, lockdowns) suppressed seasonal influenza to historic near-zero levels. Rather than discarding or silently distorting historical time series, FluCast programmatically flags this disruption (`is_covid_anomaly`) for explicit sensitivity analysis in subsequent modeling phases.

### 5. Data Directory Layout
```text
data/
├── raw/
│   ├── cdc_ilinet_raw.json     # Exact, verbatim JSON API response payload
│   └── cdc_ilinet_raw.csv      # Verbatim tabular CSV without column modification
└── processed/
    ├── ilinet_cleaned.csv      # Standardized, enriched, chronologically sorted dataset
    ├── ilinet_cleaned.parquet  # High-efficiency columnar storage
    └── dataset_summary.json    # Machine-readable metadata and coverage summary
```

### 6. Pipeline Execution & Data Quality Audit
To execute the acquisition, cleaning, and validation pipeline:
```bash
python3 run_pipeline.py
```
Or force a fresh download bypassing local caches:
```bash
python3 run_pipeline.py --force
```

A comprehensive data quality report is automatically validated and exported to:
- `reports/data_quality_report.md`
- `reports/data_quality_report.json`

---

## Phase 2: Exploratory Data Analysis & Time-Series Decomposition

Phase 2 focuses on understanding the underlying temporal dynamics, cyclical patterns, and regional variations of the validated surveillance time series prior to any statistical modeling or stationarity transformations.

### 1. What Was Analyzed
- **Surveillance Indicators**: Descriptive statistical distributions, dispersion, skewness, and extreme bounds for `% WEIGHTED ILI`, `% UNWEIGHTED ILI`, patient counts, and reporting providers.
- **Historical Trajectories**: Long-term time-series curves (2010–2025) for US National and all 10 HHS Regions.
- **Regional Heterogeneity**: Disparities in epidemic crest heights and transmission dynamics across representative geographic clusters (Southeast, South Central, Northeast, West).
- **Epidemiological Seasonality**: Aligned multi-season profiles (MMWR Week 40 through Week 39) and weekly distribution boxplots across surveillance weeks 1 to 53.
- **Historical Outbreaks**: Season-by-season peak magnitude (% ILI) and peak timing analysis across 15 surveillance seasons.
- **Time-Series Decomposition**: Additive Seasonal and Trend decomposition using Loess (STL) with robust reweighting.

### 2. What Trend Was Observed
- The estimated **Trend-Cycle component** ($T_t$) shows a subtle multi-year upward drift from an average baseline of $\approx 1.7\%$ during the 2010–2015 seasons to $\approx 2.3\%$ post-2021.
- This gradual drift reflects expanding sentinel healthcare provider enrollment in ILINet and heightened clinical testing awareness for acute respiratory infections following the COVID-19 pandemic.
- Overall, trend explains **$7.61\%$** of total historical variance.

### 3. What Seasonality Was Observed
- The **52-week annual seasonal cycle** ($S_t$) is the dominant driver of influenza activity, accounting for **$52.74\%$** of total historical variance.
- **Off-Season Trough**: Consistently spans MMWR Weeks 21 through 39 (summer), with national ILI hovering between $0.8\%$ and $1.5\%$.
- **Autumn Onset**: Accelerates from MMWR Week 40 through Week 48.
- **Winter Epidemic Crest**: Typically crests between **MMWR Week 52 (late December)** and **MMWR Week 7 (mid-February)**. The only historical exception was the 2022–2023 early surge which crested abnormally early in MMWR Week 47 (late November).
- The extreme seasonal variation mathematically proves that the raw time series is non-stationary in the mean.

### 4. How COVID-19 Was Handled
- During the 2020–2021 season, non-pharmaceutical interventions (NPIs, masks, remote schooling) suppressed seasonal influenza to historic lows ($<0.5\%$).
- In accordance with academic integrity and surveillance standards, **no observations were deleted or artificially modified**.
- Records during this period are explicitly tagged with `is_covid_anomaly = True`.
- In visual analyses, the COVID-19 period is shaded and labeled; in historical baseline calculations, the 2020–2021 curve is isolated so it does not falsely depress expected seasonal thresholds.

### 5. Why Decomposition is Useful Before Forecasting
- **Structural Clarification**: Proves that the series is composed of a dominant periodic wave ($52.74\%$), a modest baseline trend ($7.61\%$), and epidemic shocks/residuals ($39.66\%$).
- **Model Justification**: Demonstrates why simple non-seasonal models (e.g. standard ARMA) will fail and why seasonal models (SARIMA with $s=52$ or Holt-Winters with weekly seasonality) are strictly required.
- **Early-Warning Foundation**: The decomposition separates expected periodic seasonal behavior from unexpected residual surges ($R_t = Y_t - T_t - S_t$). This residual behavior forms the mathematical basis for the early-warning anomaly threshold in Phase 5.

### 6. Generated Figures (`reports/figures/`)
- `fig1_national_ili_trajectory.png`: US National trajectory with COVID-19 anomaly shading and peak callouts.
- `fig2_regional_grid.png`: 11-panel faceted surveillance grid across all HHS regions.
- `fig3_regional_comparison_selected.png`: Multi-region comparison showing southern vs. northeastern peak amplitude disparities.
- `fig4_seasonal_overlay_national.png`: Aligned annual seasonal curves (Weeks 40–39) with historical average.
- `fig5_mmwr_week_distribution.png`: Boxplot distribution of ILI across MMWR surveillance weeks 1 to 53.
- `fig6_season_peak_comparison.png`: Cross-season comparison of peak magnitude (% ILI) and peak MMWR week.
- `fig7_stl_decomposition_national.png`: 4-panel STL decomposition (Observed, Trend, Seasonal, Residual).

To regenerate Phase 2 analyses and figures:
```bash
python3 run_eda.py
```
Or explore the interactive, fully executed Jupyter notebook:
- `notebooks/02_eda_and_decomposition.ipynb`

---

## Phase 3: Stationarity, Autocorrelation & Regional Relationships

Phase 3 establishes the rigorous statistical foundation required by classical time-series theory (Box-Jenkins) before fitting any forecasting models.

### 1. Stationarity Testing & The ADF vs. KPSS Paradox
- **Augmented Dickey-Fuller (ADF) Test**:
  - Null hypothesis $H_0$: Series contains a unit root ($\rho = 1$, non-stationary).
  - On the raw series, the zero-frequency ADF test rejects $H_0$ ($p < 0.001$) because the series repeatedly returns toward its off-season baseline ($\approx 1.2\%$).
- **KPSS Test (The Crucial Counter-Test)**:
  - Null hypothesis $H_0$: Series is stationary around a constant/trend.
  - On the raw series, KPSS decisively **rejects stationarity** ($p = 0.038 < 0.05$), correctly diagnosing that the recurring annual 52-week seasonal wave causes the mean and variance to vary systematically with calendar week.
- **Double Differencing Resolution**:
  - Applying both first differencing ($d=1$) and seasonal differencing ($D=1, s=52$) achieves unequivocal stationarity under **both** tests ($p_{\text{ADF}} < 0.001$, $p_{\text{KPSS}} \ge 0.10$).

### 2. Differencing Transformations & Variance Minimization
- **Raw Series ($d=0, D=0$)**: $\text{Var} = 2.0898$ (Strong seasonal non-stationarity).
- **First Differencing ($\nabla Y_t = Y_t - Y_{t-1}$)**: $\text{Var} = 0.1245$ (Removes baseline drift, but seasonal winter peaks remain).
- **Seasonal Differencing ($\nabla_{52} Y_t = Y_t - Y_{t-52}$)**: $\text{Var} = 1.5762$ (Removes annual cycle, but retains local level drift).
- **Double Differencing ($\nabla \nabla_{52} Y_t$)**: $\text{Var} = 0.1316$ (Stationary residual noise centered at zero; minimal variance avoids over-differencing).

### 3. ACF & PACF Box-Jenkins Signatures
- **Raw Series**: ACF exhibits slow sinusoidal decay with prominent, statistically significant spikes at annual lags 52, 104, and 156. PACF exhibits a massive spike at lag 1 ($r \approx 0.94$) and secondary seasonal spikes at lags 52 and 53.
- **Differenced Series ($\nabla \nabla_{52} Y_t$)**:
  - ACF cuts off sharply after lag 1 or 2, with a single negative seasonal spike at lag 52.
  - PACF decays after lag 1 or 2, with a negative seasonal spike at lag 52.
  - **Candidate Model Orders**:
    - Non-seasonal: $p \in \{1, 2\}$, $d=1$, $q \in \{1, 2\}$
    - Seasonal: $P \in \{0, 1\}$, $D=1$, $Q \in \{1\}$, $s=52$

### 4. Cross-Regional Correlation & Spatial Synchrony
- All 11 surveillance jurisdictions demonstrate high contemporaneous synchrony ($r \ge 0.76$ across all pairwise combinations; $r \ge 0.88$ against the US National benchmark).
- Strongest regional clusters:
  - Central & Midwest (HHS 5 Chicago & HHS 7 Kansas City): $r = 0.95$.
  - Mid-Atlantic & Southeast (HHS 3 Philadelphia & HHS 4 Atlanta): $r = 0.94$.
  - Southern tier (HHS 4 Atlanta & HHS 6 Dallas): $r = 0.92$.

### 5. Lead-Lag Cross-Correlation & Transmission Pathways
By computing the Cross-Correlation Function (CCF) across leads and lags $\tau \in [-8, +8]$ weeks:
- **Southern Early-Surge Regions Lead the Northeast by 2 Weeks**:
  - HHS 4 (Southeast / Atlanta) leads HHS 1 (Northeast / Boston) by **$+2$ weeks** ($r = 0.853$ at lag $+2$ vs. $r = 0.817$ at lag $0$).
  - HHS 6 (South Central / Dallas) leads HHS 1 (Northeast / Boston) by **$+2$ weeks** ($r = 0.811$ at lag $+2$ vs. $r = 0.767$ at lag $0$).
  - HHS 4 leads HHS 2 (New York) by **$+1$ week** ($r = 0.870$).
- **Epidemiological Drivers**:
  - Earlier school start dates in the Southeast/Texas (early-mid August vs. post-Labor Day in the Northeast).
  - Warmer climate transmission dynamics that allow winter transmission chains to build momentum earlier in the Sunbelt.
  - **Early-Warning Utility**: Caseload surges in Atlanta and Dallas provide a physical **2-week early-warning lead time** for public health teams in Boston and New York!

### 6. Phase 3 Generated Figures & Reports
- `reports/figures/fig8_stationarity_differencing.png`: 4-panel comparison of Raw, First, Seasonal, and Double differenced series.
- `reports/figures/fig9_acf_pacf_diagnostics.png`: ACF & PACF diagnostic grid before and after differencing with 95% Bartlett confidence limits.
- `reports/figures/fig10_regional_correlation_heatmap.png`: Annotated 11x11 Pearson correlation heatmap.
- `reports/figures/fig11_lead_lag_cross_correlation.png`: CCF curves showing transmission timing offsets.
- `reports/adf_test_results.csv`: Complete ADF statistics, p-values, and decisions across all 11 regions.
- `reports/regional_cross_correlation.csv`: Pairwise correlation matrix.
- `reports/lead_lag_summary.csv`: Summary of lead-lag offsets relative to the US National benchmark.

To run the Phase 3 pipeline:
```bash
python3 run_stationarity_analysis.py
```
Or review the interactive Jupyter notebook:
- `notebooks/03_stationarity_and_correlation.ipynb`

---

## Phase 4: Statistical Forecasting Models & Chronological Evaluation

Phase 4 evaluates classical time-series forecasting models across a strict out-of-sample chronological holdout.

### 1. Chronological Evaluation Design
- **Training Horizon**: MMWR Week 40 of 2010 through Week 39 of 2023 (678 consecutive surveillance weeks).
- **Test Horizon**: MMWR Week 40 of 2023 through Week 39 of 2024 (52 consecutive weeks, representing the complete 2023–2024 influenza season).
- **No Data Leakage**: Standard random shuffling and $k$-fold cross-validation are strictly prohibited. Models are fitted exclusively on past data and evaluated on subsequent, unseen future observations.

### 2. Models Evaluated & Theoretical Rationale
| Model | Category | Justification |
| :--- | :--- | :--- |
| **Naive** | Baseline | Fundamental benchmark ($y_{T+h} = y_T$). |
| **Seasonal Naive ($s=52$)** | Baseline | Annual cycle benchmark ($y_{T+h} = y_{T+h-52}$). Proves whether statistical models capture more than raw seasonal repetition. |
| **Holt-Winters Additive Damped** | Exponential Smoothing | Models level, trend, and 52-week seasonal weights recursively. Damped trend ($\phi < 1$) prevents unrealistic linear extrapolation. |
| **$\text{SARIMA}(1,1,1)\times(0,1,1)_{52}$** | Classical Stochastic | Primary diagnostic model identified in Phase 3 ACF/PACF analysis. |
| **$\text{SARIMA}(2,1,1)\times(1,1,1)_{52}$** | Classical Stochastic | Higher-order momentum model with seasonal autoregressive parameter. |
| **$\text{SARIMA}(1,1,0)\times(0,1,1)_{52}$** | Classical Stochastic | Parsimonious specification testing whether single AR momentum suffices. |
| **XGBoost Regressor** | Machine Learning | Advanced gradient-boosted decision trees using 18 lagged, rolling, and Fourier harmonic features with recursive multi-step forecasting. |

### 3. Out-of-Sample Scoreboard (US National, $H=52$ Weeks)
| Model | MAE (% ILI) | MSE | RMSE (% ILI) | MFE (Bias) | Relative MAE | Rank (RMSE) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost Regressor** | $0.388\%$ | **$0.253$** | **$0.503\%$** | **$-0.132\%$** | $13.29\%$ | **1 (Best RMSE & MSE)** |
| **Holt-Winters Additive Damped** | **$0.314\%$** | $0.286$ | $0.534\%$ | $+0.244\%$ | **$10.75\%$** | **2 (Best MAE)** |
| $\text{SARIMA}(1,1,1)\times(0,1,1)_{52}$ | $0.531\%$ | $0.615$ | $0.784\%$ | $+0.306\%$ | $18.17\%$ | 3 |
| $\text{SARIMA}(1,1,0)\times(0,1,1)_{52}$ | $0.533\%$ | $0.618$ | $0.786\%$ | $+0.306\%$ | $18.23\%$ | 4 |
| $\text{SARIMA}(2,1,1)\times(1,1,1)_{52}$ | $0.532\%$ | $0.643$ | $0.802\%$ | $+0.338\%$ | $18.20\%$ | 5 |
| Seasonal Naive | $0.906\%$ | $1.647$ | $1.284\%$ | $+0.095\%$ | $31.01\%$ | 6 |
| Naive | $1.140\%$ | $2.545$ | $1.595\%$ | $+0.832\%$ | $39.01\%$ | 7 |

### 4. Advanced Machine Learning: XGBoost Architecture & Feature Engineering
FluCast integrates XGBoost as an advanced machine-learning benchmark to evaluate whether non-linear decision trees can compete with classical statistical models over long-range surveillance horizons:
1. **18 Engineered Features (Zero Lookahead Leakage)**:
   - **Autoregressive Lags**: $y_{t-1}, y_{t-2}, y_{t-3}, y_{t-4}, y_{t-8}, y_{t-13}, y_{t-26}, y_{t-52}$.
   - **Rolling Window Statistics (shifted by 1)**: 4-week mean/std, 13-week mean/std, and 52-week annual mean.
   - **Cyclical Harmonics**: ISO week number, annual $\sin/\cos$ Fourier terms ($T = 52.1775\text{ weeks}$), and semi-annual harmonics.
2. **Recursive Multi-Step Forecasting ($H=52$)**:
   - The model forecasts step $k$ using predictions from steps $1 \dots k-1$ for all lag and rolling calculations, ensuring genuine out-of-sample multi-step evaluation without test target leakage.
3. **Chronological Hyperparameter Tuning**:
   - Inner training: 2010–2022 | Inner validation: 2022–2023 season ($H=52$ weeks).
   - 72 hyperparameter combinations evaluated; optimal parameters: `n_estimators=150`, `max_depth=3`, `learning_rate=0.10`, `subsample=0.8`, `colsample_bytree=0.8`.
4. **Top Predictive Drivers**:
   - Short-term momentum: `lag_1` ($59.0\%$) and `lag_2` ($20.1\%$).
   - Annual calendar anchor: `week_of_year` ($3.6\%$), `sin_week_annual` ($3.1\%$), and `cos_week_annual` ($2.3\%$).

### 5. Multi-Region Performance Summary
- **Holt-Winters Wins in 7 of 11 Jurisdictions**: National, HHS 1 (Boston), HHS 3 (Philadelphia), HHS 4 (Atlanta), HHS 5 (Chicago), HHS 7 (Kansas City), and HHS 10 (Seattle).
- **SARIMA / XGBoost Win in 4 Jurisdictions**: HHS 2 (New York), HHS 6 (Dallas), HHS 8 (Denver), and HHS 9 (San Francisco).
- **Error Scale Correlates with Peak Amplitude**:
  - In low-amplitude regions like HHS 10 (Pacific Northwest), RMSE is very low ($0.298\%$).
  - In high-amplitude regions like HHS 4 (Southeast), RMSE is higher ($1.022\%$) because the winter epidemic peak reached higher intensity ($>8.5\%$).

### 6. Residual Diagnostics & Model Health
- **Forecast Bias**:
  - XGBoost exhibits minimal negative bias ($\text{MFE} = -0.132\%$).
  - Holt-Winters exhibits small positive bias ($\text{MFE} = +0.244\%$).
- **Residual Autocorrelation**: Ljung-Box test confirms that multi-step errors over $H=52$ exhibit temporary clustering during winter weeks due to natural inter-annual peak timing offsets ($\pm 1$ week).

### 7. COVID-19 Training Sensitivity Analysis
- Full-History SARIMA ($\text{MAE}=0.531\%$) vs. Kalman-Masked SARIMA ($\text{MAE}=0.557\%$).
- Difference is marginal ($\Delta \text{MAE} \approx 0.026\%$). Seasonal differencing ($D=1, s=52$) and moving average filters naturally dissipated the 2020–2021 shock over the intervening 2 years.

### 8. Phase 4 Generated Figures & Reports
- `reports/figures/fig12_forecast_comparison_national.png`: Out-of-sample forecast comparison across all 7 models.
- `reports/figures/fig13_sarima_vs_holtwinters_regional.png`: 4-panel regional forecast grid across key jurisdictions.
- `reports/figures/fig14_residual_diagnostics.png`: 4-panel residual diagnostics for Holt-Winters.
- `reports/figures/fig15_covid_sensitivity_forecast.png`: Comparison of Full History vs. Kalman-masked COVID forecasts.
- `reports/figures/fig20_xgboost_vs_classical.png`: 2-panel comparison of XGBoost vs. classical models and XGBoost feature importances.
- `reports/figures/fig21_residual_diagnostics_xgboost.png`: 4-panel residual diagnostics for XGBoost.
- `reports/model_comparison_national.csv`: Detailed metric scoreboard for National series (all 7 models).
- `reports/model_comparison_all_regions.csv`: Complete error metrics by region and model.
- `reports/residual_diagnostics.csv`: Residual statistical properties and Ljung-Box tests for Holt-Winters, SARIMA, and XGBoost.
- `reports/xgboost_best_params.json`: Tuned hyperparameter dictionary.
- `reports/xgboost_tuning_results.csv`: Grid search scoreboard across 72 configurations.
- `reports/xgboost_forecast_national.csv`: 52-week predictions, ground truth, and residuals.
- `reports/xgboost_feature_importances.csv`: Relative gain/weight rankings for all 18 features.

To run the Phase 4 pipeline:
```bash
python3 run_forecasting_evaluation.py
```
Or review the interactive Jupyter notebook:
- `notebooks/04_forecasting_models_and_evaluation.ipynb`

---

## Phase 5: Explainable Early-Warning System & Historical Backtesting

Phase 5 builds an interpretable, statistically grounded early-warning system that detects impending influenza epidemic surges with actionable public health lead time.

### 1. The Dynamic Seasonal Baseline Formulation
A single static threshold (such as a fixed horizontal line at $2.5\%$) suffers from two catastrophic failure modes in time-series epidemiology:
1. **Winter Alert Fatigue**: In January and February, expected non-epidemic ILI activity is naturally between $2.5\%$ and $4.2\%$. A static $2.5\%$ threshold causes the entire winter season to permanently reside in an "Alert" state, desensitizing healthcare administrators.
2. **Summer Blindness**: In July and August, non-epidemic background ILI hovers between $0.8\%$ and $1.0\%$ ($\sigma \approx 0.3\%$). An unseasonal summer surge to $2.2\%$ represents more than a doubling of transmission (signaling an emerging novel variant or off-season outbreak), yet a static $2.5\%$ threshold completely fails to trigger!

To solve this, FluCast implements the **Iterative Harmonic Serfling Regression Baseline** (Serfling, 1963; CDC surveillance benchmark):

$$\mu(t) = \beta_0 + \beta_1 t + \sum_{k=1}^2 \left[ a_k \cos\left(\frac{2\pi k w_t}{52.18}\right) + b_k \sin\left(\frac{2\pi k w_t}{52.18}\right) \right]$$

- **Secular Trend ($\beta_1$)**: Accounts for gradual surveillance expansion and post-COVID outpatient testing shifts.
- **Harmonics ($k=1, 2$)**: Captures the annual 52-week cycle and semi-annual 26-week asymmetrical onset/decay dynamics.
- **Iterative Trimming**: The baseline is fitted iteratively on non-COVID historical weeks, discarding epidemic outliers ($e_t > 1.645 \sigma$) until convergence so that past severe epidemics do not artificially inflate the non-epidemic baseline.

### 2. Multi-Level State Classification & Statistical Thresholds
Under non-epidemic background conditions, residual fluctuations are Gaussian $\mathcal{N}(0, \sigma^2)$:
- **Normal State (🟢 Expected Background)**: $y_t < \tau_{\text{watch}}(t)$
- **Watch Threshold ($\tau_{\text{watch}}$)**: $\tau_{\text{watch}}(t) = \mu(t) + 1.282 \cdot \sigma$ ($\approx 90\text{th percentile}$, one-tailed $p = 0.10$)
- **Alert Threshold ($\tau_{\text{alert}}$)**: $\tau_{\text{alert}}(t) = \mu(t) + 1.645 \cdot \sigma$ ($\approx 95\text{th percentile}$, one-tailed $p = 0.05$)

### 3. The Persistence Rule
Outpatient surveillance data contains transient single-week spikes caused by holiday reporting backlogs (Thanksgiving/Christmas clinic closures followed by batch entry) or localized clerical corrections.
- **Persistence Criterion**: A confirmed **Alert State (🔴)** is triggered **only** if $y_t \ge \tau_{\text{alert}}(t)$ for at least $k=2$ consecutive weeks ($y_t \ge \tau_{\text{alert}}(t) \land y_{t-1} \ge \tau_{\text{alert}}(t-1)$).
- **Watch Classification**: An isolated, unconfirmed single-week spike above the alert threshold is classified merely as **Watch (🟡 Elevated / Pending Confirmation)**.
- **Benefit**: Completely eliminates transient 1-week false alarms while delaying true epidemic detection by only a single week.

### 4. Historical Backtesting Scoreboard Across All 11 Jurisdictions (15 Seasons)

| Jurisdiction Code | Jurisdiction Name | Epidemic Detection Rate | Mean Warning Lead Time | Median Warning Lead Time | Total Alert Weeks | Off-Season Alert Weeks |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **nat** | **US National** | **$100.0\%$** | **$7.38\text{ wks}$** | **$7.0\text{ wks}$** | $285$ | $55$ |
| **hhs1** | HHS Region 1 (Boston) | $92.3\%$ | $7.92\text{ wks}$ | $7.0\text{ wks}$ | $275$ | $12$ |
| **hhs2** | HHS Region 2 (New York) | $92.3\%$ | $6.50\text{ wks}$ | $6.5\text{ wks}$ | $257$ | $39$ |
| **hhs3** | HHS Region 3 (Philadelphia) | $100.0\%$ | $7.00\text{ wks}$ | $7.0\text{ wks}$ | $268$ | $48$ |
| **hhs4** | HHS Region 4 (Atlanta) | $92.3\%$ | $6.25\text{ wks}$ | $6.0\text{ wks}$ | $285$ | $80$ |
| **hhs5** | HHS Region 5 (Chicago) | $100.0\%$ | $8.31\text{ wks}$ | $8.0\text{ wks}$ | $289$ | $46$ |
| **hhs6** | HHS Region 6 (Dallas) | $100.0\%$ | $8.08\text{ wks}$ | $7.0\text{ wks}$ | $295$ | $38$ |
| **hhs7** | HHS Region 7 (Kansas City) | $100.0\%$ | $9.46\text{ wks}$ | $9.0\text{ wks}$ | $307$ | $58$ |
| **hhs8** | HHS Region 8 (Denver) | $100.0\%$ | $6.08\text{ wks}$ | $5.0\text{ wks}$ | $272$ | $36$ |
| **hhs9** | HHS Region 9 (San Francisco) | $76.9\%$ | $5.30\text{ wks}$ | $5.0\text{ wks}$ | $203$ | $34$ |
| **hhs10** | HHS Region 10 (Seattle) | $100.0\%$ | $6.38\text{ wks}$ | $5.0\text{ wks}$ | $261$ | $36$ |
| **Macro Total** | **All 143 Jurisdiction-Seasons** | **$97.2\%$** | **$6.67\text{ wks}$** | **$6.0\text{ wks}$** | **$3,037$** | **$482$** |

### 5. Key Epidemiological Insights & Corroboration of Phase 3
1. **Actionable Advance Warning**: Across all non-COVID surveillance seasons, the system successfully detects impending epidemic surges with an average advance notice of **$6.7$ to $7.4$ weeks** ($\approx 45$ to $52$ days) before outpatient and hospital crests.
2. **Corroboration of Spatial Lead-Lag (Phase 3)**: In the regional surveillance state matrix (`reports/figures/fig19_regional_early_warning_grid.png`), southern jurisdictions (HHS 4 Atlanta and HHS 6 Dallas) consistently enter Alert **1 to 2 weeks earlier** than northeastern jurisdictions (HHS 1 Boston and HHS 2 New York), directly validating the cross-correlation lag $+2$ discovery from Phase 3!
3. **Explicit COVID-19 Handling**: The 2020–2021 lockdown season was excluded from baseline estimation to avoid artificial threshold deflation. When evaluated on the backtest timeline, the system correctly produced **zero alerts** during the winter flu season (weeks 40 to 20), accurately capturing the historical suppression of influenza.

### 6. Phase 5 Generated Figures & Reports
- `reports/figures/fig16_dynamic_baseline_and_thresholds.png`: 2-panel chart showing multi-year Serfling baseline and zoomed persistence rule demonstration.
- `reports/figures/fig17_early_warning_timeline_national.png`: Multi-season timeline detailing exact lead time brackets ($\Delta t$ in weeks) across representative epidemic years.
- `reports/figures/fig18_backtesting_lead_time_distribution.png`: Boxplot and empirical density distribution of warning lead times across all 11 jurisdictions.
- `reports/figures/fig19_regional_early_warning_grid.png`: 2D surveillance state matrix heatmap displaying spatial epidemic wave progression from South to Northeast.
- `reports/early_warning_backtest_national.csv`: Detailed season-by-season metrics for US National series.
- `reports/early_warning_backtest_all_regions.csv`: Complete historical backtest records across all 143 jurisdiction-seasons.
- `reports/early_warning_summary_metrics.csv`: Aggregate comparative scoreboard across all 11 surveillance jurisdictions.

To run the Phase 5 pipeline:
```bash
python3 run_early_warning.py
```
Or review the interactive Jupyter notebook:
- `notebooks/05_early_warning_and_backtesting.ipynb`

---

## Phase 6: Interactive Streamlit Dashboard & Final Integration

Phase 6 delivers an interactive, executive-grade Streamlit web application (`app.py`) that brings together all data pipelines, decomposition analyses, diagnostic tests, statistical forecasts, and early-warning backtest results into an integrated decision-support interface.

### 1. Dashboard Architecture & Features
The dashboard is structured into 6 comprehensive tabs:
1. **📌 Surveillance Monitor & Executive Overview**:
   - **Jurisdiction & Horizon Selectors**: Select between US National and HHS Regions 1–10, and filter across 15 surveillance seasons.
   - **Live Surveillance Status**: Dynamic state badge (🟢 Normal, 🟡 Watch, 🔴 Alert), current % Weighted ILI, week-over-week $\Delta$, dynamic baseline level, 52-week peak, and average historical lead time.
   - **Interactive Surveillance Timeline**: Real-time trajectory with dynamic Serfling baseline, statistical threshold bands, and state markers.
   - **Surveillance & Medical Disclaimer**: Prominently displayed notice stating FluCast is an academic decision-support tool, not a medical diagnosis system.
2. **📈 Exploratory Analysis & Decomposition**:
   - Multi-year trajectory with shaded COVID-19 pandemic anomaly.
   - MMWR epidemiological week distributions across the 52-week cycle.
   - Robust 4-panel STL decomposition with variance contribution shares (Seasonal: $52.7\%$, Trend: $7.6\%$, Residual: $39.7\%$).
3. **🔬 Stationarity & Spatial Diagnostics**:
   - Detailed explanation and tabular decision matrix of the **Stationarity Paradox** (ADF vs. KPSS).
   - Seasonal double differencing formulation ($\nabla \nabla_{52} Y_t$).
   - Box-Jenkins ACF and PACF correlograms.
   - 11x11 Pearson cross-correlation matrix and lead-lag analysis showing southern regions (HHS 4/6) leading northeastern regions (HHS 1/2) by 2 weeks.
4. **🔮 Statistical Forecasting Models**:
   - 52-week out-of-sample forecast trajectories comparing Holt-Winters Damped Trend, Box-Jenkins $\text{SARIMA}(1,1,1)\times(0,1,1)_{52}$, Seasonal Naive, and Naive.
   - Stochastic prediction intervals ($80\%$ and $95\%$).
   - Comparative error scoreboard (MAE, MSE, RMSE, MFE Bias, Relative MAE).
   - 4-Panel residual diagnostics (normality, Q-Q, Ljung-Box test) and COVID-19 training sensitivity analysis.
5. **🚨 Early-Warning System & Historical Backtesting**:
   - Interactive dynamic seasonal baseline ($\mu(t)$) vs. fixed static threshold comparison.
   - Demonstration of the **Persistence Rule** ($k=2$ consecutive weeks $\ge \tau_{\text{alert}}$) eliminating holiday reporting spikes.
   - Tabular season-by-season backtest results detailing peaks, alert trigger weeks, and advance lead times.
   - Cross-regional lead time distributions (macro mean $= 6.7$ weeks, median $= 6.0$ weeks).
   - Surveillance state matrix heatmap displaying geographical wave progression.
6. **🎓 Methodology & Viva Defense Guide**:
   - End-to-end architectural workflow diagram.
   - Mathematical reference for every formula used across all 5 phases.
   - Top 10 B.Tech Viva Q&A with crisp, bulleted explanations for examiners.
   - Data provenance and integrity confirmation (0 synthetic records, 0 data leakage).

### 2. How to Launch the Dashboard

Ensure your virtual environment is activated, then run:

```bash
# Option A: Standard launch
streamlit run app.py

# Option B: Direct Python virtual environment invocation
.venv/bin/streamlit run app.py
```

Once launched, the dashboard will open in your browser at:
`http://localhost:8501`

---

## Final Project Directory Structure

```text
FluCast/
├── app.py                                   # Interactive Streamlit dashboard application (Phase 6)
├── run_pipeline.py                          # Phase 1: Data ingestion and cleaning pipeline
├── run_eda.py                               # Phase 2: Exploratory data analysis & STL decomposition
├── run_stationarity_analysis.py             # Phase 3: Stationarity (ADF/KPSS), ACF/PACF, & lead-lag
├── run_forecasting_evaluation.py            # Phase 4: Classical statistical forecasting & evaluation
├── run_early_warning.py                     # Phase 5: Dynamic baseline & historical backtesting
├── requirements.txt                         # Project dependencies
├── README.md                                # Comprehensive documentation across all 6 phases
│
├── .streamlit/                              # Streamlit local configuration
│   ├── config.toml                          # Port, headless mode, and UI settings
│   └── credentials.toml                     # Telemetry disablement
│
├── src/                                     # Modular Python source library
│   ├── __init__.py
│   ├── data_loader.py                       # CDC Delphi FluView API loader
│   ├── validation.py                        # Surveillance schema & continuity validation
│   ├── cleaning.py                          # Date normalization & COVID anomaly labeling
│   ├── mmwr.py                              # Epidemiological week utilities
│   ├── pipeline.py                          # End-to-end data pipeline orchestrator
│   ├── decomposition.py                     # Classical & robust STL decomposition
│   ├── time_series_stats.py                 # ADF, KPSS, differencing, variance analysis
│   ├── cross_correlation.py                 # Spatial correlation & lead-lag CCF analysis
│   ├── models.py                            # Naive, Seasonal Naive, Holt-Winters, SARIMA
│   ├── evaluation.py                        # Chronological split, metrics (MAE, RMSE), diagnostics
│   ├── early_warning.py                     # Dynamic Serfling baseline, persistence rule, backtesting
│   └── visualization.py                     # Publication-grade plotting routines (Figures 1–19)
│
├── data/
│   ├── raw/                                 # Untouched surveillance downloads
│   │   ├── cdc_ilinet_raw.json              # Raw Delphi Epidata JSON payload (3.3 MB)
│   │   └── cdc_ilinet_raw.csv               # Raw tabular extract (703 KB)
│   └── processed/                           # Validated & cleaned analytical datasets
│       ├── ilinet_cleaned.csv               # Primary analysis dataset (8,393 rows, 1.4 MB)
│       ├── ilinet_cleaned.parquet           # Optimized Parquet format (417 KB)
│       └── dataset_summary.json             # Dataset schema and integrity summary
│
├── notebooks/                               # Self-contained executed Jupyter notebooks
│   ├── 02_eda_and_decomposition.ipynb       # Phase 2 interactive notebook (5.8 MB)
│   ├── 03_stationarity_and_correlation.ipynb # Phase 3 interactive notebook (2.6 MB)
│   ├── 04_forecasting_models_and_evaluation.ipynb # Phase 4 interactive notebook (2.6 MB)
│   └── 05_early_warning_and_backtesting.ipynb # Phase 5 interactive notebook (3.8 MB)
│
├── tests/                                   # Automated unit test suite (27 passing tests)
│   ├── test_validation_and_cleaning.py      # Tests for schema, missing data, and continuity
│   ├── test_mmwr.py                         # Tests for MMWR week ordering and date conversions
│   ├── test_decomposition.py                # Tests for STL decomposition components
│   ├── test_stationarity.py                 # Tests for differencing and ADF/KPSS diagnostics
│   ├── test_forecasting.py                  # Tests for forecasting baselines, metrics, and models
│   └── test_early_warning.py                # Tests for Serfling baseline, persistence, and lead time
│
└── reports/                                 # Generated analytical reports & publication figures
    ├── data_quality_report.md               # Data validation and audit report
    ├── data_quality_report.json             # Machine-readable audit metrics
    ├── descriptive_statistics.csv           # Statistical profiling across variables
    ├── season_peaks_national.csv            # Historical seasonal peak values and dates
    ├── stl_variance_national.json           # STL variance decomposition proportions
    ├── adf_test_results.csv                 # ADF and KPSS test statistics across 11 regions
    ├── regional_cross_correlation.csv       # Pairwise regional Pearson correlation matrix
    ├── lead_lag_summary.csv                 # Summary of lead-lag offsets relative to National
    ├── model_comparison_national.csv        # Out-of-sample forecast scoreboard for National
    ├── model_comparison_all_regions.csv     # Model evaluation metrics across all 11 jurisdictions
    ├── residual_diagnostics.csv             # Ljung-Box test results and residual normality metrics
    ├── covid_sensitivity_comparison.csv     # Numerical sensitivity metrics for COVID masking
    ├── early_warning_backtest_national.csv  # Season-by-season backtest results for National
    ├── early_warning_backtest_all_regions.csv # Complete backtest records for 143 jurisdiction-seasons
    ├── early_warning_summary_metrics.csv    # Cross-regional early warning scoreboard
    └── figures/                             # 19 High-resolution publication charts (PNG, 300 DPI)
        ├── fig1_national_ili_trajectory.png
        ├── fig2_regional_grid.png
        ├── fig3_regional_comparison_selected.png
        ├── fig4_seasonal_overlay_national.png
        ├── fig5_mmwr_week_distribution.png
        ├── fig6_season_peak_comparison.png
        ├── fig7_stl_decomposition_national.png
        ├── fig8_stationarity_differencing.png
        ├── fig9_acf_pacf_diagnostics.png
        ├── fig10_regional_correlation_heatmap.png
        ├── fig11_lead_lag_cross_correlation.png
        ├── fig12_forecast_comparison_national.png
        ├── fig13_sarima_vs_holtwinters_regional.png
        ├── fig14_residual_diagnostics.png
        ├── fig15_covid_sensitivity_forecast.png
        ├── fig16_dynamic_baseline_and_thresholds.png
        ├── fig17_early_warning_timeline_national.png
        ├── fig18_backtesting_lead_time_distribution.png
        └── fig19_regional_early_warning_grid.png
```



