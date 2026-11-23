"""Publication-grade time-series visualization module for FluCast.

Generates comprehensive exploratory and diagnostic charts for Phase 2:
1. National surveillance trajectory with COVID-19 anomaly shading and peak callouts
2. 11-region comparative grid (US National + HHS Regions 1-10)
3. Geographic disparity comparison across representative regions
4. Aligned multi-season overlay (Week 40 through Week 39) with historical average
5. MMWR epidemiological week boxplot distributions
6. Peak magnitude and peak timing cross-season comparison
7. 4-panel STL decomposition (Observed, Trend, Seasonal, Residual)
"""

from pathlib import Path
from typing import List, Optional
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.tsa.seasonal import DecomposeResult

# Apply clean, publication-ready academic plotting style
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8


def plot_national_ili_trajectory(
    df: pd.DataFrame,
    save_path: Optional[str] = "reports/figures/fig1_national_ili_trajectory.png",
) -> plt.Figure:
    """Plots the historical US National % Weighted ILI trajectory (2010-2025)."""
    nat = df[df["region_code"] == "nat"].copy()
    nat["week_end"] = pd.to_datetime(nat["week_end"])
    nat = nat.sort_values("week_end")

    fig, ax = plt.subplots(figsize=(14, 6), dpi=300)

    # Main time series line
    ax.plot(
        nat["week_end"],
        nat["weighted_ili"],
        color="#1f77b4",
        linewidth=1.8,
        label="US National % Weighted ILI",
    )

    # Typical summer baseline reference line (~1.5%)
    ax.axhline(
        1.5,
        color="#2ca02c",
        linestyle="--",
        linewidth=1.2,
        alpha=0.7,
        label="Typical Summer Baseline (~1.5%)",
    )

    # Shade COVID-19 pandemic anomaly period (2020 W12 to 2021 W39)
    covid_mask = nat["is_covid_anomaly"]
    if covid_mask.any():
        covid_start = nat.loc[covid_mask, "week_end"].min()
        covid_end = nat.loc[covid_mask, "week_end"].max()
        ax.axvspan(
            covid_start,
            covid_end,
            color="#d62728",
            alpha=0.12,
            label="COVID-19 Anomaly Period (Lockdowns / Masking)",
        )
        ax.text(
            covid_start + (covid_end - covid_start) / 2,
            6.5,
            "COVID-19 Anomaly\n(Historical Suppression)",
            color="#a81d1e",
            fontsize=9,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#d62728", alpha=0.9),
        )

    # Annotate key historical seasons
    # 2017-2018 Severe season peak
    s1718 = nat[(nat["season"] == "2017-2018")]
    if not s1718.empty:
        peak_1718 = s1718.loc[s1718["weighted_ili"].idxmax()]
        ax.annotate(
            f"2017–2018 Severe Peak\n({peak_1718['weighted_ili']:.2f}%)",
            xy=(peak_1718["week_end"], peak_1718["weighted_ili"]),
            xytext=(peak_1718["week_end"] - pd.Timedelta(days=180), peak_1718["weighted_ili"] + 0.8),
            arrowprops=dict(facecolor="#333333", arrowstyle="->", lw=1),
            fontsize=8.5,
            fontweight="bold",
        )

    # 2022-2023 Early surge season peak
    s2223 = nat[(nat["season"] == "2022-2023")]
    if not s2223.empty:
        peak_2223 = s2223.loc[s2223["weighted_ili"].idxmax()]
        ax.annotate(
            f"2022–2023 Early Surge\n({peak_2223['weighted_ili']:.2f}%)",
            xy=(peak_2223["week_end"], peak_2223["weighted_ili"]),
            xytext=(peak_2223["week_end"] + pd.Timedelta(days=60), peak_2223["weighted_ili"] + 0.5),
            arrowprops=dict(facecolor="#333333", arrowstyle="->", lw=1),
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_title(
        "FluCast: Historical US National Influenza-Like Illness (% Weighted ILI, 2010–2025)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Surveillance Year", fontsize=11, fontweight="bold")
    ax.set_ylabel("% Weighted ILI (Outpatient Visits)", fontsize=11, fontweight="bold")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_minor_locator(mdates.YearLocator(1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylim(0, max(nat["weighted_ili"]) * 1.15)
    ax.legend(loc="upper left", frameon=True, fontsize=9.5)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
    return fig


def plot_all_regions_grid(
    df: pd.DataFrame,
    save_path: Optional[str] = "reports/figures/fig2_regional_grid.png",
) -> plt.Figure:
    """Creates an 11-panel faceted grid showing trajectories for US National + HHS 1-10."""
    regions_order = [
        "nat", "hhs1", "hhs2", "hhs3",
        "hhs4", "hhs5", "hhs6", "hhs7",
        "hhs8", "hhs9", "hhs10",
    ]
    df_plot = df.copy()
    df_plot["week_end"] = pd.to_datetime(df_plot["week_end"])

    fig, axes = plt.subplots(4, 3, figsize=(16, 12), sharex=True, sharey=True, dpi=300)
    axes = axes.flatten()

    for i, reg in enumerate(regions_order):
        ax = axes[i]
        sub = df_plot[df_plot["region_code"] == reg].sort_values("week_end")
        reg_title = sub["region_name"].iloc[0] if not sub.empty else reg

        # Plot regional trajectory
        color = "#1f77b4" if reg == "nat" else "#3366cc"
        ax.plot(sub["week_end"], sub["weighted_ili"], color=color, linewidth=1.1)

        # Highlight COVID anomaly
        covid_mask = sub["is_covid_anomaly"]
        if covid_mask.any():
            ax.axvspan(
                sub.loc[covid_mask, "week_end"].min(),
                sub.loc[covid_mask, "week_end"].max(),
                color="#d62728",
                alpha=0.1,
            )

        ax.set_title(reg_title, fontsize=10, fontweight="bold", pad=4)
        ax.grid(True, linestyle=":", alpha=0.6)
        if i % 3 == 0:
            ax.set_ylabel("% ILI", fontsize=9)
        if i >= 8:
            ax.xaxis.set_major_locator(mdates.YearLocator(4))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("'%y"))
            ax.set_xlabel("Year", fontsize=9)

    # Hide unused 12th panel
    axes[11].axis("off")

    fig.suptitle(
        "FluCast: Comparative Regional Surveillance Grid (US National & HHS Regions 1–10)",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
    return fig


def plot_selected_regions_comparison(
    df: pd.DataFrame,
    selected_regions: Optional[List[str]] = None,
    save_path: Optional[str] = "reports/figures/fig3_regional_comparison_selected.png",
) -> plt.Figure:
    """Plots comparative trajectories for selected regions showing geographic disparities."""
    if selected_regions is None:
        # National + Southeast (HHS 4) + Northeast (HHS 1) + South Central (HHS 6) + West (HHS 9)
        selected_regions = ["nat", "hhs4", "hhs1", "hhs6", "hhs9"]

    df_plot = df[df["region_code"].isin(selected_regions)].copy()
    df_plot["week_end"] = pd.to_datetime(df_plot["week_end"])

    color_palette = {
        "nat": "#111111",   # Black (benchmark)
        "hhs4": "#d62728",  # Red (Southeast / Atlanta)
        "hhs6": "#ff7f0e",  # Orange (South Central / Dallas)
        "hhs1": "#1f77b4",  # Blue (Northeast / Boston)
        "hhs9": "#2ca02c",  # Green (West / San Francisco)
    }

    fig, ax = plt.subplots(figsize=(14, 6), dpi=300)

    for reg in selected_regions:
        sub = df_plot[df_plot["region_code"] == reg].sort_values("week_end")
        reg_label = sub["region_name"].iloc[0] if not sub.empty else reg
        lw = 2.2 if reg == "nat" else 1.4
        alpha = 1.0 if reg == "nat" else 0.85
        ax.plot(
            sub["week_end"],
            sub["weighted_ili"],
            label=reg_label,
            color=color_palette.get(reg, None),
            linewidth=lw,
            alpha=alpha,
        )

    ax.set_title(
        "FluCast: Cross-Regional Trajectory Disparities Across Representative US Regions",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Surveillance Year", fontsize=11, fontweight="bold")
    ax.set_ylabel("% Weighted ILI", fontsize=11, fontweight="bold")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper left", frameon=True, fontsize=9.5)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
    return fig


def plot_seasonal_overlay(
    df: pd.DataFrame,
    region_code: str = "nat",
    save_path: Optional[str] = "reports/figures/fig4_seasonal_overlay_national.png",
) -> plt.Figure:
    """Overlays seasonal curves aligned from MMWR Week 40 through Week 39 of the next year."""
    sub = df[df["region_code"] == region_code].copy()

    # Map MMWR week to relative seasonal week (Week 40 = Rel 1, Week 52 = Rel 13, Week 1 = Rel 14...)
    def to_relative_week(w: int) -> int:
        if w >= 40:
            return w - 39
        else:
            return w + 13

    sub["rel_week"] = sub["week"].apply(to_relative_week)

    fig, ax = plt.subplots(figsize=(13, 6.5), dpi=300)

    # Compute mean seasonal trajectory (excluding COVID anomaly season 2020-2021)
    non_covid = sub[sub["season"] != "2020-2021"]
    mean_trajectory = non_covid.groupby("rel_week")["weighted_ili"].mean()

    # Plot all individual seasons
    seasons = sorted(sub["season"].unique())
    for s in seasons:
        s_data = sub[sub["season"] == s].sort_values("rel_week")
        if s == "2020-2021":
            # Distinctly style COVID anomaly season
            ax.plot(
                s_data["rel_week"],
                s_data["weighted_ili"],
                color="#7f7f7f",
                linestyle="--",
                linewidth=1.8,
                label="2020–2021 (COVID Anomaly)",
            )
        elif s == "2017-2018":
            # Highlight severe season
            ax.plot(
                s_data["rel_week"],
                s_data["weighted_ili"],
                color="#d62728",
                linewidth=2.2,
                label="2017–2018 (Severe Season)",
            )
        elif s == "2022-2023":
            # Highlight early surge
            ax.plot(
                s_data["rel_week"],
                s_data["weighted_ili"],
                color="#ff7f0e",
                linewidth=2.0,
                label="2022–2023 (Early Surge)",
            )
        else:
            ax.plot(
                s_data["rel_week"],
                s_data["weighted_ili"],
                color="#aec7e8",
                linewidth=1.0,
                alpha=0.65,
            )

    # Plot historical mean benchmark
    ax.plot(
        mean_trajectory.index,
        mean_trajectory.values,
        color="#000000",
        linewidth=2.8,
        label="Historical Seasonal Mean (excl. 2020–21)",
    )

    # Set X-axis tick labels to show actual calendar MMWR weeks
    tick_rel = [1, 5, 9, 14, 18, 22, 27, 31, 36, 40, 44, 48, 52]
    tick_labels = [
        "W40\n(Oct)", "W44\n(Nov)", "W48\n(Dec)", "W01\n(Jan)",
        "W05\n(Feb)", "W09\n(Mar)", "W14\n(Apr)", "W18\n(May)",
        "W23\n(Jun)", "W27\n(Jul)", "W31\n(Aug)", "W35\n(Sep)", "W39\n(Sep)",
    ]
    ax.set_xticks(tick_rel)
    ax.set_xticklabels(tick_labels, fontsize=9)

    reg_name = sub["region_name"].iloc[0] if not sub.empty else region_code
    ax.set_title(
        f"FluCast: Annual Seasonal Cycle Overlay — {reg_name} (Aligned Weeks 40 to 39)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Surveillance Week & Month", fontsize=11, fontweight="bold")
    ax.set_ylabel("% Weighted ILI", fontsize=11, fontweight="bold")
    ax.legend(loc="upper right", frameon=True, fontsize=9.5)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
    return fig


def plot_mmwr_week_distribution(
    df: pd.DataFrame,
    region_code: str = "nat",
    save_path: Optional[str] = "reports/figures/fig5_mmwr_week_distribution.png",
) -> plt.Figure:
    """Creates a boxplot distribution of % Weighted ILI by MMWR Week (1 to 53)."""
    sub = df[(df["region_code"] == region_code) & (df["season"] != "2020-2021")].copy()

    fig, ax = plt.subplots(figsize=(15, 6), dpi=300)

    # Order weeks from Autumn to Spring/Summer: Week 40 to 52, then 1 to 39
    week_order = list(range(40, 53)) + [53] + list(range(1, 40))
    # Filter only available weeks
    avail_order = [w for w in week_order if w in sub["week"].values]

    sns.boxplot(
        x="week",
        y="weighted_ili",
        data=sub,
        order=avail_order,
        color="#9ecae1",
        fliersize=2.5,
        ax=ax,
    )

    # Annotate epidemic window vs baseline window
    ax.axvspan(-0.5, 12.5, color="#ff9896", alpha=0.15)
    ax.axvspan(12.5, 23.5, color="#d62728", alpha=0.15)
    ax.axvspan(23.5, 33.5, color="#ffbb78", alpha=0.15)
    ax.axvspan(33.5, len(avail_order) - 0.5, color="#98df8a", alpha=0.15)

    ax.text(6, max(sub["weighted_ili"]) * 0.9, "Autumn Onset\n(Weeks 40–52)", ha="center", fontsize=9, fontweight="bold")
    ax.text(18, max(sub["weighted_ili"]) * 0.9, "Winter Peak Window\n(Weeks 1–10)", ha="center", fontsize=9, fontweight="bold", color="#a81d1e")
    ax.text(28, max(sub["weighted_ili"]) * 0.9, "Spring Decline\n(Weeks 11–20)", ha="center", fontsize=9, fontweight="bold")
    ax.text(42, max(sub["weighted_ili"]) * 0.9, "Summer Baseline\n(Weeks 21–39)", ha="center", fontsize=9, fontweight="bold", color="#2ca02c")

    reg_name = sub["region_name"].iloc[0] if not sub.empty else region_code
    ax.set_title(
        f"FluCast: Distribution of % Weighted ILI Across MMWR Epidemiological Weeks ({reg_name})",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("MMWR Surveillance Week (Chronologically Ordered: Autumn -> Winter -> Summer)", fontsize=11, fontweight="bold")
    ax.set_ylabel("% Weighted ILI", fontsize=11, fontweight="bold")
    plt.xticks(fontsize=8, rotation=45)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
    return fig


def plot_season_peak_comparison(
    peaks_df: pd.DataFrame,
    save_path: Optional[str] = "reports/figures/fig6_season_peak_comparison.png",
) -> plt.Figure:
    """Creates a 2-panel chart comparing peak intensity (% ILI) and peak week across seasons."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), sharex=True, dpi=300)

    color_map = {
        "Severe / High": "#d62728",
        "Moderate": "#ff7f0e",
        "Mild": "#2ca02c",
        "Pandemic Anomaly (Suppressed)": "#7f7f7f",
    }
    bar_colors = [color_map.get(cat, "#1f77b4") for cat in peaks_df["severity_category"]]

    # Panel 1: Peak Magnitude
    bars = ax1.bar(peaks_df["season"], peaks_df["peak_weighted_ili"], color=bar_colors, width=0.6, edgecolor="#333333", linewidth=0.7)
    ax1.set_ylabel("Peak % Weighted ILI", fontsize=11, fontweight="bold")
    ax1.set_title("FluCast: Peak Magnitude and Epidemic Timing Across 15 Surveillance Seasons", fontsize=13, fontweight="bold", pad=10)
    ax1.grid(True, linestyle=":", alpha=0.6)

    # Value labels on top of bars
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2.0, height + 0.15, f"{height:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Legend for severity
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#d62728", edgecolor="#333", label="Severe / High (Peak >= 6.0%)"),
        Patch(facecolor="#ff7f0e", edgecolor="#333", label="Moderate (3.5% <= Peak < 6.0%)"),
        Patch(facecolor="#2ca02c", edgecolor="#333", label="Mild (Peak < 3.5%)"),
        Patch(facecolor="#7f7f7f", edgecolor="#333", label="Pandemic Anomaly (Suppressed)"),
    ]
    ax1.legend(handles=legend_elements, loc="upper left", fontsize=9, frameon=True)

    # Panel 2: Peak MMWR Week
    ax2.plot(peaks_df["season"], peaks_df["peak_mmwr_week"], marker="o", color="#1f77b4", linewidth=1.8, markersize=7)
    ax2.set_ylabel("Peak MMWR Week", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Influenza Surveillance Season", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.6)

    # Annotate weeks on points
    for idx, row in peaks_df.iterrows():
        ax2.text(row["season"], row["peak_mmwr_week"] + 0.8, f"W{row['peak_mmwr_week']:02d}", ha="center", fontsize=8)

    plt.xticks(rotation=45, ha="right", fontsize=9.5)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
    return fig


def plot_stl_decomposition(
    decomp: DecomposeResult,
    variance_info: dict,
    title: str = "US National % Weighted ILI",
    save_path: Optional[str] = "reports/figures/fig7_stl_decomposition_national.png",
) -> plt.Figure:
    """Plots the 4-panel STL decomposition (Observed, Trend, Seasonal, Residual)."""
    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True, dpi=300)

    # Panel 1: Observed
    axes[0].plot(decomp.observed.index, decomp.observed, color="#111111", linewidth=1.4)
    axes[0].set_ylabel("Observed", fontsize=10, fontweight="bold")
    axes[0].set_title(
        f"FluCast: Seasonal and Trend Decomposition using Loess (STL) — {title}\n"
        f"[Variance Contribution: Trend={variance_info['pct_trend']}%, "
        f"Seasonal={variance_info['pct_seasonal']}%, Residual={variance_info['pct_residual']}%]",
        fontsize=12,
        fontweight="bold",
        pad=8,
    )

    # Panel 2: Trend
    axes[1].plot(decomp.trend.index, decomp.trend, color="#d62728", linewidth=1.8)
    axes[1].set_ylabel("Trend-Cycle", fontsize=10, fontweight="bold")

    # Panel 3: Seasonal
    axes[2].plot(decomp.seasonal.index, decomp.seasonal, color="#1f77b4", linewidth=1.2)
    axes[2].set_ylabel("Seasonal (Period=52)", fontsize=10, fontweight="bold")

    # Panel 4: Residual
    axes[3].plot(decomp.resid.index, decomp.resid, color="#2ca02c", linewidth=1.0)
    axes[3].axhline(0, color="#666666", linestyle="--", linewidth=0.8)
    axes[3].set_ylabel("Residual", fontsize=10, fontweight="bold")
    axes[3].set_xlabel("Surveillance Date", fontsize=11, fontweight="bold")

    for ax in axes:
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
    return fig


def plot_differencing_comparison(
    raw_series: pd.Series,
    diff1: pd.Series,
    diff_seas: pd.Series,
    diff_both: pd.Series,
    save_path: Optional[str] = "reports/figures/fig8_stationarity_differencing.png",
) -> plt.Figure:
    """Plots 4-panel comparison of Raw, First-differenced, Seasonal-differenced, and Double-differenced series."""
    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True, dpi=300)

    # 1. Raw
    axes[0].plot(raw_series.index, raw_series, color="#111111", linewidth=1.3)
    axes[0].set_ylabel("Raw (% ILI)", fontsize=10, fontweight="bold")
    axes[0].set_title(
        f"1. Raw Series (d=0, D=0) — Variance: {raw_series.var():.4f} (Non-Stationary Periodic Wave)",
        fontsize=11,
        fontweight="bold",
        loc="left",
    )

    # 2. First Difference (d=1, D=0)
    axes[1].plot(diff1.index, diff1, color="#1f77b4", linewidth=1.1)
    axes[1].axhline(0, color="#666666", linestyle="--", linewidth=0.8)
    axes[1].set_ylabel("∇ y_t", fontsize=10, fontweight="bold")
    axes[1].set_title(
        f"2. First Differencing (d=1, D=0) — Variance: {diff1.var():.4f} (Removes Level Drift, Retains Annual Spikes)",
        fontsize=11,
        fontweight="bold",
        loc="left",
    )

    # 3. Seasonal Difference (d=0, D=1, s=52)
    axes[2].plot(diff_seas.index, diff_seas, color="#ff7f0e", linewidth=1.1)
    axes[2].axhline(0, color="#666666", linestyle="--", linewidth=0.8)
    axes[2].set_ylabel("∇_52 y_t", fontsize=10, fontweight="bold")
    axes[2].set_title(
        f"3. Seasonal Differencing (d=0, D=1, s=52) — Variance: {diff_seas.var():.4f} (Eliminates Annual Cycle)",
        fontsize=11,
        fontweight="bold",
        loc="left",
    )

    # 4. Double Difference (d=1, D=1, s=52)
    axes[3].plot(diff_both.index, diff_both, color="#2ca02c", linewidth=1.0)
    axes[3].axhline(0, color="#666666", linestyle="--", linewidth=0.8)
    axes[3].set_ylabel("∇ ∇_52 y_t", fontsize=10, fontweight="bold")
    axes[3].set_xlabel("Surveillance Date", fontsize=11, fontweight="bold")
    axes[3].set_title(
        f"4. First + Seasonal Differencing (d=1, D=1, s=52) — Variance: {diff_both.var():.4f} (Stationary Residual Noise)",
        fontsize=11,
        fontweight="bold",
        loc="left",
    )

    for ax in axes:
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.suptitle(
        "FluCast: Time-Series Stationarity Transformations & Differencing Comparison",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
    return fig


def plot_acf_pacf_grid(
    raw_series: pd.Series,
    diff_series: pd.Series,
    max_lags: int = 60,
    save_path: Optional[str] = "reports/figures/fig9_acf_pacf_diagnostics.png",
) -> plt.Figure:
    """Plots a 4-panel diagnostic grid of ACF and PACF for Raw vs Differenced series."""
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

    fig, axes = plt.subplots(2, 2, figsize=(15, 9), dpi=300)

    # 1. Raw ACF
    plot_acf(raw_series.dropna(), lags=max_lags, ax=axes[0, 0], title="Raw Series — Autocorrelation (ACF)", color="#1f77b4", auto_ylims=True)
    axes[0, 0].axvline(52, color="#d62728", linestyle="--", alpha=0.7, label="Annual Lag 52")
    axes[0, 0].legend(loc="upper right", fontsize=8.5)
    axes[0, 0].set_xlabel("Lag (Weeks)", fontsize=9.5)
    axes[0, 0].set_ylabel("ACF", fontsize=9.5)

    # 2. Raw PACF
    plot_pacf(raw_series.dropna(), lags=max_lags, ax=axes[0, 1], title="Raw Series — Partial Autocorrelation (PACF)", color="#1f77b4", method="ywm", auto_ylims=True)
    axes[0, 1].set_xlabel("Lag (Weeks)", fontsize=9.5)
    axes[0, 1].set_ylabel("PACF", fontsize=9.5)

    # 3. Differenced ACF (d=1, D=1)
    plot_acf(diff_series.dropna(), lags=max_lags, ax=axes[1, 0], title="Differenced Series (d=1, D=1) — ACF", color="#2ca02c", auto_ylims=True)
    axes[1, 0].axvline(52, color="#d62728", linestyle="--", alpha=0.7, label="Seasonal Lag 52 (Cutoff)")
    axes[1, 0].legend(loc="upper right", fontsize=8.5)
    axes[1, 0].set_xlabel("Lag (Weeks)", fontsize=9.5)
    axes[1, 0].set_ylabel("ACF", fontsize=9.5)

    # 4. Differenced PACF (d=1, D=1)
    plot_pacf(diff_series.dropna(), lags=max_lags, ax=axes[1, 1], title="Differenced Series (d=1, D=1) — PACF", color="#2ca02c", method="ywm", auto_ylims=True)
    axes[1, 1].set_xlabel("Lag (Weeks)", fontsize=9.5)
    axes[1, 1].set_ylabel("PACF", fontsize=9.5)

    for row in axes:
        for ax in row:
            ax.grid(True, linestyle=":", alpha=0.6)

    fig.suptitle(
        "FluCast: Autocorrelation (ACF) & Partial Autocorrelation (PACF) Diagnostics (Box-Jenkins Analysis)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
    return fig


def plot_regional_correlation_heatmap(
    corr_matrix: pd.DataFrame,
    save_path: Optional[str] = "reports/figures/fig10_regional_correlation_heatmap.png",
) -> plt.Figure:
    """Plots annotated correlation heatmap across all 11 surveillance jurisdictions."""
    labels_map = {
        "nat": "US National",
        "hhs1": "R1 Boston",
        "hhs2": "R2 New York",
        "hhs3": "R3 Phila",
        "hhs4": "R4 Atlanta",
        "hhs5": "R5 Chicago",
        "hhs6": "R6 Dallas",
        "hhs7": "R7 Kansas",
        "hhs8": "R8 Denver",
        "hhs9": "R9 SF",
        "hhs10": "R10 Seattle",
    }
    plot_labels = [labels_map.get(c, c) for c in corr_matrix.columns]

    fig, ax = plt.subplots(figsize=(10, 8.5), dpi=300)

    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        vmin=0.6,
        vmax=1.0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8, "label": "Pearson Correlation (r)"},
        xticklabels=plot_labels,
        yticklabels=plot_labels,
        ax=ax,
    )

    ax.set_title(
        "FluCast: Cross-Regional Correlation Matrix (Contemporaneous Synchrony)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    plt.xticks(rotation=45, ha="right", fontsize=9.5)
    plt.yticks(rotation=0, fontsize=9.5)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
    return fig


def plot_lead_lag_ccf_curves(
    ccf_dict: dict,
    save_path: Optional[str] = "reports/figures/fig11_lead_lag_cross_correlation.png",
) -> plt.Figure:
    """Plots cross-correlation curves across lead/lag offsets for key regional pairs."""
    fig, ax = plt.subplots(figsize=(12, 6), dpi=300)

    color_palette = ["#d62728", "#ff7f0e", "#1f77b4", "#2ca02c", "#9467bd"]

    sample_ccf = next(iter(ccf_dict.values()))
    lags = sample_ccf["lag"].tolist()

    for i, (pair_name, ccf_df) in enumerate(ccf_dict.items()):
        color = color_palette[i % len(color_palette)]
        ax.plot(
            ccf_df["lag"],
            ccf_df["cross_correlation"],
            marker="o",
            markersize=5,
            linewidth=1.8,
            label=pair_name,
            color=color,
        )
        best_row = ccf_df.loc[ccf_df["cross_correlation"].idxmax()]
        opt_lag = int(best_row["lag"])
        best_val = float(best_row["cross_correlation"])
        ax.scatter([opt_lag], [best_val], s=90, color=color, zorder=5, edgecolors="#111111")
        ax.annotate(
            f"Peak: Lag {opt_lag:+d}w\n(r={best_val:.3f})",
            xy=(opt_lag, best_val),
            xytext=(opt_lag, best_val + 0.025),
            ha="center",
            fontsize=8,
            fontweight="bold",
        )

    ax.axvline(0, color="#666666", linestyle="--", linewidth=1.0, alpha=0.7, label="Synchronous (Lag 0)")
    ax.set_title(
        "FluCast: Cross-Correlation Function (CCF) & Lead-Lag Analysis Across Key Surveillance Pairs",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Lag Offset in Weeks (Positive Lag = First Region Leads Second Region)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Cross-Correlation Coefficient", fontsize=11, fontweight="bold")
    ax.set_xticks(range(min(lags), max(lags) + 1))
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower center", frameon=True, fontsize=9.5)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
    return fig


def plot_forecast_comparison(
    test: pd.Series,
    predictions: dict,
    title: str = "US National Out-of-Sample Forecast (2023–2024 Season)",
    save_path: Optional[str] = "reports/figures/fig12_forecast_comparison_national.png",
) -> plt.Figure:
    """Plots actual test observations against multi-model forecasts over the 52-week horizon."""
    fig, ax = plt.subplots(figsize=(14, 6.5), dpi=300)

    # Actual test ground truth
    ax.plot(test.index, test, color="#000000", linewidth=2.4, label="Actual Ground Truth (% Weighted ILI)", zorder=5)

    color_palette = {
        "Naive": "#999999",
        "Seasonal_Naive": "#8c564b",
        "Holt_Winters": "#2ca02c",
        "SARIMA(1,1,1)(0,1,1)": "#d62728",
        "SARIMA(2,1,1)(1,1,1)": "#1f77b4",
        "SARIMA(1,1,0)(0,1,1)": "#ff7f0e",
        "XGBoost": "#9467bd",
    }
    line_styles = {
        "Naive": ":",
        "Seasonal_Naive": "--",
        "Holt_Winters": "-",
        "SARIMA(1,1,1)(0,1,1)": "-",
        "SARIMA(2,1,1)(1,1,1)": "-.",
        "SARIMA(1,1,0)(0,1,1)": ":",
        "XGBoost": "-.",
    }

    for name, pred in predictions.items():
        color = color_palette.get(name, "#333333")
        ls = line_styles.get(name, "-")
        lw = 2.0 if "Holt" in name or "(1,1,1)(0,1,1)" in name or "XGBoost" in name else 1.4
        ax.plot(test.index, pred, label=name, color=color, linestyle=ls, linewidth=lw, alpha=0.9)

    ax.set_title(f"FluCast: Out-of-Sample Forecasting Model Comparison — {title}", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Surveillance Week (Chronological Test Horizon)", fontsize=11, fontweight="bold")
    ax.set_ylabel("% Weighted ILI", fontsize=11, fontweight="bold")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", frameon=True, fontsize=9.5)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
    return fig


def plot_xgboost_vs_classical_comparison(
    test: pd.Series,
    predictions: dict,
    feature_importances: Optional[pd.Series] = None,
    save_path: Optional[str] = "reports/figures/fig20_xgboost_vs_classical.png",
) -> plt.Figure:
    """Plots a 2-panel comparison: Out-of-sample forecast trajectories and XGBoost feature importance."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.5), dpi=300, gridspec_kw={"width_ratios": [1.2, 0.8]})

    # Panel 1: Forecast trajectories
    ax1.plot(test.index, test, color="#000000", linewidth=2.5, label="Actual Ground Truth", zorder=5)

    key_models = ["XGBoost", "Holt_Winters", "SARIMA(1,1,1)(0,1,1)", "Seasonal_Naive"]
    palette = {
        "XGBoost": ("#9467bd", "-.", 2.2),
        "Holt_Winters": ("#2ca02c", "-", 2.0),
        "SARIMA(1,1,1)(0,1,1)": ("#d62728", "--", 1.8),
        "Seasonal_Naive": ("#8c564b", ":", 1.5),
    }

    for name in key_models:
        if name in predictions:
            col, ls, lw = palette[name]
            ax1.plot(test.index, predictions[name], label=name, color=col, linestyle=ls, linewidth=lw, alpha=0.9)

    ax1.set_title("Out-of-Sample Forecast: XGBoost vs Classical Models (2023–2024)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Date", fontsize=10, fontweight="bold")
    ax1.set_ylabel("% Weighted ILI", fontsize=10, fontweight="bold")
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", frameon=True, fontsize=9)

    # Panel 2: Feature Importances
    if feature_importances is not None:
        sorted_fi = feature_importances.sort_values(ascending=True)
        y_pos = np.arange(len(sorted_fi))
        ax2.barh(y_pos, sorted_fi.values, color="#9467bd", edgecolor="#333", alpha=0.85)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(sorted_fi.index, fontsize=9)
        ax2.set_xlabel("Relative Importance (Normalized Gain / Weight)", fontsize=10, fontweight="bold")
        ax2.set_title("XGBoost Top Predictive Features", fontsize=11, fontweight="bold")
        ax2.grid(True, linestyle=":", alpha=0.6, axis="x")
        for i, v in enumerate(sorted_fi.values):
            ax2.text(v + 0.005, i, f"{v*100:.1f}%", va="center", fontsize=8)

    fig.suptitle("FluCast: Advanced Model (XGBoost) Integration and Performance Evaluation", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
    return fig


def plot_regional_forecast_grid(
    df: pd.DataFrame,
    all_predictions: dict,
    selected_regions: Optional[list] = None,
    save_path: Optional[str] = "reports/figures/fig13_sarima_vs_holtwinters_regional.png",
) -> plt.Figure:
    """Plots a 4-panel grid comparing Actual vs Holt-Winters vs SARIMA across representative regions."""
    if selected_regions is None:
        selected_regions = ["nat", "hhs1", "hhs4", "hhs6"]

    fig, axes = plt.subplots(2, 2, figsize=(16, 9), sharex=True, dpi=300)
    axes = axes.flatten()

    for i, reg in enumerate(selected_regions):
        ax = axes[i]
        sub = df[df["region_code"] == reg].sort_values("week_end")
        series = sub.set_index(pd.to_datetime(sub["week_end"]))["weighted_ili"].asfreq("W-SAT")
        test = series.loc["2023-10-07":"2024-09-28"]
        preds = all_predictions.get(reg, {})

        ax.plot(test.index, test, color="#111111", linewidth=2.0, label="Actual Test Data")
        if "Holt_Winters" in preds:
            ax.plot(test.index, preds["Holt_Winters"], color="#2ca02c", linewidth=1.6, label="Holt-Winters")
        if "SARIMA(1,1,1)(0,1,1)" in preds:
            ax.plot(test.index, preds["SARIMA(1,1,1)(0,1,1)"], color="#d62728", linestyle="--", linewidth=1.6, label="SARIMA(1,1,1)(0,1,1)")
        if "XGBoost" in preds:
            ax.plot(test.index, preds["XGBoost"], color="#9467bd", linestyle="-.", linewidth=1.6, label="XGBoost")

        reg_name = sub["region_name"].iloc[0] if not sub.empty else reg
        ax.set_title(f"{reg_name}", fontsize=11, fontweight="bold", pad=6)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.set_ylabel("% Weighted ILI", fontsize=9.5)
        if i >= 2:
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
            ax.set_xlabel("Date", fontsize=9.5)
        if i == 0:
            ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.suptitle(
        "FluCast: Out-of-Sample Forecasts Across Key Geographical Jurisdictions (2023–2024 Season)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
    return fig


def plot_residual_diagnostics(
    actual: pd.Series,
    predicted: pd.Series,
    model_name: str = "Holt-Winters",
    save_path: Optional[str] = "reports/figures/fig14_residual_diagnostics.png",
) -> plt.Figure:
    """Produces a 4-panel residual diagnostic visualization: Series, Histogram, Q-Q Plot, ACF."""
    from statsmodels.graphics.tsaplots import plot_acf
    from scipy import stats

    residuals = (actual - predicted).dropna()

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=300)

    # 1. Residual Time Series
    axes[0, 0].plot(residuals.index, residuals, color="#1f77b4", linewidth=1.4)
    axes[0, 0].axhline(0, color="#d62728", linestyle="--", linewidth=1.0)
    axes[0, 0].set_title(r"1. Residuals Over Time ($e_t = y_t - \hat{y}_t$)", fontsize=11, fontweight="bold")
    axes[0, 0].set_ylabel("Error (% ILI)", fontsize=9.5)
    axes[0, 0].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    axes[0, 0].xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))

    # 2. Histogram with KDE & Normal fit
    sns.histplot(residuals, kde=True, color="#2ca02c", stat="density", ax=axes[0, 1])
    mu, std = residuals.mean(), residuals.std()
    x_norm = np.linspace(residuals.min() - 0.2, residuals.max() + 0.2, 100)
    axes[0, 1].plot(x_norm, stats.norm.pdf(x_norm, mu, std), color="#d62728", linestyle="--", label=f"Normal Fit (μ={mu:.2f}, σ={std:.2f})")
    axes[0, 1].set_title("2. Residual Density & Normal Fit", fontsize=11, fontweight="bold")
    axes[0, 1].set_xlabel("Residual Error", fontsize=9.5)
    axes[0, 1].legend(loc="upper right", fontsize=8.5)

    # 3. Normal Q-Q Plot
    stats.probplot(residuals, dist="norm", plot=axes[1, 0])
    axes[1, 0].set_title("3. Normal Q-Q Plot", fontsize=11, fontweight="bold")
    axes[1, 0].get_lines()[0].set_color("#1f77b4")
    axes[1, 0].get_lines()[0].set_markersize(4.5)
    axes[1, 0].get_lines()[1].set_color("#d62728")

    # 4. Residual ACF
    plot_acf(residuals, lags=20, ax=axes[1, 1], title="4. Residual Autocorrelation (ACF)", color="#1f77b4", auto_ylims=True)
    axes[1, 1].set_xlabel("Lag (Weeks)", fontsize=9.5)
    axes[1, 1].set_ylabel("ACF", fontsize=9.5)

    for row in axes:
        for ax in row:
            ax.grid(True, linestyle=":", alpha=0.6)

    fig.suptitle(
        f"FluCast: Residual Diagnostics for Selected Best Model — {model_name}\n"
        f"[Mean={residuals.mean():.3f}, Std={residuals.std():.3f}, Skew={residuals.skew():.2f}, Kurtosis={residuals.kurtosis():.2f}]",
        fontsize=12,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
    return fig


def plot_covid_sensitivity_forecast(
    test: pd.Series,
    pred_full: pd.Series,
    pred_masked: pd.Series,
    save_path: Optional[str] = "reports/figures/fig15_covid_sensitivity_forecast.png",
) -> plt.Figure:
    """Visualizes comparison between Full-History SARIMA vs COVID-Masked SARIMA forecasts."""
    fig, ax = plt.subplots(figsize=(13, 6), dpi=300)

    ax.plot(test.index, test, color="#000000", linewidth=2.2, label="Actual Out-of-Sample Test (% ILI)")
    ax.plot(test.index, pred_full, color="#1f77b4", linewidth=1.8, linestyle="-", label="Full History SARIMA(1,1,1)x(0,1,1)")
    ax.plot(test.index, pred_masked, color="#d62728", linewidth=1.8, linestyle="--", label="COVID-Masked SARIMA (Kalman Filter)")

    ax.set_title(
        "FluCast: COVID-19 Historical Training Sensitivity Comparison on 2023–2024 Test Horizon",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Surveillance Date", fontsize=11, fontweight="bold")
    ax.set_ylabel("% Weighted ILI", fontsize=11, fontweight="bold")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", frameon=True, fontsize=9.5)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
    return fig


def plot_dynamic_baseline_and_thresholds(
    df_scored: pd.DataFrame,
    region_code: str = "nat",
    save_path: Optional[str] = "reports/figures/fig16_dynamic_baseline_and_thresholds.png",
) -> plt.Figure:
    """Produces a 2-panel chart illustrating the Dynamic Seasonal Baseline and Persistence Rule."""
    sub = df_scored[df_scored["region_code"] == region_code].copy()
    sub["week_end"] = pd.to_datetime(sub["week_end"])
    sub = sub.sort_values("week_end")
    region_name = sub["region_name"].iloc[0] if "region_name" in sub.columns else region_code

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), dpi=300, gridspec_kw={"height_ratios": [1.1, 1.0]})

    # --- Panel 1: Full Historical Multi-Year Trajectory (2010–2025) ---
    ax1.plot(sub["week_end"], sub["weighted_ili"], color="#111111", linewidth=1.5, label="Observed % Weighted ILI", zorder=3)
    ax1.plot(sub["week_end"], sub["baseline"], color="#0284c7", linewidth=1.8, linestyle="-", label="Dynamic Baseline (Serfling Harmonic μ(t))", zorder=2)
    ax1.plot(sub["week_end"], sub["watch_threshold"], color="#f59e0b", linewidth=1.6, linestyle="--", label="Watch Threshold (μ + 1.282σ, 90th pct)", zorder=2)
    ax1.plot(sub["week_end"], sub["alert_threshold"], color="#dc2626", linewidth=1.8, linestyle=":", label="Alert Threshold (μ + 1.645σ, 95th pct)", zorder=2)

    # Shaded threshold zones
    ax1.fill_between(sub["week_end"], sub["watch_threshold"], sub["alert_threshold"], color="#fef3c7", alpha=0.5, label="Watch Zone (Elevated Activity)")
    ax1.fill_between(sub["week_end"], sub["alert_threshold"], np.maximum(sub["weighted_ili"], sub["alert_threshold"]), color="#fee2e2", alpha=0.4, label="Alert Zone (Epidemic Surge)")

    # Highlight COVID-19 Anomaly
    covid_sub = sub[sub["is_covid_anomaly"]]
    if not covid_sub.empty:
        c_start = covid_sub["week_end"].min()
        c_end = covid_sub["week_end"].max()
        ax1.axvspan(c_start, c_end, color="#9ca3af", alpha=0.25, label="COVID-19 Anomaly (Excluded from Baseline)")

    ax1.set_title(
        f"FluCast: Dynamic Seasonal Baseline and Multi-Level Thresholds ({region_name})\n"
        r"[Iterative Harmonic Serfling Model with Trend: $\mu(t) = \beta_0 + \beta_1 t + \sum_{k=1}^2 (a_k \cos + b_k \sin)$]",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax1.set_ylabel("% Weighted ILI", fontsize=10.5, fontweight="bold")
    ax1.xaxis.set_major_locator(mdates.YearLocator(2))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper left", frameon=True, fontsize=8.5, ncol=3)

    # --- Panel 2: Zoomed-In View (Recent 3 Seasons: 2022–2025) with Persistence States ---
    zoom_start = pd.to_datetime("2022-09-01")
    zoom_sub = sub[sub["week_end"] >= zoom_start].copy()

    ax2.plot(zoom_sub["week_end"], zoom_sub["weighted_ili"], color="#334155", linewidth=1.8, zorder=2)
    ax2.plot(zoom_sub["week_end"], zoom_sub["baseline"], color="#0284c7", linewidth=1.6, linestyle="-", label="Dynamic Baseline", zorder=2)
    ax2.plot(zoom_sub["week_end"], zoom_sub["watch_threshold"], color="#f59e0b", linewidth=1.5, linestyle="--", label="Watch Threshold", zorder=2)
    ax2.plot(zoom_sub["week_end"], zoom_sub["alert_threshold"], color="#dc2626", linewidth=1.6, linestyle=":", label="Alert Threshold", zorder=2)

    # Plot colored state markers to demonstrate persistence rule
    normal_pts = zoom_sub[zoom_sub["state"] == "Normal"]
    watch_pts = zoom_sub[zoom_sub["state"] == "Watch"]
    alert_pts = zoom_sub[zoom_sub["state"] == "Alert"]

    ax2.scatter(normal_pts["week_end"], normal_pts["weighted_ili"], color="#16a34a", s=35, zorder=5, label="Normal State (Expected Background)")
    ax2.scatter(watch_pts["week_end"], watch_pts["weighted_ili"], color="#d97706", s=45, marker="s", zorder=5, label="Watch State (Elevated / 1-Wk Spike)")
    ax2.scatter(alert_pts["week_end"], alert_pts["weighted_ili"], color="#dc2626", s=55, marker="^", zorder=5, label="Alert State (Confirmed Epidemic >=2 Wks)")


    # Shaded alert spans in panel 2
    alert_dates = zoom_sub[zoom_sub["state"] == "Alert"]["week_end"]
    for dt in alert_dates:
        ax2.axvspan(dt - pd.Timedelta(days=3.5), dt + pd.Timedelta(days=3.5), color="#fecaca", alpha=0.3, zorder=1)

    ax2.set_title(
        "Demonstration of the Persistence Rule: Zoomed Surveillance Horizon (2022–2025)\n"
        "[Single-week spikes remain 'Watch'; 'Alert' requires >= 2 consecutive weeks >= Alert Threshold to eliminate reporting noise]",
        fontsize=11.5,
        fontweight="bold",
        pad=8,
    )
    ax2.set_xlabel("Surveillance Week (Date)", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("% Weighted ILI", fontsize=10.5, fontweight="bold")
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.5, ncol=3)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
    return fig


def plot_early_warning_timeline(
    df_scored: pd.DataFrame,
    season_metrics_df: pd.DataFrame,
    region_code: str = "nat",
    save_path: Optional[str] = "reports/figures/fig17_early_warning_timeline_national.png",
) -> plt.Figure:
    """Produces a multi-panel visual timeline showing lead time from First Alert to Peak across seasons."""
    sub = df_scored[df_scored["region_code"] == region_code].copy()
    sub["week_end"] = pd.to_datetime(sub["week_end"])
    region_name = sub["region_name"].iloc[0] if "region_name" in sub.columns else region_code

    # Select representative seasons across mild, severe, moderate, post-COVID
    focus_seasons = [
        "2012-2013",
        "2014-2015",
        "2017-2018",
        "2018-2019",
        "2022-2023",
        "2023-2024",
    ]

    fig, axes = plt.subplots(3, 2, figsize=(15, 12), dpi=300)
    axes_flat = axes.flatten()

    for idx, s in enumerate(focus_seasons):
        ax = axes_flat[idx]
        s_data = sub[sub["season"] == s].sort_values("week_end")
        m_row = season_metrics_df[season_metrics_df["season"] == s]

        if s_data.empty or m_row.empty:
            continue

        m_dict = m_row.iloc[0]
        peak_date = pd.to_datetime(m_dict["peak_date"])
        peak_val = float(m_dict["peak_value"])
        first_alert_date = pd.to_datetime(m_dict["first_alert_date"]) if pd.notna(m_dict["first_alert_date"]) else None
        lead_time = m_dict["lead_time_weeks"]

        # Plot season trajectory and alert threshold
        ax.plot(s_data["week_end"], s_data["weighted_ili"], color="#1f2937", linewidth=2.0, label="Observed % ILI", zorder=3)
        ax.plot(s_data["week_end"], s_data["alert_threshold"], color="#dc2626", linewidth=1.4, linestyle="--", label="Alert Threshold", zorder=2)
        ax.plot(s_data["week_end"], s_data["baseline"], color="#0284c7", linewidth=1.2, linestyle=":", label="Dynamic Baseline", zorder=2)

        # Highlight Alert weeks
        alert_wks = s_data[s_data["state"] == "Alert"]
        if not alert_wks.empty:
            ax.scatter(alert_wks["week_end"], alert_wks["weighted_ili"], color="#dc2626", s=35, marker="^", zorder=4, label="Alert State")

        # Mark first alert date and peak date
        if first_alert_date is not None:
            ax.axvline(first_alert_date, color="#d97706", linestyle="-.", linewidth=1.4, alpha=0.85)
            ax.text(
                first_alert_date,
                peak_val * 0.4,
                f" First Alert\nWk {m_dict['first_alert_week']}",
                color="#b45309",
                fontsize=8.5,
                fontweight="bold",
                va="center",
            )

        ax.axvline(peak_date, color="#dc2626", linestyle="-.", linewidth=1.4, alpha=0.85)
        ax.scatter([peak_date], [peak_val], color="#dc2626", s=70, zorder=5, edgecolor="black")
        ax.text(
            peak_date,
            peak_val * 1.05,
            f"Peak: {peak_val:.1f}%\n(Wk {m_dict['peak_week']})",
            ha="center",
            color="#991b1b",
            fontsize=8.5,
            fontweight="bold",
        )

        # Lead time annotation arrow
        if first_alert_date is not None and lead_time is not None and lead_time > 0:
            y_arrow = peak_val * 0.75
            ax.annotate(
                "",
                xy=(peak_date, y_arrow),
                xytext=(first_alert_date, y_arrow),
                arrowprops=dict(arrowstyle="<->", color="#059669", lw=1.8),
            )
            mid_date = first_alert_date + (peak_date - first_alert_date) / 2
            ax.text(
                mid_date,
                y_arrow * 1.08,
                f"Lead Time: +{lead_time} Wks",
                ha="center",
                color="#065f46",
                fontsize=9,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#d1fae5", edgecolor="#059669", alpha=0.9),
            )

        ax.set_title(f"Season {s} [Peak: {peak_val:.1f}% | Lead: +{lead_time} wks]", fontsize=10.5, fontweight="bold")
        ax.set_ylabel("% Weighted ILI", fontsize=9.5)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.grid(True, linestyle=":", alpha=0.6)
        if idx == 0:
            ax.legend(loc="upper left", fontsize=7.5, frameon=True)

    fig.suptitle(
        f"FluCast: Early-Warning Lead Times Across Representative Surveillance Seasons ({region_name})\n"
        r"[Alert triggers consistently 3 to 12 weeks before hospital peak capacity is reached, providing actionable public health lead time]",
        fontsize=12,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
    return fig


def plot_backtesting_lead_times(
    all_seasons_df: pd.DataFrame,
    save_path: Optional[str] = "reports/figures/fig18_backtesting_lead_time_distribution.png",
) -> plt.Figure:
    """Produces a 2-panel chart summarizing early warning lead time distributions across all jurisdictions."""
    non_covid = all_seasons_df[~all_seasons_df["is_covid_anomaly"]].copy()
    valid_leads = non_covid["lead_time_weeks"].dropna()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), dpi=300)

    # --- Panel 1: Lead Time Distribution by Jurisdiction ---
    order = ["nat"] + [f"hhs{i}" for i in range(1, 11) if f"hhs{i}" in non_covid["region_code"].unique()]
    palette = ["#0284c7"] + ["#475569"] * (len(order) - 1)

    sns.boxplot(
        data=non_covid,
        x="region_code",
        y="lead_time_weeks",
        order=order,
        hue="region_code",
        palette=palette,
        legend=False,
        ax=ax1,
        width=0.55,
        boxprops=dict(alpha=0.75),
    )
    sns.stripplot(
        data=non_covid,
        x="region_code",
        y="lead_time_weeks",
        order=order,
        color="#0f172a",
        size=4.5,
        jitter=0.2,
        ax=ax1,
    )

    ax1.axhline(0, color="#dc2626", linestyle="--", linewidth=1.2, label="Zero Lead Time (Coincident with Peak)")
    ax1.set_title("Early-Warning Lead Time by Jurisdiction (15 Seasons)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Jurisdiction (National & HHS Regions 1–10)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Lead Time (Weeks Prior to Seasonal Peak)", fontsize=10.5, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper left", fontsize=9, frameon=True)

    # --- Panel 2: Aggregate Lead Time Histogram & Cumulative Distribution ---
    sns.histplot(
        valid_leads,
        bins=range(int(valid_leads.min()) - 1, int(valid_leads.max()) + 3, 2),
        color="#0284c7",
        edgecolor="#0f172a",
        alpha=0.65,
        kde=True,
        ax=ax2,
        stat="density",
    )

    mean_lead = valid_leads.mean()
    med_lead = valid_leads.median()

    ax2.axvline(mean_lead, color="#dc2626", linestyle="-", linewidth=2.0, label=f"Mean Lead Time: {mean_lead:.1f} Wks")
    ax2.axvline(med_lead, color="#d97706", linestyle="--", linewidth=2.0, label=f"Median Lead Time: {med_lead:.1f} Wks")
    ax2.axvline(0, color="#6b7280", linestyle=":", linewidth=1.2, label="Peak Week (Lead = 0)")

    ax2.set_title(
        f"Cross-Regional Lead Time Density (N = {len(valid_leads)} Seasons)\n"
        f"[Detection Rate: {(valid_leads >= 0).mean()*100:.1f}% | Timely Warnings >= 2 Wks: {(valid_leads >= 2).mean()*100:.1f}%]",
        fontsize=11.5,
        fontweight="bold",
    )
    ax2.set_xlabel("Lead Time Before Seasonal Peak (Weeks)", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Empirical Density", fontsize=10.5, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=9, frameon=True)

    fig.suptitle(
        "FluCast: Historical Backtesting Early-Warning Lead Time Evaluation Across All HHS Regions",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
    return fig


def plot_regional_early_warning_grid(
    all_states_df: pd.DataFrame,
    save_path: Optional[str] = "reports/figures/fig19_regional_early_warning_grid.png",
) -> plt.Figure:
    """Plots a 2D matrix heatmap of Early-Warning States across all 11 jurisdictions over time."""
    from matplotlib.colors import ListedColormap

    sub = all_states_df.copy()
    sub["week_end"] = pd.to_datetime(sub["week_end"])

    # Filter to recent 8 seasons for sharp visual clarity (2017 to 2025)
    recent_start = pd.to_datetime("2017-10-01")
    sub_recent = sub[sub["week_end"] >= recent_start].copy()

    # Pivot: Index = region_code, Columns = week_end, Values = state_code (0=Normal, 1=Watch, 2=Alert)
    pivot_matrix = sub_recent.pivot(index="region_code", columns="week_end", values="state_code")

    region_order = ["nat", "hhs1", "hhs2", "hhs3", "hhs4", "hhs5", "hhs6", "hhs7", "hhs8", "hhs9", "hhs10"]
    region_order = [r for r in region_order if r in pivot_matrix.index]
    pivot_matrix = pivot_matrix.reindex(region_order)

    # Custom 3-color palette: Green (Normal), Amber (Watch), Crimson (Alert)
    cmap = ListedColormap(["#22c55e", "#f59e0b", "#ef4444"])

    fig, ax = plt.subplots(figsize=(15, 6), dpi=300)

    im = ax.imshow(
        pivot_matrix.values,
        aspect="auto",
        cmap=cmap,
        interpolation="nearest",
        origin="upper",
        vmin=0,
        vmax=2,
    )

    # Jurisdiction labels
    y_labels = [
        "US National",
        "HHS 1 (Boston)",
        "HHS 2 (New York)",
        "HHS 3 (Philadelphia)",
        "HHS 4 (Atlanta)",
        "HHS 5 (Chicago)",
        "HHS 6 (Dallas)",
        "HHS 7 (Kansas City)",
        "HHS 8 (Denver)",
        "HHS 9 (San Francisco)",
        "HHS 10 (Seattle)",
    ]
    ax.set_yticks(range(len(region_order)))
    ax.set_yticklabels(y_labels[:len(region_order)], fontsize=9.5, fontweight="bold")

    # Time x-axis ticks
    date_cols = pd.to_datetime(pivot_matrix.columns)
    tick_indices = [i for i, d in enumerate(date_cols) if d.month == 10 and d.day <= 7]
    tick_labels = [date_cols[i].strftime("Oct %Y") for i in tick_indices]
    ax.set_xticks(tick_indices)
    ax.set_xticklabels(tick_labels, fontsize=9, rotation=0, fontweight="bold")

    ax.set_title(
        "FluCast: Surveillance State Matrix Across US National and All 10 HHS Regions (2017–2025)\n"
        "[Notice Southern Regions HHS 4 / HHS 6 entering Alert 1–2 weeks before Northeastern HHS 1 / HHS 2, corroborating Phase 3 Cross-Correlation]",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Surveillance Epidemic Season (Weeks 40 to 39)", fontsize=10.5, fontweight="bold")

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#22c55e", edgecolor="#333", label="Normal State (Expected Background)"),
        Patch(facecolor="#f59e0b", edgecolor="#333", label="Watch State (Elevated / 1-Wk Spike)"),
        Patch(facecolor="#ef4444", edgecolor="#333", label="Alert State (Confirmed Epidemic >=2 Wks)"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=9, frameon=True, framealpha=0.95)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
    return fig



