"""Data transformation and cleaning module for FluCast.

Standardizes surveillance series into a tidy, chronologically ordered,
academically rigorous format:
- Unifies column terminology (`weighted_ili`, `unweighted_ili`, etc.)
- Computes exact MMWR week start (Sunday) and end (Saturday) calendar dates
- Enriches records with official HHS regional metadata (states covered)
- Labels surveillance seasons (e.g. "2010-2011")
- Flags COVID-19 pandemic anomaly period for sensitivity analysis
- Enforces strict chronological ordering per region
- Saves processed outputs to `data/processed/`
"""

import json
import logging
from pathlib import Path
from typing import Dict, Tuple
import pandas as pd

from src.mmwr import epiweek_to_dates, epiweek_to_season, is_covid_disrupted_period

logger = logging.getLogger(__name__)

HHS_METADATA: Dict[str, Dict[str, str]] = {
    "nat": {
        "region_name": "US National",
        "jurisdiction": "Entire United States Aggregate",
        "hhs_region": "0",
    },
    "hhs1": {
        "region_name": "HHS Region 1 (Boston)",
        "jurisdiction": "CT, MA, ME, NH, RI, VT",
        "hhs_region": "1",
    },
    "hhs2": {
        "region_name": "HHS Region 2 (New York)",
        "jurisdiction": "NJ, NY, PR, VI",
        "hhs_region": "2",
    },
    "hhs3": {
        "region_name": "HHS Region 3 (Philadelphia)",
        "jurisdiction": "DC, DE, MD, PA, VA, WV",
        "hhs_region": "3",
    },
    "hhs4": {
        "region_name": "HHS Region 4 (Atlanta)",
        "jurisdiction": "AL, FL, GA, KY, MS, NC, SC, TN",
        "hhs_region": "4",
    },
    "hhs5": {
        "region_name": "HHS Region 5 (Chicago)",
        "jurisdiction": "IL, IN, MI, MN, OH, WI",
        "hhs_region": "5",
    },
    "hhs6": {
        "region_name": "HHS Region 6 (Dallas)",
        "jurisdiction": "AR, LA, NM, OK, TX",
        "hhs_region": "6",
    },
    "hhs7": {
        "region_name": "HHS Region 7 (Kansas City)",
        "jurisdiction": "IA, KS, MO, NE",
        "hhs_region": "7",
    },
    "hhs8": {
        "region_name": "HHS Region 8 (Denver)",
        "jurisdiction": "CO, MT, ND, SD, UT, WY",
        "hhs_region": "8",
    },
    "hhs9": {
        "region_name": "HHS Region 9 (San Francisco)",
        "jurisdiction": "AZ, CA, HI, NV, AS, GU, MP",
        "hhs_region": "9",
    },
    "hhs10": {
        "region_name": "HHS Region 10 (Seattle)",
        "jurisdiction": "AK, ID, OR, WA",
        "hhs_region": "10",
    },
}


def clean_ilinet_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Transforms raw CDC ILINet dataframe into a standardized time-series dataset.

    Args:
        raw_df: Verbatim raw dataframe from CDC / Delphi FluView.

    Returns:
        Cleaned, enriched, and chronologically sorted dataframe.
    """
    df = raw_df.copy()

    # 1. Filter to required 11 target surveillance regions
    target_regions = set(HHS_METADATA.keys())
    df = df[df["region"].isin(target_regions)].copy()

    # 2. Rename columns to clear, descriptive standard names
    column_mapping = {
        "region": "region_code",
        "wili": "weighted_ili",
        "ili": "unweighted_ili",
        "num_ili": "num_ili",
        "num_patients": "total_patients",
        "num_providers": "num_providers",
    }
    df = df.rename(columns=column_mapping)

    # 3. Derive calendar year and MMWR week
    df["year"] = (df["epiweek"] // 100).astype(int)
    df["week"] = (df["epiweek"] % 100).astype(int)

    # 4. Derive MMWR week start (Sunday) and week end (Saturday)
    dates_series = df["epiweek"].apply(epiweek_to_dates)
    df["week_start"] = pd.to_datetime([d[0] for d in dates_series])
    df["week_end"] = pd.to_datetime([d[1] for d in dates_series])

    # 5. Derive flu surveillance season (e.g. "2010-2011")
    df["season"] = df["epiweek"].apply(epiweek_to_season)

    # 6. Flag COVID-19 pandemic disruption weeks
    df["is_covid_anomaly"] = df["epiweek"].apply(is_covid_disrupted_period)

    # 7. Add human-readable regional metadata
    df["region_name"] = df["region_code"].apply(lambda r: HHS_METADATA.get(r, {}).get("region_name", r))
    df["jurisdiction"] = df["region_code"].apply(lambda r: HHS_METADATA.get(r, {}).get("jurisdiction", ""))
    df["hhs_region"] = df["region_code"].apply(lambda r: HHS_METADATA.get(r, {}).get("hhs_region", "0")).astype(int)

    # 8. Sort strictly chronologically: by region_code, then by week_end date
    df = df.sort_values(by=["region_code", "week_end"]).reset_index(drop=True)

    # 9. Reorder columns logically
    primary_cols = [
        "region_code",
        "region_name",
        "hhs_region",
        "jurisdiction",
        "epiweek",
        "year",
        "week",
        "season",
        "week_start",
        "week_end",
        "weighted_ili",
        "unweighted_ili",
        "num_ili",
        "total_patients",
        "num_providers",
        "is_covid_anomaly",
    ]
    # Keep any additional raw metadata (e.g. age distributions) at the end if present
    remaining_cols = [c for c in df.columns if c not in primary_cols]
    final_cols = primary_cols + remaining_cols
    df = df[final_cols]

    return df


def save_processed_dataset(
    df: pd.DataFrame,
    processed_dir: str = "data/processed",
) -> Tuple[Path, Path]:
    """Persists cleaned dataframe in standard CSV and Parquet formats."""
    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "ilinet_cleaned.csv"
    parquet_path = out_dir / "ilinet_cleaned.parquet"

    df.to_csv(csv_path, index=False)
    df.to_parquet(parquet_path, index=False)
    logger.info(f"Saved processed datasets to {csv_path} and {parquet_path}")

    # Generate quick JSON summary metadata
    summary = {
        "total_records": len(df),
        "total_regions": int(df["region_code"].nunique()),
        "regions": sorted(df["region_code"].unique().tolist()),
        "earliest_week_end": str(df["week_end"].min().date()),
        "latest_week_end": str(df["week_end"].max().date()),
        "seasons_count": int(df["season"].nunique()),
        "seasons": sorted(df["season"].unique().tolist()),
        "primary_target": "weighted_ili",
    }
    summary_path = out_dir / "dataset_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return csv_path, parquet_path
