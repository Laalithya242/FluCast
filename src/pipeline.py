"""End-to-end execution pipeline for Phase 1 (Data Acquisition, Cleaning & Validation).

Coordinates:
1. Retrieval of CDC ILINet surveillance records
2. Verbatim persistence to `data/raw/`
3. Raw data schema and domain validation
4. Transformation and regional enrichment
5. Post-clean verification and persistence to `data/processed/`
6. Generation and export of Data Quality Report
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional
import pandas as pd

from src.data_loader import DEFAULT_REGIONS, fetch_cdc_ilinet_data, load_raw_dataframe
from src.cleaning import clean_ilinet_dataframe, save_processed_dataset
from src.validation import (
    check_duplicates,
    check_invalid_values,
    check_missing_values,
    check_temporal_continuity,
    format_markdown_quality_report,
    generate_quality_report,
    identify_regions,
    validate_schema,
)

logger = logging.getLogger(__name__)


def run_phase_1_pipeline(
    start_epiweek: int = 201040,
    end_epiweek: int = 202520,
    force_download: bool = False,
    reports_dir: str = "reports",
) -> Dict[str, Any]:
    """Executes Phase 1 data pipeline from raw acquisition to validated processed storage."""
    print("=" * 80)
    print("FluCast Phase 1: Data Acquisition, Cleaning & Validation Pipeline")
    print("=" * 80)

    # 1. Acquire raw data
    print("\n[Step 1/5] Fetching CDC ILINet surveillance data from Delphi FluView API...")
    fetch_cdc_ilinet_data(
        regions=DEFAULT_REGIONS,
        start_epiweek=start_epiweek,
        end_epiweek=end_epiweek,
        raw_dir="data/raw",
        force_download=force_download,
    )

    # 2. Load raw data for validation
    print("\n[Step 2/5] Loading raw surveillance dataset...")
    raw_df = load_raw_dataframe("data/raw/cdc_ilinet_raw.csv")
    print(f"Loaded raw dataset with {len(raw_df):,} records and {len(raw_df.columns)} columns.")

    # 3. Validate raw data
    print("\n[Step 3/5] Performing schema, regional coverage, and data quality validation...")
    quality_report = generate_quality_report(raw_df)

    # 4. Clean and enrich dataset
    print("\n[Step 4/5] Standardizing columns, calculating MMWR dates, and adding HHS metadata...")
    cleaned_df = clean_ilinet_dataframe(raw_df)
    csv_path, parquet_path = save_processed_dataset(cleaned_df, "data/processed")

    # 5. Export Quality Report
    print("\n[Step 5/5] Exporting Data Quality Report...")
    rep_dir = Path(reports_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)
    report_md = format_markdown_quality_report(quality_report)
    report_md_path = rep_dir / "data_quality_report.md"
    report_json_path = rep_dir / "data_quality_report.json"

    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write(report_md)
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(quality_report, f, indent=2)

    print(f"Report exported to {report_md_path}")
    print("\n" + "=" * 80)
    print("Pipeline Execution Completed Successfully.")
    print("=" * 80)

    return {
        "raw_df": raw_df,
        "cleaned_df": cleaned_df,
        "quality_report": quality_report,
        "files_created": [
            "data/raw/cdc_ilinet_raw.json",
            "data/raw/cdc_ilinet_raw.csv",
            str(csv_path),
            str(parquet_path),
            "data/processed/dataset_summary.json",
            str(report_md_path),
            str(report_json_path),
        ],
    }


if __name__ == "__main__":
    run_phase_1_pipeline()
