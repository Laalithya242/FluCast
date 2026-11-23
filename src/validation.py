"""Data validation and quality assessment module for FluCast.

Performs rigorous statistical and schema integrity checks:
1. Schema conformity and column types
2. Identification of surveillance regions against expected HHS/National coverage
3. Missing value auditing (overall, per column, and per region)
4. Duplicate detection across (region, epiweek) coordinates
5. Boundary and domain validity (e.g. % weighted ILI in [0, 100], non-negative counts)
6. Chronological ordering and temporal continuity (identifying missing surveillance weeks)
7. Generation of a structured Data Quality Report
"""

import logging
from typing import Any, Dict, List, Set
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

EXPECTED_REGIONS = {
    "nat",
    "hhs1",
    "hhs2",
    "hhs3",
    "hhs4",
    "hhs5",
    "hhs6",
    "hhs7",
    "hhs8",
    "hhs9",
    "hhs10",
}

CRITICAL_COLUMNS = [
    "region",
    "epiweek",
    "wili",  # Primary target: % weighted ILI
    "ili",   # % unweighted ILI
    "num_patients",
    "num_providers",
]


def validate_schema(df: pd.DataFrame) -> Dict[str, Any]:
    """Validates that all essential columns exist and have appropriate data types."""
    actual_cols = set(df.columns)
    missing_cols = [col for col in CRITICAL_COLUMNS if col not in actual_cols]
    
    schema_ok = len(missing_cols) == 0
    type_issues = []

    if "epiweek" in df.columns and not pd.api.types.is_numeric_dtype(df["epiweek"]):
        type_issues.append("Column 'epiweek' is not numeric.")
    if "wili" in df.columns and not pd.api.types.is_numeric_dtype(df["wili"]):
        type_issues.append("Column 'wili' is not numeric.")
    if "ili" in df.columns and not pd.api.types.is_numeric_dtype(df["ili"]):
        type_issues.append("Column 'ili' is not numeric.")

    return {
        "schema_ok": schema_ok and len(type_issues) == 0,
        "missing_columns": missing_cols,
        "present_columns": list(df.columns),
        "type_issues": type_issues,
    }


def identify_regions(df: pd.DataFrame) -> Dict[str, Any]:
    """Identifies available regions and verifies coverage of US National + HHS 1-10."""
    if "region" not in df.columns:
        return {"error": "Missing 'region' column."}

    actual_regions = set(df["region"].unique())
    missing_expected = sorted(list(EXPECTED_REGIONS - actual_regions))
    extra_regions = sorted(list(actual_regions - EXPECTED_REGIONS))

    return {
        "all_expected_present": len(missing_expected) == 0,
        "total_regions": len(actual_regions),
        "regions_found": sorted(list(actual_regions)),
        "missing_expected_regions": missing_expected,
        "extra_regions": extra_regions,
    }


def check_missing_values(df: pd.DataFrame) -> Dict[str, Any]:
    """Audits missing (NaN / Null) values across the entire dataset and per column."""
    total_rows = len(df)
    col_missing = {}
    for col in df.columns:
        null_count = int(df[col].isna().sum())
        pct = (null_count / total_rows * 100.0) if total_rows > 0 else 0.0
        col_missing[col] = {"null_count": null_count, "percent": round(pct, 2)}

    # Target variable specific missing check
    target_missing = col_missing.get("wili", {}).get("null_count", 0)

    # Missing counts per region for the target variable
    target_missing_by_region = {}
    if "region" in df.columns and "wili" in df.columns:
        for reg, group in df.groupby("region"):
            target_missing_by_region[reg] = int(group["wili"].isna().sum())

    return {
        "total_rows": total_rows,
        "column_missing_summary": col_missing,
        "target_variable_missing": target_missing,
        "target_missing_by_region": target_missing_by_region,
    }


def check_duplicates(df: pd.DataFrame) -> Dict[str, Any]:
    """Detects duplicate surveillance entries for any (region, epiweek) coordinate."""
    subset = [col for col in ["region", "epiweek"] if col in df.columns]
    if len(subset) < 2:
        return {"error": "Cannot check duplicates without 'region' and 'epiweek' columns."}

    dup_mask = df.duplicated(subset=subset, keep=False)
    duplicate_count = int(dup_mask.sum())
    
    return {
        "duplicate_count": duplicate_count,
        "has_duplicates": duplicate_count > 0,
        "duplicate_sample": df[dup_mask].head(10).to_dict(orient="records") if duplicate_count > 0 else [],
    }


def check_invalid_values(df: pd.DataFrame) -> Dict[str, Any]:
    """Validates physical and epidemiological bounds for surveillance metrics."""
    issues = []

    # % WEIGHTED ILI should be within [0, 100]
    if "wili" in df.columns:
        invalid_wili = df[(df["wili"] < 0) | (df["wili"] > 100)]
        if len(invalid_wili) > 0:
            issues.append(f"Found {len(invalid_wili)} records where wili is outside [0, 100]%.")

    # % UNWEIGHTED ILI should be within [0, 100]
    if "ili" in df.columns:
        invalid_ili = df[(df["ili"] < 0) | (df["ili"] > 100)]
        if len(invalid_ili) > 0:
            issues.append(f"Found {len(invalid_ili)} records where ili is outside [0, 100]%.")

    # Provider count >= 0
    if "num_providers" in df.columns:
        invalid_prov = df[df["num_providers"] < 0]
        if len(invalid_prov) > 0:
            issues.append(f"Found {len(invalid_prov)} records with negative provider count.")

    # Patient count >= 0
    if "num_patients" in df.columns:
        invalid_pat = df[df["num_patients"] < 0]
        if len(invalid_pat) > 0:
            issues.append(f"Found {len(invalid_pat)} records with negative patient count.")

    # Epiweek valid format (week between 1 and 53)
    if "epiweek" in df.columns:
        weeks = df["epiweek"] % 100
        years = df["epiweek"] // 100
        bad_weeks = df[(weeks < 1) | (weeks > 53)]
        bad_years = df[(years < 2000) | (years > 2050)]
        if len(bad_weeks) > 0:
            issues.append(f"Found {len(bad_weeks)} records with invalid MMWR week (<1 or >53).")
        if len(bad_years) > 0:
            issues.append(f"Found {len(bad_years)} records with invalid calendar year (<2000 or >2050).")

    return {
        "valid": len(issues) == 0,
        "issue_count": len(issues),
        "issues": issues,
    }


def check_temporal_continuity(df: pd.DataFrame) -> Dict[str, Any]:
    """Verifies that time series within each region are chronologically continuous."""
    if "region" not in df.columns or "epiweek" not in df.columns:
        return {"error": "Missing region or epiweek column."}

    discontinuity_by_region = {}
    for region, group in df.groupby("region"):
        sorted_weeks = group["epiweek"].sort_values().tolist()
        gaps = []
        for i in range(len(sorted_weeks) - 1):
            curr_w = sorted_weeks[i]
            next_w = sorted_weeks[i + 1]
            curr_year = curr_w // 100
            curr_week_num = curr_w % 100
            next_year = next_w // 100
            next_week_num = next_w % 100

            # Normal consecutive within same year: next_w == curr_w + 1
            # Transition to new year: next_year == curr_year + 1 and next_week_num == 1
            is_consecutive = (
                (next_year == curr_year and next_week_num == curr_week_num + 1)
                or (next_year == curr_year + 1 and next_week_num == 1 and curr_week_num in [52, 53])
            )
            if not is_consecutive:
                gaps.append((curr_w, next_w))

        discontinuity_by_region[region] = {
            "total_weeks": len(sorted_weeks),
            "start_week": sorted_weeks[0] if sorted_weeks else None,
            "end_week": sorted_weeks[-1] if sorted_weeks else None,
            "gaps_count": len(gaps),
            "gaps": gaps[:5],  # Sample first 5 gaps if any
        }

    total_gaps = sum(info["gaps_count"] for info in discontinuity_by_region.values())
    return {
        "is_continuous": total_gaps == 0,
        "total_gaps_across_regions": total_gaps,
        "regional_continuity": discontinuity_by_region,
    }


def generate_quality_report(df: pd.DataFrame) -> Dict[str, Any]:
    """Generates a comprehensive data-quality audit report."""
    schema_res = validate_schema(df)
    region_res = identify_regions(df)
    missing_res = check_missing_values(df)
    dup_res = check_duplicates(df)
    invalid_res = check_invalid_values(df)
    temporal_res = check_temporal_continuity(df)

    is_overall_valid = (
        schema_res["schema_ok"]
        and region_res.get("all_expected_present", False)
        and dup_res.get("duplicate_count", 1) == 0
        and invalid_res.get("valid", False)
        and missing_res.get("target_variable_missing", 1) == 0
    )

    report = {
        "overall_valid": is_overall_valid,
        "total_records": len(df),
        "columns": list(df.columns),
        "schema": schema_res,
        "regions": region_res,
        "missing_values": missing_res,
        "duplicates": dup_res,
        "invalid_values": invalid_res,
        "temporal_continuity": temporal_res,
    }

    return report


def format_markdown_quality_report(report: Dict[str, Any]) -> str:
    """Formats the data quality dictionary into a readable Markdown report."""
    lines = [
        "# FluCast Data Quality & Validation Report",
        "",
        f"- **Overall Status**: {'PASSED (Valid)' if report['overall_valid'] else 'ACTION REQUIRED'}",
        f"- **Total Records**: {report['total_records']:,}",
        f"- **Total Columns**: {len(report['columns'])}",
        "",
        "## 1. Schema Validation",
        f"- Status: {'OK' if report['schema']['schema_ok'] else 'FAILED'}",
        f"- Missing Critical Columns: {report['schema']['missing_columns'] or 'None'}",
        "",
        "## 2. Geographical Coverage",
        f"- All 11 Target Surveillance Regions Present: {report['regions'].get('all_expected_present')}",
        f"- Regions Found ({report['regions'].get('total_regions')}): {', '.join(report['regions'].get('regions_found', []))}",
        "",
        "## 3. Duplicate Analysis",
        f"- Duplicate (Region, Epiweek) Pairs: {report['duplicates'].get('duplicate_count')}",
        "",
        "## 4. Value Validity & Boundary Checks",
        f"- Boundary Violations: {report['invalid_values'].get('issue_count')}",
    ]
    if report["invalid_values"].get("issues"):
        for issue in report["invalid_values"]["issues"]:
            lines.append(f"  - {issue}")
    else:
        lines.append("  - All % WEIGHTED ILI values within [0, 100]%, non-negative counts, valid MMWR weeks.")

    lines.extend([
        "",
        "## 5. Missing Values Audit",
        f"- Primary Target (% WEIGHTED ILI) Missing Count: {report['missing_values'].get('target_variable_missing')}",
        "",
        "| Column | Null Count | Null % |",
        "| :--- | :--- | :--- |",
    ])
    for col, stat in report["missing_values"]["column_missing_summary"].items():
        lines.append(f"| `{col}` | {stat['null_count']:,} | {stat['percent']}% |")

    lines.extend([
        "",
        "## 6. Temporal Continuity",
        f"- Continuous Sequence (Zero Gaps): {report['temporal_continuity'].get('is_continuous')}",
        f"- Total Sequence Gaps Across All Regions: {report['temporal_continuity'].get('total_gaps_across_regions')}",
    ])

    return "\n".join(lines)
