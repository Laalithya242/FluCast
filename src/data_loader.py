"""CDC ILINet surveillance data acquisition module.

Retrieves official weekly Influenza-Like Illness (ILI) surveillance records
from the Delphi Epidata FluView endpoint (CDC FluView mirror), covering:
- US National (`nat`)
- HHS Regions 1 through 10 (`hhs1` .. `hhs10`)

Preserves the verbatim raw payload in `data/raw/` in compliance with
reproducibility and academic provenance standards.
"""

import json
import logging
import os
import ssl
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd
import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DELPHI_FLUVIEW_URL = "https://api.delphi.cmu.edu/epidata/fluview/"

# Standard surveillance regions required for FluCast
DEFAULT_REGIONS = [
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
]


def fetch_cdc_ilinet_data(
    regions: Optional[List[str]] = None,
    start_epiweek: int = 201040,
    end_epiweek: int = 202520,
    raw_dir: str = "data/raw",
    force_download: bool = False,
) -> Dict[str, Any]:
    """Fetches raw weekly ILINet surveillance data from the Delphi FluView API.

    Args:
        regions: List of region codes (e.g. ['nat', 'hhs1', ...]).
        start_epiweek: Start MMWR week in YYYYWW format (e.g. 201040).
        end_epiweek: End MMWR week in YYYYWW format (e.g. 202520).
        raw_dir: Directory where the raw data files should be persisted.
        force_download: If True, re-fetches even if raw files exist locally.

    Returns:
        The raw JSON response dictionary from the API.
    """
    if regions is None:
        regions = DEFAULT_REGIONS

    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    raw_json_file = raw_path / "cdc_ilinet_raw.json"
    raw_csv_file = raw_path / "cdc_ilinet_raw.csv"

    if raw_json_file.exists() and not force_download:
        logger.info(f"Loading cached raw data from {raw_json_file}")
        with open(raw_json_file, "r", encoding="utf-8") as f:
            return json.load(f)

    regions_param = ",".join(regions)
    epiweeks_param = f"{start_epiweek}-{end_epiweek}"
    params = {
        "regions": regions_param,
        "epiweeks": epiweeks_param,
    }

    logger.info(
        f"Querying CDC FluView/Delphi API for regions [{regions_param}] "
        f"over epiweeks {epiweeks_param}..."
    )

    headers = {"User-Agent": "FluCast-Surveillance/1.0 (Academic Research Pipeline)"}

    try:
        response = requests.get(DELPHI_FLUVIEW_URL, params=params, headers=headers, timeout=60)
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.SSLError:
        logger.warning("SSL Certificate verification failed; retrying with unverified context...")
        response = requests.get(
            DELPHI_FLUVIEW_URL,
            params=params,
            headers=headers,
            timeout=60,
            verify=False,
        )
        response.raise_for_status()
        data = response.json()

    result_code = data.get("result")
    if result_code != 1:
        error_msg = data.get("message", f"Unknown API error (result code: {result_code})")
        raise RuntimeError(f"Delphi FluView API request failed: {error_msg}")

    records = data.get("epidata", [])
    logger.info(f"Successfully retrieved {len(records)} records from CDC FluView API.")

    # 1. Save verbatim JSON payload
    with open(raw_json_file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    logger.info(f"Saved exact raw JSON response to {raw_json_file}")

    # 2. Save exact raw tabular CSV without modifying any raw column names or values
    if records:
        raw_df = pd.DataFrame(records)
        raw_df.to_csv(raw_csv_file, index=False)
        logger.info(f"Saved raw tabular CSV to {raw_csv_file}")

    return data


def load_raw_dataframe(raw_csv_path: str = "data/raw/cdc_ilinet_raw.csv") -> pd.DataFrame:
    """Loads the raw tabular CSV into a pandas DataFrame."""
    path = Path(raw_csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Raw CSV file not found at {path}. Run fetch_cdc_ilinet_data() first."
        )
    return pd.read_csv(path)
