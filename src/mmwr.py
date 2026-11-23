"""CDC MMWR (Morbidity and Mortality Weekly Report) calendar utilities.

In epidemiological surveillance, time is measured in MMWR weeks:
- Each MMWR week begins on Sunday and ends on Saturday.
- The first MMWR week of any year (Week 1) is the first week containing at least
  4 days of that year (i.e., the week containing January 4th).
- Most years have 52 weeks, but some have 53 weeks (e.g., 2014, 2020).
- Influenza surveillance seasons traditionally run from MMWR Week 40 of year Y
  through MMWR Week 39 of year Y+1 (denoted e.g. "2010-2011").
"""

from datetime import date, timedelta
from typing import Tuple


def get_mmwr_year_start(year: int) -> date:
    """Returns the Sunday that begins MMWR Week 1 for the given calendar year."""
    jan4 = date(year, 1, 4)
    # Python weekday(): Monday is 0, Sunday is 6.
    # Convert so Sunday is 0, Monday is 1, ..., Saturday is 6.
    days_since_sunday = (jan4.weekday() + 1) % 7
    return jan4 - timedelta(days=days_since_sunday)


def get_total_mmwr_weeks(year: int) -> int:
    """Returns the total number of MMWR weeks (52 or 53) in a given year."""
    curr_start = get_mmwr_year_start(year)
    next_start = get_mmwr_year_start(year + 1)
    return (next_start - curr_start).days // 7


def epiweek_to_dates(epiweek: int) -> Tuple[date, date]:
    """Converts an integer epiweek (e.g. 202301) to (week_start_sunday, week_end_saturday).

    Args:
        epiweek: Integer in YYYYWW format (e.g., 201040, 202301).

    Returns:
        Tuple of (date(week_start), date(week_end)).
    """
    year = epiweek // 100
    week = epiweek % 100

    if week < 1 or week > 53:
        raise ValueError(f"Invalid MMWR week {week} in epiweek {epiweek}.")

    w1_start = get_mmwr_year_start(year)
    week_start = w1_start + timedelta(weeks=week - 1)
    week_end = week_start + timedelta(days=6)
    return week_start, week_end


def epiweek_to_season(epiweek: int) -> str:
    """Assigns an MMWR epiweek to an official US Influenza Surveillance Season.

    A surveillance season begins at Week 40 of year Y and extends to
    Week 39 of year Y+1.

    Example:
        201040 -> "2010-2011"
        201115 -> "2010-2011"
        201140 -> "2011-2012"
    """
    year = epiweek // 100
    week = epiweek % 100

    if week >= 40:
        return f"{year}-{year + 1}"
    else:
        return f"{year - 1}-{year}"


def is_covid_disrupted_period(epiweek: int) -> bool:
    """Identifies weeks heavily disrupted by COVID-19 non-pharmaceutical interventions.

    During the 2020-2021 season (202040 to 202139) and the initial lockdown
    shock (from 202012 onwards), unprecedented masking and behavioral shifts
    artificially suppressed seasonal influenza to near-zero levels.

    Marking these weeks is vital for academic transparency in time-series
    modeling (sensitivity analysis with/without anomaly).
    """
    return 202012 <= epiweek <= 202139
