import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


# ============================================================
# FluCast - Synopsis Graph Generation
# ============================================================

DATA_PATH = "data/raw/cdc_ilinet_raw.csv"
OUTPUT_DIR = Path("reports")

# Create reports folder if it does not exist
OUTPUT_DIR.mkdir(exist_ok=True)


# ============================================================
# 1. LOAD DATASET
# ============================================================

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

print(f"Dataset loaded successfully: {df.shape}")


# ============================================================
# 2. SELECT NATIONAL DATA
# ============================================================

print("Filtering national data...")

nat = df[df["region"] == "nat"].copy()

# Sort by epidemiological week
nat = nat.sort_values("epiweek").reset_index(drop=True)

print(f"National observations: {len(nat)}")


# ============================================================
# 3. CREATE READABLE EPIWEEK LABEL
# ============================================================

# Keep epiweek as the time index.
# We do NOT convert it to a normal calendar date because
# CDC epidemiological weeks can contain week 53.

nat["epiweek"] = nat["epiweek"].astype(int)

# Create a readable label such as:
# 201040 -> 2010-W40
# 201453 -> 2014-W53

nat["week_label"] = nat["epiweek"].astype(str).str[:4] + "-W" + \
                    nat["epiweek"].astype(str).str[4:].str.zfill(2)


# ============================================================
# 4. GRAPH 1 - WEEKLY WILI ACTIVITY
# ============================================================

print("Creating WILI time-series graph...")

plt.figure(figsize=(14, 5))

plt.plot(
    range(len(nat)),
    nat["wili"],
    linewidth=1.2
)

plt.title(
    "Weekly Weighted ILI Activity in the United States",
    fontsize=14
)

plt.xlabel(
    "Epidemiological Week",
    fontsize=11
)

plt.ylabel(
    "Weighted ILI (WILI)",
    fontsize=11
)

# Show approximately one label per year
year_change_positions = []

year_labels = []

previous_year = None

for i, label in enumerate(nat["week_label"]):
    year = label[:4]

    if year != previous_year:
        year_change_positions.append(i)
        year_labels.append(year)
        previous_year = year

plt.xticks(
    year_change_positions,
    year_labels,
    rotation=45
)

plt.grid(
    True,
    alpha=0.3
)

plt.tight_layout()

wili_path = OUTPUT_DIR / "weekly_wili_activity.png"

plt.savefig(
    wili_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"Saved: {wili_path}")


# ============================================================
# 5. GRAPH 2 - DATA COMPLETENESS
# ============================================================

print("Creating data completeness graph...")

missing = nat["wili"].isna().sum()

total = len(nat)

available = total - missing


plt.figure(figsize=(7, 5))

plt.bar(
    ["Available", "Missing"],
    [available, missing]
)

plt.title(
    "Data Completeness of National WILI Series",
    fontsize=14
)

plt.ylabel(
    "Number of Observations",
    fontsize=11
)

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

missing_path = OUTPUT_DIR / "wili_missing_values.png"

plt.savefig(
    missing_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"Saved: {missing_path}")


# ============================================================
# 6. PRINT SUMMARY
# ============================================================

print()
print("=" * 55)
print("FLUCAST SYNOPSIS GRAPH SUMMARY")
print("=" * 55)

print(f"Total dataset observations : {len(df)}")
print(f"National observations      : {total}")

print(
    f"Epiweek range              : "
    f"{nat['epiweek'].min()} - {nat['epiweek'].max()}"
)

print(f"Missing WILI values        : {missing}")
print(f"Available WILI values      : {available}")

print()
print("Generated files:")
print(f"1. {wili_path}")
print(f"2. {missing_path}")

print()
print("Graphs created successfully!")
print("=" * 55)
