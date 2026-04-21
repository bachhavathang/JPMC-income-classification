"""
merge_census.py
---------------
Merges census-bureau.columns (header names, one per line) with
census-bureau.data (comma-separated rows, no header) into a single
CSV file with proper column headers.

Usage (from project root):
    python src/merge_census.py

Outputs:
    data/census-bureau-merged.csv
"""

import pandas as pd
from pathlib import Path

# ── Paths relative to the project root ───────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
COLUMNS_FILE = DATA_DIR / "census-bureau.columns"
DATA_FILE = DATA_DIR / "census-bureau.data"
OUTPUT_FILE = DATA_DIR / "census-bureau-merged.csv"

def main():
    # 1. Read column names
    columns = COLUMNS_FILE.read_text().strip().splitlines()
    columns = [col.strip() for col in columns]
    print(f"✔ Loaded {len(columns)} column names from {COLUMNS_FILE.name}")

    # 2. Read data (no header row in the file)
    df = pd.read_csv(DATA_FILE, header=None, names=columns)
    print(f"✔ Loaded {len(df):,} rows × {len(df.columns)} cols from {DATA_FILE.name}")

    # 3. Quick sanity check
    if len(df.columns) != len(columns):
        print(f"⚠ Warning: expected {len(columns)} columns but data has {len(df.columns)}")

    # 4. Save merged CSV
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"✔ Merged file saved → {OUTPUT_FILE}")
    print(f"\nPreview (first 3 rows):\n{df.head(3).to_string()}")

if __name__ == "__main__":
    main()
