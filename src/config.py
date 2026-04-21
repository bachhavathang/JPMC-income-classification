"""
config.py
---------
Centralised configuration for the JPMC Census Income Classification project.

All paths, modelling hyper-parameters, and column-level decisions are defined
here so that preprocessing, classification, and segmentation scripts share a
single source of truth.  Every constant traces back to a finding in the EDA
notebook (notebooks/demographic_analysis.ipynb, Sections 0-7).
"""

from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────
# Resolve from this file's location so scripts work from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "census-bureau-merged.csv"
PLOTS_DIR = PROJECT_ROOT / "plots"
CLASSIFICATION_PLOTS = PLOTS_DIR / "classification"
SEGMENTATION_PLOTS = PLOTS_DIR / "segmentation"

# ── Modelling constants ───────────────────────────────────────────────────
RANDOM_STATE = 42                                       # Reproducibility seed across all models
TARGET = "label"                                        # Raw target column in the CSV
WEIGHT_COL = "weight"                                   # Census sampling weight; used for evaluation, NOT as a feature
YEAR_COL = "year"                                       # 94 or 95; used for temporal train/test split
LABEL_MAP = {"-50000": 0, "50000+.": 1}                # Exact string values after whitespace strip
TOP_CODE_VALUE = 99999                                  # Census Bureau cap on capital gains / dividends
WAGE_TOP_CODE = 9999                                    # Hourly-wage field cap (stored in cents -> $99.99/hr)

# ── Columns to drop (low signal identified in EDA Sections 1b, 6) ────────
# Business rationale: >90% NiU in adults or near-zero predictive association.
COLUMNS_TO_DROP = [
    "family members under 18",                          # Weak signal after children removed (EDA Section 6)
    "fill inc questionnaire for veteran's admin",       # Procedural field; near-zero Cramer's V (EDA Section 6)
]

# ── Ordinal education mapping (matches exact values after whitespace strip)
# Business rationale: education has a strong monotone relationship with income
# (EDA Section 3e); ordinal encoding preserves this ranking for linear models.
EDUCATION_ORDER = {
    "Less than 1st grade": 0,
    "1st 2nd 3rd or 4th grade": 1,
    "5th or 6th grade": 2,
    "7th and 8th grade": 3,
    "9th grade": 4,
    "10th grade": 5,
    "11th grade": 6,
    "12th grade no diploma": 7,
    "High school graduate": 8,
    "Some college but no degree": 9,
    "Associates degree-occup /vocational": 10,
    "Associates degree-academic program": 11,
    "Bachelors degree(BA AB BS)": 12,
    "Masters degree(MA MS MEng MEd MSW MBA)": 13,
    "Prof school degree (MD DDS DVM LLB JD)": 14,
    "Doctorate degree(PhD EdD)": 15,
}
