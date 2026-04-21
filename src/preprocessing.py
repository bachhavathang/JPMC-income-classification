"""
preprocessing.py
----------------
End-to-end preprocessing pipeline that transforms the raw merged census CSV
into modelling-ready train/test arrays.  Every decision here traces back to
a finding documented in notebooks/demographic_analysis.ipynb (Sections 1-7).

Usage (from project root):
    python src/preprocessing.py
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

try:
    from src.config import (
        COLUMNS_TO_DROP,
        DATA_PATH,
        EDUCATION_ORDER,
        LABEL_MAP,
        TOP_CODE_VALUE,
        WAGE_TOP_CODE,
        WEIGHT_COL,
        YEAR_COL,
    )
except ModuleNotFoundError:
    from config import (
        COLUMNS_TO_DROP,
        DATA_PATH,
        EDUCATION_ORDER,
        LABEL_MAP,
        TOP_CODE_VALUE,
        WAGE_TOP_CODE,
        WEIGHT_COL,
        YEAR_COL,
    )


# --- Step 1: Load raw data, scope to adult population, create target ------
def load_and_scope() -> pd.DataFrame:
    """Load the merged census CSV and scope to working-age adults.

    Business rationale: children (age <15 / education == 'Children') are
    universally labeled <=$50K, cannot earn income, and saturate employment
    features with 'Not in universe'.  Including them would inflate the
    negative class and distort every feature distribution.

    Returns:
        pd.DataFrame with children removed and a binary ``income_gt_50k`` column.
    """
    df = pd.read_csv(DATA_PATH)
    total = len(df)

    # Raw CSV has leading/trailing whitespace in string columns
    for col in df.select_dtypes("object").columns:
        df[col] = df[col].str.strip()

    # Business rationale: ~24% of rows are children; removing them is the
    # single highest-impact scoping decision (EDA Section 1d).
    n_children = (df["education"] == "Children").sum()
    df = df[df["education"] != "Children"].copy()

    df["income_gt_50k"] = df["label"].map(LABEL_MAP)
    unmapped = df["income_gt_50k"].isna().sum()
    if unmapped:
        print(f"  WARNING: {unmapped} rows had unmapped label values -- dropping them")
        df = df.dropna(subset=["income_gt_50k"])
    df["income_gt_50k"] = df["income_gt_50k"].astype(int)

    print(f"  Loaded {total:,} rows")
    print(f"  Removed {n_children:,} children ({n_children / total * 100:.1f}%)")
    print(f"  Adults remaining: {len(df):,}")
    print(f"  Class balance: {df['income_gt_50k'].value_counts().to_dict()}")
    return df


# --- Step 2: Handle missing and structural values --------------------------
def handle_missing_and_structural(df: pd.DataFrame) -> pd.DataFrame:
    """Recode genuinely missing values ('?') as 'Unknown' category.

    Business rationale: '?' is distinct from 'Not in universe' (structural).
    Missingness is non-random (concentrated in migration / country-of-birth
    columns, correlated with foreign-born status).  Imputing would introduce
    false signal; a separate category preserves the missingness pattern.

    Args:
        df: Adult-scoped DataFrame from load_and_scope().

    Returns:
        DataFrame with '?' replaced and NaN in hispanic origin filled.
    """
    q_count = 0
    for col in df.select_dtypes("object").columns:
        mask = df[col] == "?"
        n = mask.sum()
        if n:
            df.loc[mask, col] = "Unknown"
            q_count += n

    nan_filled = df["hispanic origin"].isna().sum()
    df["hispanic origin"] = df["hispanic origin"].fillna("Unknown")

    print(f"  Replaced {q_count:,} '?' values with 'Unknown'")
    print(f"  Filled {nan_filled} NaN in 'hispanic origin'")
    return df


# --- Step 3: Engineer new features from EDA findings ----------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived features that address data traps identified during EDA.

    Key transformations (each tied to an EDA finding):
      - wage per hour: stored in *cents*, not dollars (EDA trap #10); convert
        and add hourly-vs-salaried flag.
      - capital gains / dividends: 99999 is a Census top-code censor, not a
        real value (EDA trap #9); flag and log-transform separately.
      - capital losses: heavy right tail; log1p compresses skew for linear models.
      - education: ordinal encoding preserves the monotone income relationship.

    Args:
        df: DataFrame after missing-value handling.

    Returns:
        DataFrame with 9 new engineered columns.
    """
    new_features = []

    # Business rationale: wage field is in cents (most common value 425 ==
    # $4.25 == 1994 federal minimum wage).  Binary flag separates hourly
    # workers from salaried (who show zero).  See EDA Section 2, trap #10.
    df["has_hourly_wage"] = (df["wage per hour"] > 0).astype(int)
    df["wage_per_hour_dollars"] = df["wage per hour"] / 100
    df["wage_per_hour_capped"] = (df["wage per hour"] == WAGE_TOP_CODE).astype(int)
    df.drop(columns=["wage per hour"], inplace=True)
    new_features += ["has_hourly_wage", "wage_per_hour_dollars", "wage_per_hour_capped"]

    # Business rationale: 390 rows have capital gains == 99999 (Census cap);
    # 88% of these are >$50K earners.  Flag preserves near-deterministic signal.
    df["capital_gains_capped"] = (df["capital gains"] == TOP_CODE_VALUE).astype(int)
    df["capital_gains_log"] = np.log1p(df["capital gains"])
    new_features += ["capital_gains_capped", "capital_gains_log"]

    # Business rationale: 25 rows have dividends == 99999; 100% are >$50K.
    df["dividends_capped"] = (df["dividends from stocks"] == TOP_CODE_VALUE).astype(int)
    df["dividends_log"] = np.log1p(df["dividends from stocks"])
    new_features += ["dividends_capped", "dividends_log"]

    # Business rationale: log1p compresses heavy right tail so that linear
    # models and distance-based algorithms are not dominated by outliers.
    df["capital_losses_log"] = np.log1p(df["capital losses"])
    new_features += ["capital_losses_log"]

    # -- Education ordinal encoding -----------------------------------------
    df["education_num"] = df["education"].map(EDUCATION_ORDER)
    unmapped_edu = df["education_num"].isna().sum()
    if unmapped_edu:
        print(f"  WARNING: {unmapped_edu} education values had no ordinal mapping -- filled with median")
        df["education_num"] = df["education_num"].fillna(df["education_num"].median())
    df["education_num"] = df["education_num"].astype(int)
    new_features += ["education_num"]

    print(f"  Created {len(new_features)} new features: {new_features}")
    return df


# --- Step 4: Drop columns with negligible predictive signal ---------------
def drop_low_value_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Remove columns identified as low-signal in EDA Sections 1b and 6.

    Also drops the raw 'label' column (target already extracted to income_gt_50k).
    """
    to_drop = [c for c in COLUMNS_TO_DROP if c in df.columns]
    if "label" in df.columns:
        to_drop.append("label")

    df.drop(columns=to_drop, inplace=True)
    print(f"  Dropped {len(to_drop)} columns: {to_drop}")
    return df


# --- Step 5: Temporal train/test split ------------------------------------
def temporal_split(df: pd.DataFrame):
    """Split by survey year: train on 1994, test on 1995.

    Business rationale: a temporal split mirrors real deployment (model trained
    on past data, applied to future population) and prevents data leakage that
    random splitting would introduce.  EDA Section 1g confirmed stable income
    distributions across both years (chi-squared p > 0.05).

    Weight and year columns are extracted but excluded from feature matrices
    to avoid data leakage (weight is a sampling artifact, year is a
    stratification variable, neither is an individual-level predictor).

    Returns:
        (X_train, X_test, y_train, y_test, w_train, w_test)
    """
    train_df = df[df[YEAR_COL] == 94].copy()
    test_df = df[df[YEAR_COL] == 95].copy()

    y_train = train_df.pop("income_gt_50k")
    y_test = test_df.pop("income_gt_50k")
    # Business rationale: weights used for population-representative metrics,
    # not as training features (that would leak sampling design into model).
    w_train = train_df.pop(WEIGHT_COL)
    w_test = test_df.pop(WEIGHT_COL)
    train_df.drop(columns=[YEAR_COL], inplace=True)
    test_df.drop(columns=[YEAR_COL], inplace=True)

    X_train, X_test = train_df, test_df

    print(f"  X_train: {X_train.shape}  |  X_test: {X_test.shape}")
    print(f"  y_train balance: {y_train.value_counts().to_dict()}")
    print(f"  y_test  balance: {y_test.value_counts().to_dict()}")
    return X_train, X_test, y_train, y_test, w_train, w_test


# --- Step 6: Encode categoricals and scale numerics -----------------------
def encode_and_scale(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """Encode categoricals (one-hot or frequency) and StandardScale numerics.

    Business rationale for dual encoding strategy:
      - Low-cardinality (<=15 unique): one-hot encoding is safe and preserves
        interpretability for linear models and tree-based SHAP explanations.
      - High-cardinality (>15 unique, e.g. state, country of birth, occupation):
        frequency encoding prevents the curse of dimensionality that would
        result from one-hot encoding 40+ sparse binary columns.

    Column alignment ensures the test set has exactly the same schema as train,
    filling 0 for categories unseen in test and dropping extras.

    Args:
        X_train: Training feature DataFrame (from temporal_split).
        X_test:  Test feature DataFrame.

    Returns:
        (X_train, X_test) with all columns numeric and scaled.
    """

    cat_cols = X_train.select_dtypes("object").columns.tolist()
    low_card = [c for c in cat_cols if X_train[c].nunique() <= 15]
    high_card = [c for c in cat_cols if X_train[c].nunique() > 15]

    # Business rationale: frequency encoding maps each category to its
    # training-set proportion, avoiding 40+ sparse columns per feature.
    freq_maps = {}
    for col in high_card:
        freq = X_train[col].value_counts(normalize=True)
        freq_maps[col] = freq
        X_train[col] = X_train[col].map(freq).fillna(0).astype(float)
        X_test[col] = X_test[col].map(freq).fillna(0).astype(float)

    # -- One-hot encoding for low-cardinality columns -----------------------
    X_train = pd.get_dummies(X_train, columns=low_card, dtype=int)
    X_test = pd.get_dummies(X_test, columns=low_card, dtype=int)

    # -- Align columns (test may have unseen categories or miss some) -------
    missing_in_test = set(X_train.columns) - set(X_test.columns)
    extra_in_test = set(X_test.columns) - set(X_train.columns)
    for col in missing_in_test:
        X_test[col] = 0
    X_test = X_test[X_train.columns]

    if missing_in_test:
        print(f"  Added {len(missing_in_test)} missing columns to test (filled 0)")
    if extra_in_test:
        print(f"  Dropped {len(extra_in_test)} extra columns from test")

    # -- StandardScaler on numeric columns ----------------------------------
    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    scaler = StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])

    print(f"  Total features after encoding: {X_train.shape[1]}")
    print(f"  One-hot encoded ({len(low_card)}): {low_card}")
    print(f"  Frequency encoded ({len(high_card)}): {high_card}")
    return X_train, X_test


# --- Master pipeline: orchestrates Steps 1-6 in order ---------------------
def build_pipeline():
    """Execute the full 6-step preprocessing pipeline and return modelling-ready data.

    Returns:
        (X_train, X_test, y_train, y_test, w_train, w_test)
    """
    print("=" * 60)
    print("  PREPROCESSING PIPELINE")
    print("=" * 60)

    print("\n[Step 1] Loading & scoping ...")
    df = load_and_scope()

    print("\n[Step 2] Handling missing / structural values ...")
    df = handle_missing_and_structural(df)

    print("\n[Step 3] Engineering features ...")
    df = engineer_features(df)

    print("\n[Step 4] Dropping low-value columns ...")
    df = drop_low_value_columns(df)

    print("\n[Step 5] Temporal train/test split ...")
    X_train, X_test, y_train, y_test, w_train, w_test = temporal_split(df)

    print("\n[Step 6] Encoding & scaling ...")
    X_train, X_test = encode_and_scale(X_train, X_test)

    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  X_train: {X_train.shape}")
    print(f"  X_test:  {X_test.shape}")
    print(f"  y_train: {y_train.value_counts().to_dict()}")
    print(f"  y_test:  {y_test.value_counts().to_dict()}")

    return X_train, X_test, y_train, y_test, w_train, w_test


if __name__ == "__main__":
    build_pipeline()
