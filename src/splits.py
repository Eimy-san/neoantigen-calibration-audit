"""Distribution-shift split strategies for ShiftCalib-Neo."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def random_split(df, test_size=0.2, val_size=0.125, seed=42):
    """Standard random split. Returns (train, val, test) dataframes.

    val_size is fraction of the original (not of train), so 0.125 gives
    roughly 70/10/20 train/val/test.
    """
    train_val, test = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=df["label_bin"]
    )
    train, val = train_test_split(
        train_val,
        test_size=val_size / (1 - test_size),
        random_state=seed,
        stratify=train_val["label_bin"],
    )
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def supertype_holdout_split(df, holdout_supertypes, val_size=0.15, seed=42):
    """Hold out entire HLA supertype(s) as test set.

    Tests robustness to HLA distribution shift.
    Returns (train, val, test) where test contains only held-out supertypes
    and train/val contain only non-held-out supertypes.
    """
    is_holdout = df["supertype"].isin(holdout_supertypes)
    test = df[is_holdout].reset_index(drop=True)
    train_val = df[~is_holdout].reset_index(drop=True)

    if len(train_val) < 4 or train_val["label_bin"].nunique() < 2:
        return train_val, train_val, test

    train, val = train_test_split(
        train_val,
        test_size=val_size,
        random_state=seed,
        stratify=train_val["label_bin"]
        if train_val["label_bin"].nunique() > 1
        else None,
    )
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def leave_one_tumor_out(df, holdout_tumor):
    """Leave-one-tumor-type-out split for ITSNdb.

    Returns (train, val, test) where test contains only the holdout tumor type.
    """
    test = df[df["tumor_type"] == holdout_tumor].reset_index(drop=True)
    train_val = df[df["tumor_type"] != holdout_tumor].reset_index(drop=True)

    if len(train_val) < 4 or train_val["label_bin"].nunique() < 2:
        return train_val, train_val, test

    train, val = train_test_split(
        train_val,
        test_size=0.15,
        random_state=42,
        stratify=train_val["label_bin"],
    )
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def cross_source_split(train_df, test_df, val_frac=0.15, seed=42):
    """Train on one dataset, test on another (cross-source shift).

    Returns (train, val, test).
    """
    train, val = train_test_split(
        train_df,
        test_size=val_frac,
        random_state=seed,
        stratify=train_df["label_bin"] if train_df["label_bin"].nunique() > 1 else None,
    )
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def get_supertype_distribution(df):
    """Return supertype frequency distribution as a dict."""
    counts = df["supertype"].value_counts()
    return {st: count for st, count in counts.items()}


def compute_distribution_distance(dist1, dist2):
    """Total variation distance between two supertype distributions."""
    all_st = set(dist1.keys()) | set(dist2.keys())
    total = sum(abs(dist1.get(st, 0) - dist2.get(st, 0)) for st in all_st)
    return total / 2


def summarize_split(train, val, test, name=""):
    """Print summary of a split."""
    print(f"\n--- Split: {name} ---")
    for split_name, split_df in [("train", train), ("val", val), ("test", test)]:
        n = len(split_df)
        pos = split_df["label_bin"].sum()
        sts = split_df["supertype"].nunique() if "supertype" in split_df.columns else 0
        print(
            f"  {split_name}: N={n}, Pos={pos} ({100 * pos / max(n, 1):.1f}%), #ST={sts}"
        )


ALL_SPLITS = {
    "random": "Random 70/10/20 split (no shift)",
    "supertype_A2": "Hold out HLA-A2 supertype (HLA shift)",
    "supertype_A3": "Hold out HLA-A3 supertype",
    "supertype_B7": "Hold out HLA-B7 supertype",
    "supertype_B44": "Hold out HLA-B44 supertype",
    "cross_source": "Train DeepImmuno, test ITSNdb (dataset shift)",
    "cross_cohort": "Train DeepImmuno-train, test DeepImmuno-test (cohort shift)",
}
