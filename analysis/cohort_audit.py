"""Cohort provenance audit for the Scientific Reports revision.

Produces the numbers quoted in the Data / Methods subsections and in the
point-by-point response: record counts, unique peptides, patients, label
mapping and train/test overlap. Pure data inspection; no model fitting.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import (
    load_deepimmuno_test,
    load_deepimmuno_train,
    load_itsndb,
    load_itsndb_clean,
    load_itsndb_val,
    load_neovax,
)

OUT = Path(__file__).parent.parent / "results" / "cohort_audit.json"


def _summary(df, name):
    return {
        "cohort": name,
        "records": int(len(df)),
        "unique_peptides": int(df["peptide"].nunique()),
        "positives": int(df["label_bin"].sum()),
        "prevalence": float(df["label_bin"].mean()),
        "unique_supertypes": sorted(df["supertype"].dropna().unique().tolist()),
    }


def main():
    di_train = load_deepimmuno_train()
    di_test = load_deepimmuno_test()
    itsndb = load_itsndb()
    itsndb_clean = load_itsndb_clean()
    itsndb_val = load_itsndb_val()
    neovax = load_neovax()

    out = {
        "cohorts": [
            _summary(di_train, "DeepImmuno Train (IEDB-derived)"),
            _summary(di_test, "DeepImmuno Test (TESLA)"),
            _summary(itsndb, "ITSNdb"),
            _summary(itsndb_clean, "ITSNdb-Clean"),
            _summary(itsndb_val, "ITSNdb-Val"),
            _summary(neovax, "NeoVax (expanded)"),
        ]
    }

    # DeepImmuno binary label mapping and sensitivity
    raw_train = pd.read_csv(
        Path("data/DeepImmuno/reproduce/data/remove0123_sample100.csv")
    )
    lab = raw_train["immunogenicity"].astype(str).str.strip()
    out["deepimmuno_labels"] = {
        "counts": {k: int(v) for k, v in lab.value_counts().items()},
        "primary_rule": "Positive only",
        "primary_positives": int((lab.str.lower() == "positive").sum()),
        "expanded_rule": "Positive + Positive-Low + Positive-Intermediate + Positive-High",
        "expanded_positives": int(lab.str.lower().str.startswith("positive").sum()),
        "expanded_prevalence": float(lab.str.lower().str.startswith("positive").mean()),
        "primary_prevalence": float((lab.str.lower() == "positive").mean()),
    }

    # DeepImmuno test patient structure and overlap
    tr_pep = set(di_train["peptide"])
    te_pep = set(di_test["peptide"])
    out["deepimmuno_overlap"] = {
        "train_unique": len(tr_pep),
        "test_unique": len(te_pep),
        "shared_unique": len(tr_pep & te_pep),
        "test_patients": int(di_test["patient"].nunique()),
        "test_records_per_patient": {
            str(k): int(v) for k, v in di_test["patient"].value_counts().items()
        },
    }

    # ITSNdb-Val ascertainment table (Reviewer 1, point 1)
    val = pd.read_csv("data/ITSNdb/data/Val_dataset.csv")
    ct = pd.crosstab(val["Origin"], val["Sample"])
    out["itsndb_val_ascertainment"] = {
        "origin_by_label": {
            str(idx): {str(c): int(ct.loc[idx, c]) for c in ct.columns}
            for idx in ct.index
        },
        "all_positives_non_snv": bool(
            (ct.loc[ct.index != "SNV", "Pos"].sum() == int(ct["Pos"].sum()))
        ),
        "all_negatives_snv": bool((ct.loc["SNV", "Neg"] == int(ct["Neg"].sum()))),
        "origin_matched_negatives_available": bool(
            (ct.loc[ct.index != "SNV", "Neg"].sum() > 0)
        ),
    }

    # ITSNdb overlap
    out["itsndb_overlap"] = {
        "records": int(len(itsndb)),
        "overlap_with_di_train": int(itsndb["peptide"].isin(tr_pep).sum()),
        "clean_records": int(len(itsndb_clean)),
    }

    # NeoVax mapping (Reviewer 2, point 3)
    imp = pd.read_csv("data/NeoVax/immunizing-peptides.csv")
    src4 = pd.read_csv("data/NeoVax/Supplemental information 4.csv")
    out["neovax"] = {
        "analyzed_records": int(len(neovax)),
        "unique_immunizing_peptides": int(imp["Immunizing peptide sequence"].nunique()),
        "patients": int(neovax["Patient"].nunique()),
        "length_min": int(neovax["peptide"].str.len().min()),
        "length_max": int(neovax["peptide"].str.len().max()),
        "length_mean": float(neovax["peptide"].str.len().mean()),
        "positive_records": int(neovax["label_bin"].sum()),
        "per_patient": {
            str(p): {
                "records": int(g.shape[0]),
                "positives": int(g["label_bin"].sum()),
            }
            for p, g in neovax.groupby("Patient")
        },
        "supp_table4_records": int(len(src4)),
        "supp_table4_columns": list(src4.columns),
        "class1_alleles_per_patient": {
            str(p): int(g.shape[0])
            for p, g in pd.read_csv("data/NeoVax/patient-class1-alleles.csv").groupby(
                "patient"
            )
        },
    }

    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT}")
    for c in out["cohorts"]:
        print(
            f"{c['cohort']:38s} n={c['records']:5d} uniq={c['unique_peptides']:5d} "
            f"pos={c['positives']:4d} prev={c['prevalence']:.4f}"
        )
    print(
        "deepimmuno shared unique peptides:", out["deepimmuno_overlap"]["shared_unique"]
    )
    print(
        "ITSNdb-Val origin-matched negatives available:",
        out["itsndb_val_ascertainment"]["origin_matched_negatives_available"],
    )


if __name__ == "__main__":
    main()
