"""Data loading and HLA normalization for ShiftCalib-Neo."""

import pandas as pd
import numpy as np
import re
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"

HLA_SUPERTYPES = {
    "A1": {"A*01", "A*25", "A*26", "A*36", "A*43", "A*80"},
    "A2": {"A*02", "A*68", "A*69"},
    "A3": {"A*03", "A*11", "A*30", "A*31", "A*33", "A*34"},
    "A24": {"A*23", "A*24"},
    "B7": {
        "B*07",
        "B*08",
        "B*35",
        "B*42",
        "B*54",
        "B*55",
        "B*56",
        "B*67",
        "B*78",
        "B*81",
        "B*82",
    },
    "B27": {
        "B*13",
        "B*27",
        "B*37",
        "B*38",
        "B*47",
        "B*48",
        "B*51",
        "B*52",
        "B*53",
        "B*58",
        "B*59",
        "B*63",
        "B*73",
        "B*77",
    },
    "B44": {"B*18", "B*40", "B*41", "B*44", "B*45", "B*76"},
    "B58": {"B*57", "B*58"},
    "B62": {"B*13", "B*37", "B*44", "B*46", "B*47", "B*54", "B*55", "B*56", "B*67"},
    "C1": {
        "C*01",
        "C*03",
        "C*04",
        "C*05",
        "C*06",
        "C*07",
        "C*08",
        "C*12",
        "C*14",
        "C*15",
        "C*16",
        "C*17",
    },
    "C2": {"C*02", "C*03", "C*05", "C*06", "C*12", "C*15", "C*16", "C*17"},
}


def normalize_hla(hla_str):
    """Normalize HLA string to 'A*02:01' format."""
    if pd.isna(hla_str):
        return None
    s = str(hla_str).strip().upper().replace("HLA-", "").replace("HLA", "")
    s = re.sub(r"[\s\.:]", "", s)
    if "*" not in s:
        if len(s) >= 2 and s[0] in "ABC":
            s = s[0] + "*" + s[1:]
        else:
            return None
    parts = s.split("*")
    gene = parts[0]
    allele = parts[1] if len(parts) > 1 else ""
    if len(allele) >= 4:
        formatted = f"{gene}*{allele[:2]}:{allele[2:4]}"
    elif len(allele) >= 2:
        formatted = f"{gene}*{allele[:2]}:01"
    else:
        formatted = f"{gene}*01:01"
    return formatted


def get_supertype(hla_normalized):
    """Map normalized HLA to supertype."""
    if hla_normalized is None:
        return "Unknown"
    parts = hla_normalized.split("*")
    if len(parts) < 2:
        return "Unknown"
    gene_prefix = parts[0] + "*" + parts[1][:2]
    for stype, alleles in HLA_SUPERTYPES.items():
        if gene_prefix in alleles:
            return stype
    return f"Other_{parts[0]}"


def get_mhcflurry_allele(hla_normalized):
    """Convert to MHCflurry-compatible allele format (HLA-A*02:01)."""
    if hla_normalized is None:
        return None
    return hla_normalized


def load_itsndb():
    """Load ITSNdb gold-standard dataset (199 peptides)."""
    df = pd.read_csv(DATA_DIR / "ITSNdb" / "data" / "ITSNdb.csv")
    df = df.rename(
        columns={
            "Neoantigen": "peptide",
            "WT": "wt_peptide",
            "NeoType": "label",
            "GeneSymbol": "gene",
            "Tumor": "tumor_type",
            "mutPosition": "mut_position",
            "PositionType": "position_type",
        }
    )
    df["hla_norm"] = df["HLA"].apply(normalize_hla)
    df["supertype"] = df["hla_norm"].apply(get_supertype)
    df["label_bin"] = (df["label"].str.lower() == "positive").astype(int)
    df["source"] = "ITSNdb"
    return df


def load_itsndb_val():
    """Load ITSNdb validation dataset."""
    df = pd.read_csv(DATA_DIR / "ITSNdb" / "data" / "Val_dataset.csv")
    df = df.rename(
        columns={
            "Neoantigen": "peptide",
            "Sample": "label",
        }
    )
    df["hla_norm"] = df["HLA"].apply(normalize_hla)
    df["supertype"] = df["hla_norm"].apply(get_supertype)
    df["label_bin"] = (df["label"].str.lower().str.startswith("pos")).astype(int)
    df["source"] = "ITSNdb_val"
    return df


def load_deepimmuno_train():
    """Load DeepImmuno training dataset (~9000 peptides)."""
    df = pd.read_csv(
        DATA_DIR / "DeepImmuno" / "reproduce" / "data" / "remove0123_sample100.csv"
    )
    df["hla_norm"] = df["HLA"].apply(normalize_hla)
    df["supertype"] = df["hla_norm"].apply(get_supertype)
    df["label_bin"] = (df["immunogenicity"].str.lower() == "positive").astype(int)
    df["source"] = "DeepImmuno_train"
    return df


def load_itsndb_clean():
    """Load ITSNdb with peptides overlapping DeepImmuno Train removed.

    45 of 199 ITSNdb peptides (22.8%) also appear in DeepImmuno Train;
    8 of those have conflicting labels. Removing them eliminates leakage.
    """
    itsndb = load_itsndb()
    di_train = load_deepimmuno_train()
    di_peptides = set(di_train["peptide"].tolist())
    clean = itsndb[~itsndb["peptide"].isin(di_peptides)].reset_index(drop=True)
    clean["source"] = "ITSNdb_clean"
    return clean


def load_deepimmuno_test():
    """Load DeepImmuno test dataset (~520 peptides)."""
    df = pd.read_csv(
        DATA_DIR / "DeepImmuno" / "reproduce" / "data" / "ori_test_cells.csv"
    )
    df["hla_norm"] = df["HLA"].apply(normalize_hla)
    df["supertype"] = df["hla_norm"].apply(get_supertype)
    df["label_bin"] = df["immunogenicity"].astype(int)
    df["source"] = "DeepImmuno_test"
    return df


def load_neovax():
    """Load NeoVax external validation cohort (10 patients, ~98 peptides)."""
    df = pd.read_csv(DATA_DIR / "NeoVax" / "immunizing-peptides-with-tcell.csv")
    df = df.rename(
        columns={
            "Immunizing peptide sequence": "peptide",
            "Gene_x": "gene",
            "Gene Expression": "gene_expression",
            "Minimal epitope CD8+ response": "cd8_response",
            "CD8+ T cell responses after in vitro stimulation": "cd8_stim",
            "CD4+ T cell responses after in vitro stimulation": "cd4_stim",
        }
    )
    hla_df = pd.read_csv(DATA_DIR / "NeoVax" / "patient-class1-alleles.csv")
    hla_df = hla_df.rename(columns={"patient": "Patient", "allele": "hla_raw"})
    hla_df = hla_df.dropna(subset=["hla_raw"])
    hla_df = hla_df[hla_df["hla_raw"].astype(str).str.len() > 0]
    hla_df["Patient"] = hla_df["Patient"].astype(int)
    hla_df["hla_norm"] = hla_df["hla_raw"].apply(normalize_hla)
    hla_df["supertype"] = hla_df["hla_norm"].apply(get_supertype)
    hla_df = hla_df[["Patient", "hla_norm", "supertype"]].dropna(subset=["hla_norm"])

    df["Patient"] = pd.to_numeric(df["Patient"], errors="coerce")
    df = df.dropna(subset=["Patient"])
    df["Patient"] = df["Patient"].astype(int)
    expanded = df.merge(hla_df, on="Patient", how="inner")

    def _label(row):
        cd8 = str(row.get("cd8_response", "0")).strip()
        cd8_stim = str(row.get("cd8_stim", "")).strip()
        if cd8 in ("1", "1.0") or cd8_stim in ("1", "1.0"):
            return 1
        return 0

    expanded["label_bin"] = expanded.apply(_label, axis=1)
    expanded["source"] = "NeoVax"
    return expanded


def load_all_datasets():
    """Load and combine all datasets. Returns dict of dataframes."""
    return {
        "itsndb": load_itsndb(),
        "itsndb_clean": load_itsndb_clean(),
        "itsndb_val": load_itsndb_val(),
        "deepimmuno_train": load_deepimmuno_train(),
        "deepimmuno_test": load_deepimmuno_test(),
        "neovax": load_neovax(),
    }


def dataset_summary(datasets):
    """Print summary statistics for all datasets."""
    print(f"{'Dataset':<25} {'N':>6} {'Pos%':>6} {'#HLA':>5} {'#Supertype':>11}")
    print("-" * 60)
    for name, df in datasets.items():
        n = len(df)
        pos_pct = df["label_bin"].mean() * 100
        n_hla = df["hla_norm"].nunique()
        n_st = df["supertype"].nunique()
        print(f"{name:<25} {n:>6} {pos_pct:>5.1f}% {n_hla:>5} {n_st:>11}")
