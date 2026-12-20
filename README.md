# Calibration and generalization of neoantigen immunogenicity predictors under HLA and cohort shift

Analysis code and compact result summaries for the manuscript *Calibration and
generalization of neoantigen immunogenicity predictors under HLA and cohort
shift*.

This repository is a code-and-summary view of the project. The full
reproducibility package — derived per-record labels, cached per-sample
predictions, and the complete split manifests — is provided separately as
**Supplementary Code S1** with the manuscript. Anything that needs those large
artefacts is marked below.

## Contents

- `src/` — preprocessing, HLA normalisation and supertype mapping, ESM-2
  feature extraction, split strategies, baseline predictors (MHCflurry,
  ESM-2 MLP/LR), calibration methods (temperature scaling, isotonic, prior-shift
  correction and BBSE variants, conformal), metrics, bootstrap utilities and the
  experiment runners (`experiment.py`, `multiseed.py`) plus figure generation.
- `analysis/` — revision analyses: cohort provenance audit, five-seed
  re-analysis with bootstrap / Murphy / BBSE diagnostics, peptide-grouped split
  sensitivity, label-mapping sensitivity, holdout ablation, and the
  supplementary-table and figure generators.
- `data/five_seed_runs.json` — per-seed metrics for all five seeds.
- `data/holdout_table.json` — five-seed holdout aggregate (AUC/ECE/controls).
- `data/holdout_ablation.json` — full / zeroed / peptide-only holdout AUC
  (five-seed summary).
- `tutorial.py` — recomputes ECE, AUC and Brier from cached predictions and
  prints the holdout ablation.
- `expected_outputs.txt` — the exact expected output of `tutorial.py`.
- `requirements.txt` — pinned dependency versions.

Not included here (part of Supplementary Code S1): `data/derived_labels.csv`,
`data/predictions_seed42.json`, `data/holdout_predictions_seed42.json`,
`data/split_manifest_holdout_seed42.csv` and
`data/split_manifest_peptide_group_seed42.csv`.

## Environment

Python 3.12.14; exact versions in `requirements.txt`. The tutorial needs only
numpy, pandas and scikit-learn. The full pipeline additionally uses PyTorch
(Apple MPS or CPU), `fair-esm` and `mhcflurry`.

## Commands

Copy the Supplementary Code S1 `data/` files into `data/` first, then run
everything from the repository root so that `src` and `analysis` resolve.

Recompute the tutorial table from the cached seed-42 predictions:

```
python tutorial.py
```

Output should match `expected_outputs.txt`.

Cohort provenance audit (record counts, unique peptides, patients, label
mapping and train/test overlap; no model fitting — needs the upstream datasets
only):

```
python -m analysis.cohort_audit
```

Full five-seed re-analysis, holdout ablation and bootstrap intervals (about
5.5 minutes on an Apple M-series machine; needs the upstream datasets and the
ESM-2 embedding cache):

```
python -m analysis.reanalyze
```

Peptide-grouped split sensitivity analysis, label-mapping sensitivity, and the
table/figure generators:

```
python -m analysis.peptide_split
python -m analysis.label_sensitivity
python -m analysis.make_main_tables
python -m analysis.make_supp_tables
python -m analysis.regenerate_figures
```

The original single-run pipeline behind the first submission is
`python -m src.experiment`; the five-seed runner is `python -m src.multiseed`.

## Expected results

Raw calibration error is large under shift and survives monotone
recalibration; on TESLA, MHCflurry ECE is 0.513 raw, 0.441 after temperature
scaling and 0.057 for IsoBBSE, but the constant-prevalence control also gives
0.057, which identifies the improvement as a collapse artifact. Under HLA
supertype holdout, ESM2MLP generalization is weak and the held-out one-hot
column actively hurts: zeroing it raises B44 AUC from 0.399 to 0.521.

## Upstream datasets

Upstream files are not redistributed here; only derived labels, predictions and
result summaries are provided.

- DeepImmuno — https://github.com/frankligy/DeepImmuno
- ITSNdb — https://github.com/elmerfer/ITSNdb
- NeoVax (Ott et al., *Nature* 2017) supplementary data —
  https://doi.org/10.1038/nature22991 and the OpenVax distribution
  https://github.com/openvax/ott-wu-2017-data
