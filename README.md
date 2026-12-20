# Calibration and generalization of neoantigen immunogenicity predictors under HLA and cohort shift

Analysis code and compact result summaries for the manuscript *Calibration and
generalization of neoantigen immunogenicity predictors under HLA and cohort
shift*.

## Contents

- `src/` — preprocessing, HLA normalisation and supertype mapping, ESM-2
  feature extraction, split strategies, baseline predictors (MHCflurry,
  ESM-2 MLP/LR), calibration methods (temperature scaling, isotonic,
  prior-shift correction, BBSE variants, conformal), metrics, bootstrap
  utilities, experiment runners and figure generation.
- `analysis/` — cohort provenance audit, five-seed re-analysis with bootstrap /
  Murphy / BBSE diagnostics, peptide-grouped split sensitivity, label-mapping
  sensitivity, holdout ablation, and supplementary-table and figure generators.
- `tutorial.py` — recomputes ECE, AUC and Brier from cached predictions and
  prints the holdout ablation.
- `expected_outputs.txt` — expected output of `tutorial.py`.
- `requirements.txt` — pinned dependency versions.

## Data

The upstream datasets are public:

- DeepImmuno — https://github.com/frankligy/DeepImmuno
- ITSNdb — https://github.com/elmerfer/ITSNdb
- NeoVax (Ott et al., *Nature* 2017) — https://doi.org/10.1038/nature22991 and
  https://github.com/openvax/ott-wu-2017-data

Large derived artefacts (per-record labels, per-sample predictions and split
manifests) are not stored in the repository. They are regenerated
deterministically from the upstream data by the scripts below, using the fixed
seeds and split definitions in `analysis/`.

## Environment

Python 3.12.14; exact versions in `requirements.txt`. The tutorial needs only
numpy, pandas and scikit-learn. The full pipeline additionally uses PyTorch
(Apple MPS or CPU), `fair-esm` and `mhcflurry`.

## Commands

Run from the repository root so that `src` and `analysis` resolve. Create
`results/` and `figures/` first; the scripts write there.

```
mkdir -p results figures
python -m analysis.cohort_audit
python -m analysis.reanalyze
python -m analysis.peptide_split
python -m analysis.label_sensitivity
python -m analysis.make_main_tables
python -m analysis.make_supp_tables
python -m analysis.regenerate_figures
python tutorial.py
```

The single-run pipeline is `python -m src.experiment`; the five-seed runner is
`python -m src.multiseed`.

## Expected results

MHCflurry produces a binding-affinity proxy rather than an immunogenicity
probability: on TESLA its raw-proxy ECE is 0.513, temperature scaling gives
0.441, and isotonic regression 0.359. After correcting the BBSE matrix
orientation, IsoBBSE gives ECE 0.642, worse than isotonic, and on NeoVax it
matches a constant baseline (0.147 vs. 0.145). Under HLA-supertype holdout,
the full model is weak and the held-out one-hot column hurts: zeroing it raises
B44 AUC from 0.431 to 0.545 (peptide-only 0.621). A3 is the exception.
