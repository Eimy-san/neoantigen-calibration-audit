# Data parts

`parts/` contains the derived labels, per-sample predictions, split manifests
and compact five-seed summaries, split into small files for version control.

Run `python assemble_data.py` from the repository root to reconstruct:

- `data/derived_labels.csv`
- `data/predictions_seed42.json`
- `data/holdout_predictions_seed42.json`
- `data/five_seed_runs.json`
- `data/split_manifest_holdout_seed42.csv`
- `data/split_manifest_peptide_group_seed42.csv`
- `data/holdout_table.json`
- `data/holdout_ablation.json`

`tutorial.py` calls the assembler automatically if the assembled files are
absent.
