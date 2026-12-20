"""Assemble the shipped data parts into the files used by tutorial.py."""

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PARTS = HERE / "data" / "parts"
DATA = HERE / "data"
DATA.mkdir(exist_ok=True)


def main():
    # per-record labels
    frames = [pd.read_csv(p) for p in sorted((PARTS / "labels").glob("*.csv"))]
    pd.concat(frames, ignore_index=True).to_csv(DATA / "derived_labels.csv", index=False)

    # seed-42 predictions
    preds = {}
    for p in sorted((PARTS / "predictions").glob("*.json")):
        preds[p.stem.replace("__", "|")] = json.loads(p.read_text())
    (DATA / "predictions_seed42.json").write_text(json.dumps(preds))

    # holdout predictions, one chunk per supertype
    hold = {}
    for st in ("A2", "A3", "B7", "B44"):
        merged = {}
        chunks = sorted((PARTS / "holdout").glob(f"{st}_*.json"),
                        key=lambda p: int(p.stem.rsplit("_", 1)[1]))
        for p in chunks:
            part = json.loads(p.read_text())
            for k, v in part.items():
                if isinstance(v, list):
                    merged.setdefault(k, []).extend(v)
                else:
                    merged[k] = v
        hold[st] = merged
    (DATA / "holdout_predictions_seed42.json").write_text(json.dumps(hold))

    # five-seed metrics
    runs = {}
    for p in sorted((PARTS / "five_seed").glob("seed_*.json")):
        runs[p.stem.split("_", 1)[1]] = json.loads(p.read_text())
    (DATA / "five_seed_runs.json").write_text(json.dumps(runs))

    # split manifests
    frames = []
    for st in ("A2", "A3", "B7", "B44"):
        frames += [pd.read_csv(p) for p in sorted(
            (PARTS / "manifests").glob(f"holdout_{st}_*.csv"))]
    pd.concat(frames, ignore_index=True).to_csv(
        DATA / "split_manifest_holdout_seed42.csv", index=False)

    frames = [pd.read_csv(p) for p in sorted(
        (PARTS / "manifests").glob("peptide_group_seed42_*.csv"))]
    pd.concat(frames, ignore_index=True).to_csv(
        DATA / "split_manifest_peptide_group_seed42.csv", index=False)

    for name in ("holdout_table.json", "holdout_ablation.json"):
        (DATA / name).write_bytes((PARTS / name).read_bytes())

    print("assembled data files in", DATA)


if __name__ == "__main__":
    main()
