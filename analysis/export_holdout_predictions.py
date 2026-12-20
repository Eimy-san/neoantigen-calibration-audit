"""Export per-sample holdout predictions for the reproducibility package."""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.baselines import ESM2MLPPredictor
from src.data_loader import load_all_datasets
from src.multiseed import _set_seed
from src.splits import supertype_holdout_split

try:
    from revision.analysis.reanalyze import build_lookup, features, peptide_features
except ImportError:  # reproducibility package layout
    from analysis.reanalyze import build_lookup, features, peptide_features
from src.features import SUPERTYPE_LIST

OUT = Path(__file__).parent.parent / "results" / "holdout_predictions_seed42.json"


def main():
    ds = load_all_datasets()
    E, idx = build_lookup(ds)
    di = ds["deepimmuno_train"]
    out = {}
    _set_seed(42)
    for st in ["A2", "A3", "B7", "B44"]:
        tr, va, te = supertype_holdout_split(di, [st])
        tp = set(te["peptide"])
        tr = tr[~tr["peptide"].isin(tp)].reset_index(drop=True)
        va = va[~va["peptide"].isin(tp)].reset_index(drop=True)
        es, cal = train_test_split(
            va, test_size=0.5, random_state=42, stratify=va["label_bin"]
        )
        es, cal = es.reset_index(drop=True), cal.reset_index(drop=True)
        Xtr, Xes, Xcal, Xte = (features(d, E, idx) for d in (tr, es, cal, te))
        ytr = tr["label_bin"].values.astype(np.float32)
        yes = es["label_bin"].values.astype(np.float32)
        full = ESM2MLPPredictor(Xtr.shape[1])
        full.fit(Xtr, ytr, Xes, yes, epochs=80, lr=1e-3, batch_size=256, patience=10)
        Xte0 = Xte.copy()
        Xte0[:, 480 + SUPERTYPE_LIST.index(st)] = 0.0
        pep = ESM2MLPPredictor(480)
        Xp = [peptide_features(d, E, idx) for d in (tr, es, cal, te)]
        pep.fit(Xp[0], ytr, Xp[1], yes, epochs=80, lr=1e-3, batch_size=256, patience=10)
        out[st] = {
            "y": te["label_bin"].values.astype(int).tolist(),
            "supertype": te["supertype"].tolist(),
            "peptide": te["peptide"].tolist(),
            "full": full.predict(Xte).tolist(),
            "zeroed": full.predict(Xte0).tolist(),
            "peptide_only": pep.predict(Xp[3]).tolist(),
        }
        print(st, "done", flush=True)
    OUT.write_text(json.dumps(out))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
