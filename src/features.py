"""ESM-2 peptide embeddings and feature construction for ShiftCalib-Neo."""

import hashlib
import numpy as np
import pandas as pd
import torch
from pathlib import Path

CACHE_DIR = Path(__file__).parent.parent / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

_ESM_MODEL = None
_ESM_ALPHABET = None
_ESM_BATCH_CONVERT = None
_DEVICE = None


def _get_device():
    global _DEVICE
    if _DEVICE is None:
        _DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
    return _DEVICE


def _load_esm():
    global _ESM_MODEL, _ESM_ALPHABET, _ESM_BATCH_CONVERT
    if _ESM_MODEL is not None:
        return _ESM_MODEL, _ESM_ALPHABET, _ESM_BATCH_CONVERT
    import esm

    model, alphabet = esm.pretrained.esm2_t12_35M_UR50D()
    device = _get_device()
    model = model.to(device)
    model.eval()
    batch_converter = alphabet.get_batch_converter()
    _ESM_MODEL = model
    _ESM_ALPHABET = alphabet
    _ESM_BATCH_CONVERT = batch_converter
    return model, alphabet, batch_converter


def _peptide_hash(peptides):
    h = hashlib.md5("|".join(sorted(peptides)).encode()).hexdigest()[:12]
    return f"esm2_35M_{h}"


STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")


def _sanitize_peptide(pep):
    """Uppercase and replace non-standard residues with 'G'."""
    pep = str(pep).upper()
    return "".join(c if c in STANDARD_AA else "G" for c in pep)


def extract_esm2_embeddings(peptides, batch_size=64, cache_key=None):
    """Extract mean-pooled ESM-2 35M embeddings for a list of peptides.

    Returns (N, 480) numpy array. Results are cached to disk.
    """
    peptides = [_sanitize_peptide(p) for p in peptides]
    if cache_key is None:
        cache_key = _peptide_hash(peptides)
    cache_path = CACHE_DIR / f"{cache_key}.npz"

    if cache_path.exists():
        data = np.load(cache_path)
        if "embeddings" in data and len(data["embeddings"]) == len(peptides):
            return data["embeddings"]

    model, alphabet, batch_converter = _load_esm()
    assert batch_converter is not None
    device = _get_device()
    embeddings = np.zeros((len(peptides), model.embed_dim), dtype=np.float32)

    with torch.no_grad():
        for start in range(0, len(peptides), batch_size):
            batch_peps = peptides[start : start + batch_size]
            data = [(f"seq{i}", p) for i, p in enumerate(batch_peps)]
            _, _, batch_tokens = batch_converter(data)
            batch_tokens = batch_tokens.to(device)
            results = model(batch_tokens, repr_layers=[12], return_contacts=False)
            token_rep = results["representations"][12]

            for j in range(len(batch_peps)):
                seq_len = len(batch_peps[j]) + 2
                emb = token_rep[j, 1 : seq_len - 1, :].mean(dim=0).cpu().numpy()
                embeddings[start + j] = emb

    np.savez(
        cache_path, embeddings=embeddings, peptides=np.array(peptides, dtype=object)
    )
    return embeddings


SUPERTYPE_LIST = [
    "A1",
    "A2",
    "A3",
    "A24",
    "B7",
    "B27",
    "B44",
    "B58",
    "B62",
    "C1",
    "C2",
]


def encode_supertype_onehot(supertypes, dim=None):
    """One-hot encode HLA supertypes. Unknown -> uniform vector."""
    if dim is None:
        dim = len(SUPERTYPE_LIST)
    st_to_idx = {st: i for i, st in enumerate(SUPERTYPE_LIST)}
    mat = np.zeros((len(supertypes), dim), dtype=np.float32)
    for i, st in enumerate(supertypes):
        if st in st_to_idx:
            mat[i, st_to_idx[st]] = 1.0
        else:
            mat[i, :] = 1.0 / dim
    return mat


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


def encode_peptide_onehot(peptides, max_len=11):
    """One-hot encode peptide sequences (20 AA × max_len)."""
    aa_to_idx = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
    mat = np.zeros((len(peptides), max_len, 20), dtype=np.float32)
    for i, pep in enumerate(peptides):
        for j, aa in enumerate(pep[:max_len]):
            if aa in aa_to_idx:
                mat[i, j, aa_to_idx[aa]] = 1.0
    return mat


def build_feature_matrix(
    df, use_esm2=True, use_supertype=True, use_binding=False, binding_scores=None
):
    """Build combined feature matrix for a dataframe.

    Returns (N, D) numpy array and a dict of component names -> dims.
    """
    peptides = df["peptide"].tolist()
    components = {}
    parts = []

    if use_esm2:
        emb = extract_esm2_embeddings(peptides)
        parts.append(emb)
        components["esm2"] = emb.shape[1]

    if use_supertype:
        st_oh = encode_supertype_onehot(df["supertype"].tolist())
        parts.append(st_oh)
        components["supertype"] = st_oh.shape[1]

    if use_binding and binding_scores is not None:
        binding = np.asarray(binding_scores, dtype=np.float32).reshape(-1, 1)
        parts.append(binding)
        components["binding"] = 1

    features = np.concatenate(parts, axis=1) if parts else np.zeros((len(df), 0))
    return features, components


def precompute_all_embeddings(datasets):
    """Precompute and cache ESM-2 embeddings for all peptides across datasets."""
    all_peptides = set()
    for df in datasets.values():
        all_peptides.update(df["peptide"].tolist())
    all_peptides = sorted(all_peptides)
    print(f"Precomputing ESM-2 embeddings for {len(all_peptides)} unique peptides...")
    extract_esm2_embeddings(all_peptides, cache_key="all_peptides")
    print("Done.")
