"""Baseline predictors for neoantigen immunogenicity."""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def _get_device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


class MHCflurryPredictor:
    """Uses MHCflurry binding affinity as immunogenicity proxy.

    Converts IC50 to probability: p = 1 - log10(IC50) / log10(50000).
    """

    def __init__(self):
        from mhcflurry import Class1AffinityPredictor

        self.predictor = Class1AffinityPredictor.load()

    def _sanitize(self, pep):
        return "".join(
            c if c in "ACDEFGHIKLMNPQRSTVWY" else "A" for c in str(pep).upper()
        )

    def predict(self, peptides, hla_alleles):
        peptides = [self._sanitize(p) for p in peptides]
        hla_clean = []
        for h in hla_alleles:
            if h is None or (isinstance(h, float)) or str(h).strip() == "":
                hla_clean.append("HLA-A*02:01")
            else:
                s = str(h)
                if not s.startswith("HLA-"):
                    s = "HLA-" + s
                hla_clean.append(s)

        results = np.zeros(len(peptides), dtype=np.float64)
        valid_mask = np.array([5 <= len(p) <= 15 for p in peptides])
        long_mask = np.array([len(p) > 15 for p in peptides])
        valid_idx = np.where(valid_mask)[0]
        long_idx = np.where(long_mask)[0]

        if len(valid_idx) > 0:
            valid_peps = [peptides[i] for i in valid_idx]
            valid_hla = [hla_clean[i] for i in valid_idx]

            for allele in set(valid_hla):
                idx = [i for i, a in enumerate(valid_hla) if a == allele]
                peps = [valid_peps[i] for i in idx]
                ic50 = self.predictor.predict(peptides=peps, allele=allele)
                ic50 = np.maximum(ic50, 0.1)
                probs = 1.0 - np.log10(ic50) / np.log10(50000)
                for j, i in enumerate(idx):
                    results[valid_idx[i]] = probs[j]

        if len(long_idx) > 0:
            for i in long_idx:
                pep = peptides[i]
                allele = hla_clean[i]
                windows = []
                for k in range(8, min(12, len(pep) + 1)):
                    for start in range(len(pep) - k + 1):
                        windows.append(pep[start : start + k])
                if not windows:
                    results[i] = 0.5
                    continue
                ic50 = self.predictor.predict(peptides=windows, allele=allele)
                ic50 = np.maximum(ic50, 0.1)
                probs = 1.0 - np.log10(ic50) / np.log10(50000)
                results[i] = probs.max()

        return np.clip(results, 1e-6, 1 - 1e-6)

    def predict_df(self, df):
        hla = df["hla_norm"].fillna("A*02:01").tolist()
        return self.predict(df["peptide"].tolist(), hla)


class DeepImmunoCNN(nn.Module):
    """1D CNN on one-hot encoded peptides + HLA one-hot."""

    def __init__(self, max_len=11, n_aa=20, n_hla=11, dropout=0.3):
        super().__init__()
        self.conv1 = nn.Conv1d(n_aa, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(2)
        conv_out_len = max_len // 2 // 2
        conv_out_len = max(conv_out_len, 1)
        self.fc1 = nn.Linear(128 * conv_out_len + n_hla, 256)
        self.fc2 = nn.Linear(256, 1)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

    def forward(self, peptide_oh, hla_oh):
        x = peptide_oh.permute(0, 2, 1)
        x = self.relu(self.conv1(x))
        x = self.pool(x)
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        x = x.flatten(1)
        x = torch.cat([x, hla_oh], dim=1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        return torch.sigmoid(self.fc2(x)).squeeze(-1)


class ESM2MLP(nn.Module):
    """MLP on ESM-2 embeddings + optional HLA features."""

    def __init__(self, input_dim, hidden1=256, hidden2=128, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden2, 1),
        )

    def forward(self, x):
        return torch.sigmoid(self.net(x)).squeeze(-1)


def train_torch_model(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    epochs=100,
    lr=1e-3,
    batch_size=256,
    patience=10,
    device=None,
    verbose=False,
):
    """Generic training loop with early stopping."""
    if device is None:
        device = _get_device()
    model = model.to(device)

    X_train_t = torch.as_tensor(X_train, dtype=torch.float32, device=device)
    y_train_t = torch.as_tensor(y_train, dtype=torch.float32, device=device)
    X_val_t = torch.as_tensor(X_val, dtype=torch.float32, device=device)
    y_val_t = torch.as_tensor(y_val, dtype=torch.float32, device=device)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCELoss()
    n = len(X_train_t)
    best_val_loss = float("inf")
    best_state = None
    wait = 0

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        epoch_loss = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            xb, yb = X_train_t[idx], y_train_t[idx]
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(idx)

        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t)
            val_loss = criterion(val_pred, y_val_t).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

        if verbose and (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch + 1}: train={epoch_loss / n:.4f} val={val_loss:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def predict_torch_model(model, X, device=None, batch_size=512):
    """Run inference with a torch model."""
    if device is None:
        device = _get_device()
    model = model.to(device)
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.as_tensor(
                X[i : i + batch_size], dtype=torch.float32, device=device
            )
            pred = model(xb)
            preds.append(pred.cpu().numpy())
    return np.concatenate(preds)


class ESM2MLPPredictor:
    """ESM-2 features + MLP, with MC-dropout support."""

    def __init__(self, input_dim, **kwargs):
        self.model = ESM2MLP(input_dim, **kwargs)
        self.device = _get_device()

    def fit(self, X_train, y_train, X_val, y_val, **kwargs):
        train_torch_model(
            self.model, X_train, y_train, X_val, y_val, device=self.device, **kwargs
        )
        return self

    def predict(self, X):
        return predict_torch_model(self.model, X, device=self.device)

    def predict_mc_dropout(self, X, n_passes=50):
        """MC-dropout: enable dropout at inference, return mean and std."""
        self.model.train()
        device = self.device
        all_preds = []
        with torch.no_grad():
            for _ in range(n_passes):
                preds = []
                for i in range(0, len(X), 512):
                    xb = torch.as_tensor(
                        X[i : i + 512], dtype=torch.float32, device=device
                    )
                    pred = self.model(xb)
                    preds.append(pred.cpu().numpy())
                all_preds.append(np.concatenate(preds))
        all_preds = np.stack(all_preds, axis=0)
        return all_preds.mean(axis=0), all_preds.std(axis=0)


class ESM2LRPredictor:
    """ESM-2 features + logistic regression (sklearn)."""

    def __init__(self, C=1.0, max_iter=1000):
        self.scaler = StandardScaler()
        self.lr = LogisticRegression(C=C, max_iter=max_iter, solver="lbfgs")

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        X_train_s = self.scaler.fit_transform(X_train)
        self.lr.fit(X_train_s, y_train)
        return self

    def predict(self, X):
        X_s = self.scaler.transform(X)
        return self.lr.predict_proba(X_s)[:, 1]
