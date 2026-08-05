"""
Conditional RBM digital twin — MULTIVARIATE, data-driven conditioners.

    visible v  = CDR-SB follow-ups [cdsb_6, cdsb_12, cdsb_18, cdsb_24]   (forecast)
    condition x = cdsb_0 + light static (dx_sev, edu_years)
                  + OTHER scales' trajectories (MMSE/ADAS/FAQ at 0..24)   (revealable)
                  (+ missing-indicator flags)
    hidden h ~ Bernoulli(H)

Feature set chosen from permutation importance: CDR-SB history dominates; MMSE/ADAS/
FAQ trajectories add ~+0.04 R²; hippocampus/APOE/sex/age/BMI ~0 (dropped).

Revealing any conditioner (e.g. a patient's MMSE at M6/M12) updates the CDR-SB
forecast; observed CDR-SB visits are clamped. Conditioner-dropout during training
makes partial reveals well-calibrated. Trained on PLACEBO only.
"""

import os
import numpy as np
import pandas as pd

try:
    import torch
except ImportError:
    torch = None

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")

VIS = ["cdsb_6", "cdsb_12", "cdsb_18", "cdsb_24"]
VIS_MONTHS = [6, 12, 18, 24]
GRID = [0, 6, 12, 18, 24]

STATIC_COND = ["dx_sev", "edu_years"]
OTHER_LONG = [f"{s}_{m}" for s in ("mmse", "adas", "faq") for m in GRID]  # revealable
COND = ["cdsb_0"] + STATIC_COND + OTHER_LONG


def load_dataset():
    return pd.read_parquet(os.path.join(DATA_DIR, "model_dataset.parquet"))


class _CRBM:
    def __init__(self, V, H, C, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.W = torch.randn(V, H, generator=g) * 0.01
        self.a = torch.zeros(V); self.b = torch.zeros(H)
        self.A = torch.randn(C, V, generator=g) * 0.01
        self.B = torch.randn(C, H, generator=g) * 0.01

    def ph(self, v, x): return torch.sigmoid(self.b + v @ self.W + x @ self.B)
    def vmean(self, h, x): return self.a + h @ self.W.t() + x @ self.A

    def cd1(self, v, x, lr, wd=1e-4):
        n = v.shape[0]
        ph0 = self.ph(v, x); h0 = (torch.rand_like(ph0) < ph0).float()
        v1 = self.vmean(h0, x); ph1 = self.ph(v1, x)
        self.W += lr * ((v.t() @ ph0 - v1.t() @ ph1) / n - wd * self.W)
        self.a += lr * (v - v1).mean(0)
        self.b += lr * (ph0 - ph1).mean(0)
        self.A += lr * (x.t() @ (v - v1)) / n
        self.B += lr * (x.t() @ (ph0 - ph1)) / n
        return ((v - v1) ** 2).mean().item()

    @torch.no_grad()
    def residual_sigma(self, v, x):
        return (v - self.vmean(self.ph(v, x), x)).std(0).clamp(min=0.05)

    @torch.no_grad()
    def sample_clamped(self, x, obs_mask, obs_vals, sig, steps, n_samples):
        N, V = x.shape[0], obs_mask.shape[0]
        mask = obs_mask.view(1, V); outs = []
        for _ in range(n_samples):
            v = torch.where(mask, obs_vals, self.a + x @ self.A)
            for _ in range(steps):
                h = (torch.rand_like(self.ph(v, x)) < self.ph(v, x)).float()
                v = torch.where(mask, obs_vals, self.vmean(h, x) + torch.randn(N, V) * sig)
            outs.append(v.clone())
        return torch.stack(outs).numpy()


class DigitalTwin:
    def __init__(self, H=24, epochs=400, batch=64, lr=0.01, gibbs=40,
                 cond_drop=0.4, seed=0):
        self.H, self.epochs, self.batch, self.lr = H, epochs, batch, lr
        self.gibbs, self.cond_drop, self.seed = gibbs, cond_drop, seed

    def _cond_matrix(self, X_raw, drop_mask=None):
        miss = np.isnan(X_raw)
        eff = miss | drop_mask if drop_mask is not None else miss
        std = (np.where(eff, self.mu_c, X_raw) - self.mu_c) / self.sd_c
        flags = eff[:, self.flag_idx].astype(float)
        return np.concatenate([std, flags], axis=1)

    def fit(self, df):
        if torch is None:
            raise RuntimeError("pip install torch")
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        tr = df[df["split"] == "train"].dropna(subset=VIS + ["cdsb_0"])
        Xc = tr[COND].apply(pd.to_numeric, errors="coerce").values.astype(float)

        self.mu_c = np.nanmean(Xc, 0); self.sd_c = np.nanstd(Xc, 0)
        self.sd_c[self.sd_c == 0] = 1.0
        self.reveal_idx = [i for i, c in enumerate(COND) if c in OTHER_LONG]
        flag = set(self.reveal_idx) | {i for i in range(len(COND)) if np.isnan(Xc[:, i]).any()}
        self.flag_idx = sorted(flag)

        self.mu_v = np.asarray(tr[VIS].mean().values, dtype=float).copy()
        self.sd_v = np.asarray(tr[VIS].std().values, dtype=float).copy()
        self.sd_v[self.sd_v == 0] = 1.0
        Vt = torch.tensor((tr[VIS].values - self.mu_v) / self.sd_v, dtype=torch.float32)

        C = len(COND) + len(self.flag_idx)
        self.crbm = _CRBM(len(VIS), self.H, C, seed=self.seed)
        idx = np.arange(len(Xc)); self.history = []
        for _ in range(self.epochs):
            np.random.shuffle(idx); recon, nb = 0.0, 0
            for s in range(0, len(idx), self.batch):
                j = idx[s:s + self.batch]
                dm = np.zeros((len(j), len(COND)), bool)
                if self.cond_drop:
                    rr = np.random.rand(len(j), len(self.reveal_idx)) < self.cond_drop
                    dm[:, self.reveal_idx] = rr
                X = torch.tensor(self._cond_matrix(Xc[j], dm), dtype=torch.float32)
                recon += self.crbm.cd1(Vt[j], X, self.lr); nb += 1
            self.history.append(recon / max(nb, 1))

        self.sig = self.crbm.residual_sigma(
            Vt, torch.tensor(self._cond_matrix(Xc), dtype=torch.float32))
        return self

    def sample(self, known, n_samples=400):
        """known: dict of column values, e.g. {'cdsb_0':.., 'mmse_6':.., 'cdsb_6':..}."""
        row = np.array([[known.get(c, np.nan) for c in COND]], float)
        x = torch.tensor(self._cond_matrix(row), dtype=torch.float32)
        mask = np.zeros(len(VIS), bool); vals = np.zeros((1, len(VIS)), float)
        for i, m in enumerate(VIS_MONTHS):
            k = f"cdsb_{m}"
            if k in known and pd.notna(known[k]):
                mask[i] = True; vals[0, i] = (known[k] - self.mu_v[i]) / self.sd_v[i]
        s = self.crbm.sample_clamped(x, torch.tensor(mask),
                                     torch.tensor(vals, dtype=torch.float32),
                                     self.sig, self.gibbs, n_samples)
        return s[:, 0, :] * self.sd_v + self.mu_v
