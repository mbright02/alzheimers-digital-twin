"""
Neural-ODE digital twin (latent ODE), multivariate conditioning.

    encoder : [static baseline, observed trajectories of CDR-SB/MMSE/ADAS/FAQ, masks] -> z0
    dynamics: dz/dt = f_theta(z)   (MLP, RK4-integrated)
    decoder : z(t) -> CDR-SB(t)

Continuous-time & dynamical. Uncertainty from sampling z0 (VAE) + MC-dropout.
Revealing more visits of ANY scale changes z0 -> the CDR-SB forecast updates.
Trained on PLACEBO patients only. Pure PyTorch (no torchdiffeq).

Run:  python models/neural_ode.py
"""

import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
except ImportError:
    raise SystemExit("Neural ODE needs PyTorch:  pip install torch")

from common import load_dataset

STATIC = ["age", "sex", "edu_years", "apoe4", "bmi", "dx_sev", "hipp_0"]
SCALES = ["cdsb", "mmse", "adas", "faq"]   # observed trajectories fed to encoder
TARGET_SCALE = "cdsb"
GRID = [0, 6, 12, 18, 24]
GRID_STEPS = [0, 6, 12, 18, 24]
N_STEPS, DT = 24, 1.0 / 24


class Encoder(nn.Module):
    def __init__(self, d_in, L, hid=48):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hid), nn.ReLU(),
                                 nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, 2 * L))

    def forward(self, x):
        return self.net(x)


class MLP(nn.Module):
    def __init__(self, d_in, d_out, hid=48, drop=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hid), nn.SiLU(), nn.Dropout(drop),
                                 nn.Linear(hid, hid), nn.SiLU(), nn.Linear(hid, d_out))

    def forward(self, z):
        return self.net(z)


class NeuralODETwin:
    def __init__(self, L=6, hid=48, epochs=300, batch=128, lr=1e-2,
                 beta=1e-3, drop=0.15, mask_aug=0.5, wd=1e-4, seed=0):
        self.L, self.hid, self.epochs, self.batch = L, hid, epochs, batch
        self.lr, self.beta, self.drop, self.mask_aug = lr, beta, drop, mask_aug
        self.wd, self.seed = wd, seed

    def _rollout(self, z0):
        f = self.dyn
        z, zs = z0, [z0]
        for _ in range(N_STEPS):
            k1 = f(z); k2 = f(z + DT / 2 * k1); k3 = f(z + DT / 2 * k2); k4 = f(z + DT * k3)
            z = z + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            zs.append(z)
        return torch.cat([self.dec(zs[i]) for i in GRID_STEPS], dim=1)   # (N,5)

    def _prep(self, sub, aug=False):
        # static (impute -> 0 after std)
        S = (sub[STATIC].apply(pd.to_numeric, errors="coerce").values - self.mu_s) / self.sd_s
        S = np.nan_to_num(S)
        blocks = [S]
        for sc in SCALES:
            cols = [f"{sc}_{m}" for m in GRID]
            Y = (sub[cols].values - self.mu[sc]) / self.sd[sc]
            M = (~np.isnan(Y)).astype(float)
            Yf = np.nan_to_num(Y)
            enc_mask = M.copy()
            if aug:
                r = np.random.rand(*M.shape) < self.mask_aug
                r[:, 0] = False                       # keep baseline of each scale
                enc_mask = M * (~r)
            blocks += [Yf * enc_mask, enc_mask]
        enc_in = np.concatenate(blocks, axis=1)
        # target
        yt = (sub[[f"{TARGET_SCALE}_{m}" for m in GRID]].values - self.mu[TARGET_SCALE]) / self.sd[TARGET_SCALE]
        Mt = (~np.isnan(yt)).astype(float)
        return (torch.tensor(enc_in, dtype=torch.float32),
                torch.tensor(np.nan_to_num(yt), dtype=torch.float32),
                torch.tensor(Mt, dtype=torch.float32))

    def fit(self, df):
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        tr = df[df["split"] == "train"].dropna(subset=["cdsb_0"]).reset_index(drop=True)

        Xs = tr[STATIC].apply(pd.to_numeric, errors="coerce").values
        self.mu_s, self.sd_s = np.nanmean(Xs, 0), np.nanstd(Xs, 0)
        self.sd_s[self.sd_s == 0] = 1.0
        self.mu, self.sd = {}, {}
        for sc in SCALES:
            v = tr[[f"{sc}_{m}" for m in GRID]].values
            self.mu[sc], self.sd[sc] = np.nanmean(v), (np.nanstd(v) or 1.0)

        d_in = len(STATIC) + len(SCALES) * 2 * len(GRID)
        self.enc = Encoder(d_in, self.L, self.hid)
        self.dyn = MLP(self.L, self.L, self.hid, self.drop)
        self.dec = MLP(self.L, 1, self.hid, self.drop)
        pars = list(self.enc.parameters()) + list(self.dyn.parameters()) + list(self.dec.parameters())
        opt = torch.optim.Adam(pars, lr=self.lr, weight_decay=self.wd)

        self.history = []
        idx = np.arange(len(tr))
        for _ in range(self.epochs):
            np.random.shuffle(idx)
            tot = 0.0
            for s in range(0, len(idx), self.batch):
                sub = tr.iloc[idx[s:s + self.batch]]
                enc_in, Y, M = self._prep(sub, aug=True)
                h = self.enc(enc_in)
                mu, logvar = h[:, :self.L], h[:, self.L:]
                z0 = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
                yhat = self._rollout(z0)
                mse = (((yhat - Y) ** 2) * M).sum() / M.sum()
                kl = -0.5 * torch.mean(1 + logvar - mu ** 2 - logvar.exp())
                loss = mse + self.beta * kl
                opt.zero_grad(); loss.backward(); opt.step()
                tot += mse.item()
            self.history.append(tot / (len(idx) // self.batch + 1))

        # per-visit residual std -> calibrated sampling noise (std units)
        self.enc.eval(); self.dyn.eval(); self.dec.eval()
        with torch.no_grad():
            enc_in, Y, M = self._prep(tr, aug=False)
            mu = self.enc(enc_in)[:, :self.L]
            res = (self._rollout(mu) - Y) * M
            self.noise = torch.sqrt((res ** 2).sum(0) / M.sum(0)).clamp(min=0.05)
        return self

    def sample(self, known, n_samples=300):
        """known: dict of column values, e.g. {'age':.., 'cdsb_0':.., 'mmse_6':..}."""
        row = {c: known.get(c, np.nan) for c in STATIC}
        for sc in SCALES:
            for m in GRID:
                row[f"{sc}_{m}"] = known.get(f"{sc}_{m}", np.nan)
        enc_in, _, _ = self._prep(pd.DataFrame([row]), aug=False)
        self.enc.eval(); self.dyn.train(); self.dec.train()   # MC-dropout
        with torch.no_grad():
            h = self.enc(enc_in)
            mu, logvar = h[:, :self.L], h[:, self.L:]
            mu = mu.repeat(n_samples, 1); std = torch.exp(0.5 * logvar).repeat(n_samples, 1)
            z0 = mu + torch.randn_like(mu) * std
            yhat = self._rollout(z0) + torch.randn(n_samples, len(GRID)) * self.noise
            yhat = yhat.numpy()
        return yhat * self.sd[TARGET_SCALE] + self.mu[TARGET_SCALE]   # (n,5) raw


# ============================================================ standalone eval
if __name__ == "__main__":
    df = load_dataset()
    twin = NeuralODETwin().fit(df)
    print(f"Neural ODE  L={twin.L} epochs={twin.epochs}  final train MSE(std)={twin.history[-1]:.4f}")

    te = df[df["split"] == "test"].dropna(subset=[f"cdsb_{m}" for m in GRID]).reset_index(drop=True)
    print(f"placebo test (full CDR-SB trajectory): {len(te)}")

    def known_from(row, obs_scales, obs_months):
        k = {c: row.get(c) for c in STATIC}
        k["cdsb_0"] = row["cdsb_0"]
        for sc in obs_scales:
            for m in obs_months:
                k[f"{sc}_{m}"] = row.get(f"{sc}_{m}")
        return k

    gen = np.stack([twin.sample(known_from(r, [], []), 200) for _, r in te.iterrows()])
    print("\nDISTRIBUTION CHECK (baseline only)")
    print(f"  {'visit':7s}{'real_mean':>11s}{'gen_mean':>10s}{'real_sd':>9s}{'gen_sd':>9s}")
    for i, m in enumerate(GRID[1:], 1):
        real = te[f"cdsb_{m}"].values
        print(f"  M{m:<6d}{real.mean():11.2f}{np.median(gen[:, :, i], 1).mean():10.2f}"
              f"{real.std():9.2f}{gen[:, :, i].std():9.2f}")

    y24 = te["cdsb_24"].values
    print("\nENDPOINT (M24) ACCURACY vs OBSERVED FOLLOW-UP  (all scales revealed together)")
    for months in [[], [6], [6, 12], [6, 12, 18]]:
        preds = []
        for _, r in te.iterrows():
            k = known_from(r, SCALES, months)
            preds.append(np.median(twin.sample(k, 150), axis=0)[GRID.index(24)])
        preds = np.array(preds)
        r2 = 1 - np.sum((y24 - preds) ** 2) / np.sum((y24 - y24.mean()) ** 2)
        rmse = float(np.sqrt(np.mean((y24 - preds) ** 2)))
        lab = "baseline only" if not months else "observe M" + ",".join(str(m) for m in months)
        print(f"  {lab:22s} R2={r2:.3f}  RMSE={rmse:.3f}")
