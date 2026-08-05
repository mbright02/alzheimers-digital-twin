"""
Tier 2 - multivariate CRBM digital twin evaluation.

Trains the DigitalTwin (models/crbm_model.py) on PLACEBO patients and reports:
  - distribution check (calibration, baseline only)
  - endpoint (M24) accuracy as CDR-SB + other-scale visits are revealed together

Run:  python models/tier2_crbm.py
"""

import numpy as np
from crbm_model import DigitalTwin, load_dataset, COND, VIS, VIS_MONTHS, GRID

SCALES_REVEAL = ["cdsb", "mmse", "adas", "faq"]

df = load_dataset()
twin = DigitalTwin().fit(df)
print(f"Conditioners ({len(COND)}): {COND}")
print(f"train recon-mse(std): {twin.history[-1]:.4f}  (H={twin.H}, epochs={twin.epochs})")

te = df[df["split"] == "test"].dropna(subset=VIS + ["cdsb_0"]).reset_index(drop=True)
print(f"placebo test (full CDR-SB trajectory): {len(te)}")


def known_from(row, obs_months):
    """Baseline = static + each scale's MONTH-0 only; then reveal later months."""
    k = {c: row.get(c) for c in COND if not any(c.endswith(f"_{m}") for m in (6, 12, 18, 24))}
    k["cdsb_0"] = row["cdsb_0"]
    for m in obs_months:
        for sc in SCALES_REVEAL:
            k[f"{sc}_{m}"] = row.get(f"{sc}_{m}")
    return k


def predict(obs_months, n=150):
    return np.stack([np.median(twin.sample(known_from(r, obs_months), n), axis=0)
                     for _, r in te.iterrows()])


gen = np.stack([twin.sample(known_from(r, []), 200) for _, r in te.iterrows()])
print("\nDISTRIBUTION CHECK (baseline only)")
print(f"  {'visit':7s}{'real_mean':>11s}{'gen_mean':>10s}{'real_sd':>9s}{'gen_sd':>9s}")
for i, m in enumerate(VIS_MONTHS):
    real = te[f"cdsb_{m}"].values
    print(f"  M{m:<6d}{real.mean():11.2f}{np.median(gen[:, :, i], 1).mean():10.2f}"
          f"{real.std():9.2f}{gen[:, :, i].std():9.2f}")

y24 = te["cdsb_24"].values
print("\nENDPOINT (M24) ACCURACY vs OBSERVED FOLLOW-UP  (all scales revealed together)")
for obs in [[], [6], [6, 12], [6, 12, 18]]:
    p = predict(obs)[:, VIS_MONTHS.index(24)]
    r2 = 1 - np.sum((y24 - p) ** 2) / np.sum((y24 - y24.mean()) ** 2)
    rmse = float(np.sqrt(np.mean((y24 - p) ** 2)))
    lab = "baseline only" if not obs else "observe M" + ",".join(str(m) for m in obs)
    print(f"  {lab:22s} R2={r2:.3f}  RMSE={rmse:.3f}")
