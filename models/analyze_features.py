"""
Data-driven feature importance for the CDR-SB twin (multi-scale).

Tests the key question behind the multivariate twin: do OTHER scales' trajectories
(MMSE / ADAS / FAQ over time) add predictive value for CDR-SB beyond CDR-SB's own
trajectory + static baseline covariates?

Compares nested feature sets (R² on held-out placebo, predicting CDR-SB @ M24):
  A static only
  B static + CDR-SB trajectory (cdsb_0/6/12)
  C B + other-scale trajectories (mmse/adas/faq 0/6/12) + baseline hippocampus
Then permutation importance on set C to rank everything.

Run:  python models/analyze_features.py
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance

from common import load_dataset

TARGET = "cdsb_24"
STATIC = ["age", "sex", "edu_years", "apoe4", "bmi", "dx_sev"]
CDSB_LONG = ["cdsb_0", "cdsb_6", "cdsb_12"]
OTHER_LONG = ["mmse_0", "mmse_6", "mmse_12",
              "adas_0", "adas_6", "adas_12",
              "faq_0", "faq_6", "faq_12", "hipp_0"]


def frames(df, feats):
    sub = df[feats + [TARGET, "split"]].dropna(subset=[TARGET])
    tr, te = sub[sub["split"] == "train"], sub[sub["split"] == "test"]
    return tr[feats], tr[TARGET], te[feats], te[TARGET]


def fit_r2(df, feats):
    Xtr, ytr, Xte, yte = frames(df, feats)
    m = make_pipeline(SimpleImputer(), StandardScaler(),
                      RidgeCV(alphas=np.logspace(-3, 3, 13))).fit(Xtr, ytr)
    p = m.predict(Xte)
    return 1 - np.sum((yte - p) ** 2) / np.sum((yte - yte.mean()) ** 2), len(ytr), len(yte)


df = load_dataset()
STATIC = [c for c in STATIC if c in df.columns]
OTHER_LONG = [c for c in OTHER_LONG if c in df.columns]

print("=" * 62, "\nNESTED MODEL R²  (CDR-SB @ M24, placebo test)\n", "=" * 62)
for name, feats in [
    ("A static only", STATIC),
    ("B + CDR-SB trajectory", STATIC + CDSB_LONG),
    ("C + other-scale trajectories", STATIC + CDSB_LONG + OTHER_LONG),
]:
    r2, ntr, nte = fit_r2(df, feats)
    print(f"  {name:32s} R²={r2:.3f}   (n_train={ntr}, n_test={nte})")

# ---- permutation importance on the full set -------------------------------
feats = STATIC + CDSB_LONG + OTHER_LONG
Xtr, ytr, Xte, yte = frames(df, feats)
gbm = make_pipeline(SimpleImputer(),
                    HistGradientBoostingRegressor(random_state=42)).fit(Xtr, ytr)
pi = permutation_importance(gbm, Xte, yte, n_repeats=20, random_state=42, scoring="r2")
imp = pd.DataFrame({"feature": feats, "imp": pi.importances_mean,
                    "std": pi.importances_std}).sort_values("imp", ascending=False)


def tag(f):
    if f in STATIC:
        return "static"
    return "cdsb " if f.startswith("cdsb") else "other"


print("\n" + "=" * 62, "\nPERMUTATION IMPORTANCE (drop in R² when shuffled)\n", "=" * 62)
for _, r in imp.iterrows():
    print(f"  [{tag(r['feature'])}] {r['feature']:12s} {r['imp']:+.4f} ± {r['std']:.4f}")

print("\nRead-off: B vs A = value of CDR-SB history; C vs B = value of OTHER scales' "
      "trajectories (your multivariate hypothesis). Keep features with importance > ~0.")
