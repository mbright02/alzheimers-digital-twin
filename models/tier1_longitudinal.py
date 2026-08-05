"""
Tier 1 - baseline + longitudinal digital twin.

Predict CDR-SB at Month 18 using baseline covariates PLUS the early on-study
trajectory (Month 6 and Month 12 scores):
    Tier 0 features : cdsb_0, age, sex
    Tier 1 features : cdsb_0, cdsb_6, cdsb_12, age, sex

Both feature sets are evaluated on the *same* patients (those with the full
early trajectory) and the *same* models, so the difference isolates exactly the
value added by longitudinal data.

Models: Linear, Ridge, HistGradientBoosting (sklearn's boosted trees).

Run:  python models/tier1_longitudinal.py
"""

import numpy as np
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from common import load_dataset, evaluate, print_metrics, TARGET

TIER0 = ["cdsb_0", "age", "sex"]
TIER1 = ["cdsb_0", "cdsb_6", "cdsb_12", "age", "sex"]

# Evaluate on the SAME rows for a fair comparison: patients with the full early
# trajectory + target present.
NEEDED = sorted(set(TIER0 + TIER1 + [TARGET]))


def models():
    return {
        "Linear": make_pipeline(SimpleImputer(), StandardScaler(), LinearRegression()),
        "Ridge": make_pipeline(
            SimpleImputer(), StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))
        ),
        "HistGBM": HistGradientBoostingRegressor(random_state=42),
    }


df = load_dataset()
sub = df.dropna(subset=NEEDED)
tr = sub[sub["split"] == "train"]
te = sub[sub["split"] == "test"]
ytr, yte = tr[TARGET].values, te[TARGET].values
print(f"Common cohort (full early trajectory): train={len(tr)}  test={len(te)}")
print(f"target={TARGET}\n")

# Reference: LOCF (predict M18 = baseline)
print("REFERENCE")
print_metrics("LOCF (cdsb_18 = cdsb_0)", evaluate(yte, te["cdsb_0"].values), len(yte))

for name, feats in [("TIER 0  (baseline only)", TIER0), ("TIER 1  (+ longitudinal)", TIER1)]:
    print(f"\n{name}   features={feats}")
    Xtr, Xte = tr[feats].values, te[feats].values
    for mname, model in models().items():
        model.fit(Xtr, ytr)
        print_metrics(mname, evaluate(yte, model.predict(Xte)), len(yte))

# Headline lift (Ridge, Tier0 -> Tier1)
print("\n" + "=" * 60)
r0 = make_pipeline(SimpleImputer(), StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
r1 = make_pipeline(SimpleImputer(), StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
r0.fit(tr[TIER0].values, ytr)
r1.fit(tr[TIER1].values, ytr)
m0 = evaluate(yte, r0.predict(te[TIER0].values))
m1 = evaluate(yte, r1.predict(te[TIER1].values))
print(f"LONGITUDINAL LIFT (Ridge):  R2 {m0['r2']:.3f} -> {m1['r2']:.3f}   "
      f"(+{m1['r2'] - m0['r2']:.3f}),   RMSE {m0['rmse']:.3f} -> {m1['rmse']:.3f}")
