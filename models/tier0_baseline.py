"""
Tier 0 - baseline-only digital twin.

Predict CDR-SB at Month 18 using ONLY information available at baseline:
    baseline CDR-SB (cdsb_0), age, sex.

No on-study visits are used. This is the interpretable floor; Tier 1 adds the
early longitudinal trajectory and should beat it.

Reference models for context:
    - Null   : always predict the training-set mean of cdsb_18
    - LOCF   : predict cdsb_18 = baseline cdsb_0 (assume no progression)

Run:  python models/tier0_baseline.py
"""

from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

import numpy as np
from common import load_dataset, make_xy, evaluate, print_metrics, TARGET

FEATURES = ["cdsb_0", "age", "sex"]

df = load_dataset()
Xtr, ytr, Xte, yte = make_xy(df, FEATURES)
print(f"Tier 0 baseline-only  |  features={FEATURES}  target={TARGET}")
print(f"train n={len(ytr)}   test n={len(yte)}\n")

print("REFERENCE MODELS")
# Null: predict training mean
print_metrics("Null (train mean)", evaluate(yte, np.full_like(yte, ytr.mean())), len(yte))
# LOCF: predict baseline value (cdsb_0 is feature 0)
print_metrics("LOCF (cdsb_18 = cdsb_0)", evaluate(yte, Xte[:, 0]), len(yte))

print("\nMODELS")
lin = make_pipeline(SimpleImputer(), StandardScaler(), LinearRegression()).fit(Xtr, ytr)
print_metrics("Linear regression", evaluate(yte, lin.predict(Xte)), len(yte))

ridge = make_pipeline(
    SimpleImputer(), StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))
).fit(Xtr, ytr)
print_metrics("Ridge regression", evaluate(yte, ridge.predict(Xte)), len(yte))

# Coefficients (from the linear model, on standardized features)
coefs = lin.named_steps["linearregression"].coef_
print("\nStandardized coefficients (Linear):")
for f, c in zip(FEATURES, coefs):
    print(f"  {f:10s} {c:+.3f}")
