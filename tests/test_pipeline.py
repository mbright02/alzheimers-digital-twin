"""End-to-end tests for the synthetic-ADNI digital-twin pipeline.

These verify the data contract and that the models train and behave sensibly on
the synthetic cohort. They are deterministic (seeded) so they gate regressions:
if the generator or a model breaks, or the longitudinal signal disappears, a
test fails.
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "models"))
sys.path.insert(0, os.path.join(REPO_ROOT, "data_synthesis"))

import generate_cohort  # noqa: E402
import build_dataset     # noqa: E402

GRID = [0, 6, 12, 18, 24]
SCALES = ["cdsb", "mmse", "adas", "faq", "hipp"]


@pytest.fixture(scope="session")
def dataset():
    """Generate the synthetic cohort + wide matrix once for all tests."""
    generate_cohort.generate()
    return build_dataset.build()


# --------------------------------------------------------------- generator ---
def test_generator_is_deterministic():
    a = generate_cohort.generate()
    b = generate_cohort.generate()
    pd.testing.assert_frame_equal(a, b)


def test_long_schema_and_ranges():
    df = generate_cohort.generate()
    expected = {"RID", "VISCODE", "Month", "AGE", "PTGENDER", "PTEDUCAT",
                "APOE4", "DX_bl", "ARM", "IS_PLACEBO", "BMI",
                "CDRSB", "MMSE", "ADAS13", "FAQ", "Hippocampus"}
    assert expected.issubset(df.columns)
    assert df["DX_bl"].isin(["CN", "MCI", "AD"]).all()
    assert df["APOE4"].between(0, 2).all()
    assert df["CDRSB"].between(0, 18).all()
    assert df["MMSE"].between(0, 30).all()
    # every subject has a baseline visit
    assert (df.groupby("RID")["Month"].min() == 0).all()


def test_no_real_data_or_internal_refs():
    """No real/internal data-source identifiers may appear anywhere in the repo.

    Guards against accidentally reintroducing a proprietary warehouse, schema,
    study identifiers, or subject-level keys into the public, synthetic-only
    project. The banned tokens are assembled so they never appear as literals
    elsewhere in the codebase.
    """
    banned = [
        "red" + "shift", "apo" + "llo", "usub" + "jid",
        "adam" + "ia", "study" + "id", "dap" + ".",
    ]
    scanned = 0
    for base in ("data_synthesis", "models", "tests"):
        d = os.path.join(REPO_ROOT, base)
        for root, _, files in os.walk(d):
            for f in files:
                if not f.endswith(".py"):
                    continue
                text = open(os.path.join(root, f)).read().lower()
                scanned += 1
                for tok in banned:
                    assert tok not in text, f"'{tok}' found in {f}"
    assert scanned > 0


# ------------------------------------------------------------ wide matrix ---
def test_wide_schema(dataset):
    df = dataset
    for s in SCALES:
        for m in GRID:
            assert f"{s}_{m}" in df.columns
    for c in ["age", "sex", "edu_years", "apoe4", "bmi", "dx_sev",
              "arm", "is_placebo", "split"]:
        assert c in df.columns
    assert df["split"].isin(["train", "test", "treated"]).all()
    # baseline is always observed; later visits may drop out
    assert df["cdsb_0"].notna().all()
    assert df[[f"cdsb_{m}" for m in [6, 12, 18, 24]]].isna().any().any()


def test_split_policy(dataset):
    df = dataset
    # only placebo patients are in train/test; treated are held aside
    assert (df.loc[df["split"].isin(["train", "test"]), "is_placebo"] == 1).all()
    assert (df.loc[df["split"] == "treated", "is_placebo"] == 0).all()


# ------------------------------------------------------------------ models ---
def test_tier1_longitudinal_lift(dataset):
    """Adding the early trajectory must beat baseline-only (the core thesis)."""
    from common import evaluate
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    df = dataset
    tier0 = ["cdsb_0", "age", "sex"]
    tier1 = ["cdsb_0", "cdsb_6", "cdsb_12", "age", "sex"]
    needed = sorted(set(tier0 + tier1 + ["cdsb_18"]))
    sub = df.dropna(subset=needed)
    tr, te = sub[sub.split == "train"], sub[sub.split == "test"]

    def r2(feats):
        m = make_pipeline(SimpleImputer(), StandardScaler(),
                          RidgeCV(alphas=np.logspace(-3, 3, 13)))
        m.fit(tr[feats].values, tr["cdsb_18"].values)
        return evaluate(te["cdsb_18"].values, m.predict(te[feats].values))["r2"]

    r0, r1 = r2(tier0), r2(tier1)
    assert r1 > r0 + 0.03           # longitudinal data adds real signal
    assert r1 > 0.6                 # model is genuinely predictive


def test_crbm_reveal_improves(dataset):
    """CRBM endpoint accuracy should improve as visits are revealed."""
    torch = pytest.importorskip("torch")
    from crbm_model import DigitalTwin, COND, VIS, VIS_MONTHS

    df = dataset
    twin = DigitalTwin(epochs=60).fit(df)
    te = df[df.split == "test"].dropna(subset=VIS + ["cdsb_0"]).reset_index(drop=True)
    te = te.head(60)
    y24 = te["cdsb_24"].values

    def pred(obs):
        out = []
        for _, r in te.iterrows():
            k = {c: r.get(c) for c in COND
                 if not any(c.endswith(f"_{m}") for m in (6, 12, 18, 24))}
            k["cdsb_0"] = r["cdsb_0"]
            for m in obs:
                for sc in ["cdsb", "mmse", "adas", "faq"]:
                    k[f"{sc}_{m}"] = r.get(f"{sc}_{m}")
            out.append(np.median(twin.sample(k, 80), axis=0)[VIS_MONTHS.index(24)])
        p = np.array(out)
        return 1 - np.sum((y24 - p) ** 2) / np.sum((y24 - y24.mean()) ** 2)

    r_base, r_more = pred([]), pred([6, 12])
    assert r_more > r_base          # revealing follow-up visits helps
