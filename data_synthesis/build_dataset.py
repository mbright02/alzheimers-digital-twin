"""
Build the wide patient matrix the models consume, from the synthetic ADNI cohort.

Input : data/adni_synth_long.csv        (from generate_cohort.py; ADNIMERGE-style)
Output: data/model_dataset.parquet      (one row per subject)

Produces, per scale x visit on the 0..24 grid:
    cdsb_0..cdsb_24, mmse_0..mmse_24, adas_0..adas_24, faq_0..faq_24, hipp_0..hipp_24
plus static covariates (age, sex, edu_years, apoe4, bmi, dx_sev) and
arm / is_placebo / split. This matches the schema the tier0/1/2, neural_ode and
app.py modules already expect, so no model code changes are needed.

Split policy (unchanged from the original design):
    placebo -> train/test (80/20); treated held aside as "treated".

Run:  python data_synthesis/build_dataset.py
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
GRID = [0, 6, 12, 18, 24]
SEED = 42

# ADNIMERGE column -> internal scale key used by the models.
SCALE_MAP = {"CDRSB": "cdsb", "MMSE": "mmse", "ADAS13": "adas",
             "FAQ": "faq", "Hippocampus": "hipp"}
DX_SEV = {"CN": 0, "MCI": 1, "AD": 2}


def build() -> pd.DataFrame:
    src = os.path.join(DATA_DIR, "adni_synth_long.csv")
    if not os.path.exists(src):
        raise SystemExit(
            "data/adni_synth_long.csv not found -- run "
            "python data_synthesis/generate_cohort.py first."
        )
    long = pd.read_csv(src)

    # ---- pivot each scale to wide (cdsb_0, cdsb_6, ...) --------------------
    wide = pd.DataFrame({"subject_id": sorted(long["RID"].unique())})
    for col, key in SCALE_MAP.items():
        p = long.pivot_table(index="RID", columns="Month", values=col, aggfunc="mean")
        p = p.reindex(columns=GRID)
        p.columns = [f"{key}_{m}" for m in GRID]
        wide = wide.merge(p.reset_index().rename(columns={"RID": "subject_id"}),
                          on="subject_id", how="left")

    # ---- static baseline (from the bl row) --------------------------------
    bl = long[long["Month"] == 0].drop_duplicates("RID").set_index("RID")
    static = pd.DataFrame(index=bl.index)
    static["age"] = bl["AGE"]
    static["sex"] = (bl["PTGENDER"] == "Female").astype(int)   # 0=M,1=F
    static["edu_years"] = bl["PTEDUCAT"]
    static["apoe4"] = bl["APOE4"]
    static["bmi"] = bl["BMI"]
    static["dx_sev"] = bl["DX_bl"].map(DX_SEV)
    static["arm"] = bl["ARM"]
    static["is_placebo"] = bl["IS_PLACEBO"]
    static = static.reset_index().rename(columns={"RID": "subject_id"})

    df = wide.merge(static, on="subject_id", how="left")

    # ---- split: placebo -> train/test; treated held aside -----------------
    placebo_ids = df.loc[df["is_placebo"] == 1, "subject_id"]
    tr, te = train_test_split(placebo_ids, test_size=0.2, random_state=SEED)
    df["split"] = "treated"
    df.loc[df["subject_id"].isin(set(tr)), "split"] = "train"
    df.loc[df["subject_id"].isin(set(te)), "split"] = "test"

    out = os.path.join(DATA_DIR, "model_dataset.parquet")
    df.to_parquet(out, index=False)
    print(f"Wrote {df.shape[0]} subjects x {df.shape[1]} cols -> {out}")
    print(f"  split: {df['split'].value_counts().to_dict()}")
    # Quick coverage read-out (mirrors the original builder).
    print("  per-(scale x visit) non-null counts:")
    for key in SCALE_MAP.values():
        counts = [int(df[f"{key}_{m}"].notna().sum()) for m in GRID]
        print(f"    {key:5s} " + " ".join(f"M{m}:{c}" for m, c in zip(GRID, counts)))
    return df


if __name__ == "__main__":
    build()
