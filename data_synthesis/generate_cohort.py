"""
Generate a SYNTHETIC, ADNI-shaped Alzheimer's cohort (long format).

This replaces the original internal clinical-trial data source with a fully
synthetic cohort that follows ADNI / ADNIMERGE conventions, so the repository
is self-contained and publishable. No real patient data is used or required.

Design (why it produces a realistic, learnable dataset):
  * Each subject has ONE latent progression rate that drives ALL scales
    together, so CDR-SB / MMSE / ADAS13 / FAQ / hippocampus move in a correlated
    way -- this is exactly the cross-scale signal the multivariate twin exploits.
  * The latent rate depends on baseline diagnosis (CN/MCI/AD), APOE4 dose and
    age, matching well-established ADNI progression patterns.
  * A treatment arm gets a modest slope reduction (a synthetic drug effect) so
    the placebo-vs-treated counterfactual in the dashboard is meaningful.
  * Realistic measurement noise, floor/ceiling clipping per scale, and
    increasing visit dropout over time.

Output (ADNIMERGE-style long table, one row per subject-visit):
  data/adni_synth_long.csv  with columns:
    RID, VISCODE, Month, AGE, PTGENDER, PTEDUCAT, APOE4, DX_bl, ARM, IS_PLACEBO,
    CDRSB, MMSE, ADAS13, FAQ, Hippocampus

Run:  python data_synthesis/generate_cohort.py
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
SEED = 42
N_SUBJECTS = 2000
GRID = [0, 6, 12, 18, 24]          # visit months (ADNI-style m00..m24)
VISCODE = {0: "bl", 6: "m06", 12: "m12", 18: "m18", 24: "m24"}

# Baseline diagnosis mix (ADNI-like): CN / MCI / AD
DX_LEVELS = ["CN", "MCI", "AD"]
DX_PROBS = [0.32, 0.48, 0.20]

# Per-diagnosis baseline means for each scale (population anchors).
#   CDR-SB 0-18 (up=worse), MMSE 0-30 (down=worse), ADAS13 0-85 (up=worse),
#   FAQ 0-30 (up=worse), Hippocampus normalized volume ~ (down=worse).
BASE = {
    "CN":  dict(cdsb=0.3,  mmse=29.0, adas=9.0,  faq=0.5,  hipp=7300.0),
    "MCI": dict(cdsb=1.8,  mmse=27.0, adas=18.0, faq=3.5,  hipp=6600.0),
    "AD":  dict(cdsb=5.2,  mmse=21.5, adas=31.0, faq=13.0, hipp=5700.0),
}
# Annual change per unit latent rate (signs encode direction of decline).
ANNUAL = dict(cdsb=1.6, mmse=-2.4, adas=5.0, faq=3.2, hipp=-260.0)
# Measurement noise (SD) per scale. CDR-SB is deliberately noisy so a single
# scale cannot fully reveal the latent rate -- combining scales does better.
NOISE = dict(cdsb=0.9, mmse=1.4, adas=2.5, faq=1.3, hipp=180.0)
# Valid ranges for clipping.
CLIP = dict(cdsb=(0, 18), mmse=(0, 30), adas=(0, 85), faq=(0, 30), hipp=(2500, 9000))


def _latent_rate(rng, dx_sev, apoe4, age):
    """Per-subject progression rate (>=0-ish); faster for AD, APOE4, older age.

    Large idiosyncratic component so baseline diagnosis alone does NOT determine
    the outcome -- this leaves real predictive room for the on-study trajectory
    (the whole point of a longitudinal twin).
    """
    base = 0.30 + 0.32 * dx_sev            # CN<MCI<AD (weaker than outcome noise)
    apoe = 0.15 * apoe4                     # 0/1/2 alleles
    age_term = 0.008 * (age - 73.0)         # centred at cohort mean
    noise = rng.normal(0, 0.45)            # dominant idiosyncratic variation
    return np.clip(base + apoe + age_term + noise, 0.02, None)


def generate() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    os.makedirs(DATA_DIR, exist_ok=True)

    # ---- static baseline per subject --------------------------------------
    dx = rng.choice(DX_LEVELS, size=N_SUBJECTS, p=DX_PROBS)
    dx_sev = np.array([DX_LEVELS.index(d) for d in dx])          # 0/1/2
    age = np.clip(rng.normal(73, 7, N_SUBJECTS), 55, 92)
    sex = rng.integers(0, 2, N_SUBJECTS)                          # 0=M,1=F
    edu = np.clip(rng.normal(16, 2.7, N_SUBJECTS), 6, 20).round()
    # APOE4 dose: prevalence rises with diagnosis severity.
    p1 = np.array([0.25, 0.40, 0.55])[dx_sev]
    apoe4 = rng.binomial(2, p1)
    bmi = np.clip(rng.normal(26, 4, N_SUBJECTS), 16, 42)
    # Randomised arm: ~50% placebo. Treated get a synthetic slope reduction.
    is_placebo = rng.integers(0, 2, N_SUBJECTS)
    arm = np.where(is_placebo == 1, "Placebo", "ActiveDrug")
    trt_effect = np.where(is_placebo == 1, 1.0, 0.72)            # 28% slowing

    rate = np.array([_latent_rate(rng, dx_sev[i], apoe4[i], age[i])
                     for i in range(N_SUBJECTS)]) * trt_effect

    # All scales are noisy VIEWS of the SAME shared latent rate, each with a
    # small scale-specific perturbation. Because CDR-SB's own measurement is
    # noisy, revealing MMSE/ADAS/FAQ (independent noisy views of the same rate)
    # helps triangulate the latent rate and improves the CDR-SB forecast beyond
    # CDR-SB history alone. That cross-scale lift is the multivariate hypothesis.
    SCALE_INDEP = dict(cdsb=0.05, mmse=0.15, adas=0.15, faq=0.18, hipp=0.15)

    rows = []
    for i in range(N_SUBJECTS):
        d = dx[i]
        # Per-subject baseline offsets (between-subject variation).
        b0 = {s: BASE[d][s] + rng.normal(0, {
            "cdsb": 0.6, "mmse": 1.2, "adas": 3.0, "faq": 1.5, "hipp": 350.0
        }[s]) for s in ANNUAL}
        # Per-scale rate: mostly the shared rate + a small independent wobble.
        scale_rate = {}
        for s in ANNUAL:
            wobble = rng.normal(0, 0.12)
            scale_rate[s] = np.clip(rate[i] + SCALE_INDEP[s] * rate[i]
                                    + wobble, 0.02, None)
        for m in GRID:
            yrs = m / 12.0
            # Increasing dropout after baseline (worse progressors drop more).
            if m > 0:
                p_drop = 0.04 + 0.05 * (m / 24.0) + 0.05 * rate[i]
                if rng.random() < p_drop:
                    continue
            rec = dict(
                RID=1000 + i,
                VISCODE=VISCODE[m],
                Month=m,
                AGE=round(age[i] + yrs, 1),
                PTGENDER="Female" if sex[i] == 1 else "Male",
                PTEDUCAT=int(edu[i]),
                APOE4=int(apoe4[i]),
                DX_bl=d,
                ARM=arm[i],
                IS_PLACEBO=int(is_placebo[i]),
                BMI=round(bmi[i], 1),
            )
            for s in ANNUAL:
                val = b0[s] + ANNUAL[s] * scale_rate[s] * yrs + rng.normal(0, NOISE[s])
                lo, hi = CLIP[s]
                val = float(np.clip(val, lo, hi))
                col = {"cdsb": "CDRSB", "mmse": "MMSE", "adas": "ADAS13",
                       "faq": "FAQ", "hipp": "Hippocampus"}[s]
                rec[col] = round(val, 2)
            rows.append(rec)

    df = pd.DataFrame(rows)
    out = os.path.join(DATA_DIR, "adni_synth_long.csv")
    df.to_csv(out, index=False)
    n_subj = df["RID"].nunique()
    print(f"Synthetic ADNI cohort: {n_subj} subjects, {len(df)} visit-rows")
    print(f"  baseline Dx mix: "
          f"{df[df.Month == 0]['DX_bl'].value_counts(normalize=True).round(2).to_dict()}")
    print(f"  placebo/treated: "
          f"{df[df.Month == 0]['IS_PLACEBO'].value_counts().to_dict()}")
    print(f"  wrote -> {out}")
    return df


if __name__ == "__main__":
    generate()
