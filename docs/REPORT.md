# Alzheimer's Digital Twin — Report

A longitudinal digital twin that forecasts Alzheimer's disease progression, with
the primary endpoint **CDR-SB** (Clinical Dementia Rating – Sum of Boxes). Given
a patient's baseline profile and any early follow-up visits, the twin produces a
distribution over future CDR-SB, and that forecast tightens as more visits are
revealed. Two generative twins (a conditional RBM and a latent Neural ODE) sit
alongside a tiered regression benchmark.

---

## 1. Data sourcing and why this repository uses synthetic data

Alzheimer's progression modelling needs **longitudinal cohort data**: repeated
clinical visits per patient, each recording cognitive/functional scales and
imaging-derived measures. The problem for any *public* project is that essentially
every such cohort is **access-controlled and cannot be redistributed**. Patient
records are identifiable clinical data, released only under a Data Use Agreement,
and never licensed for republication.

This is true across the field, not a quirk of one dataset:

| Source | Access | Public API | Redistributable in a public repo |
|--------|--------|-----------|----------------------------------|
| **ADNI / TADPOLE** | Application + Data Use Agreement | No (IDA download portal) | ❌ No |
| **OASIS-3/4** | Registration + DUA | No | ❌ No |
| **NACC, AIBL** | Application | No | ❌ No |

There is therefore **no real Alzheimer's cohort that is both openly accessible
and licensed for republication**. A portfolio project still has to be runnable
and inspectable by anyone, so "publishable" here means **public code + synthetic
data**: the data layer is a fully synthetic, ADNI-shaped cohort generated locally
and git-ignored, while the modelling code is exactly what would run on real data.
A holder of an approved ADNI/ADNIMERGE extract can plug it in via a thin loader
(see §5) without changing any model code.

This mirrors the approach used across the wider portfolio: use real data where the
licence allows it, and a deterministic synthetic generator where it does not, so
the pipeline always runs end-to-end for any reader.

### Design principle: nothing restricted in the repo
The repository contains **no real, licence-restricted, or otherwise private
data**, and no connection details, credentials, schema, or cohort identifiers of
any kind. Only the model code — which reads a generic
`data/model_dataset.parquet` — and the synthetic generator are included. A test
(`test_no_real_data_or_internal_refs`) fails the build if any restricted
data-source token reappears in the code.

---

## 2. The synthetic ADNI cohort

`data_synthesis/generate_cohort.py` emits an ADNIMERGE-style long table
(`RID, VISCODE, Month, AGE, PTGENDER, PTEDUCAT, APOE4, DX_bl, ARM, IS_PLACEBO,
CDRSB, MMSE, ADAS13, FAQ, Hippocampus`) on the visit grid **M0/6/12/18/24**.
`data_synthesis/build_dataset.py` pivots it to the wide, one-row-per-subject
matrix the models consume.

Design choices that make the synthetic data a faithful, *learnable* stand-in:

- **Shared latent progression rate.** Each subject has one latent rate that
  drives all scales together, so CDR-SB / MMSE / ADAS13 / FAQ / hippocampus decline
  in a correlated way — the cross-scale structure a multivariate twin exploits.
- **Clinically-shaped priors.** Baseline anchors per diagnosis (CN/MCI/AD), with
  the rate increasing for AD, APOE4 carriers and older age, matching established
  ADNI patterns.
- **Idiosyncratic variation dominates diagnosis.** Baseline diagnosis alone does
  *not* determine the outcome, which is what leaves real predictive room for the
  on-study trajectory — the entire point of a longitudinal twin.
- **Measurement noise + dropout.** Each scale is a noisy observation; visits drop
  out increasingly over time (more for faster progressors), as in real cohorts.
- **A synthetic treatment arm** gets a modest slope reduction, so the
  placebo-vs-treated counterfactual in the dashboard is meaningful.
- **Seeded** (`SEED = 42`): the cohort is byte-for-byte reproducible.

Cohort: **2,000 subjects, ~9,150 visit-rows**; baseline mix ≈ CN 32% / MCI 47% /
AD 21%; ≈ 50% placebo. Placebo patients are split train/test (80/20); treated are
held aside as counterfactual comparators.

---

## 3. Models

| Tier | Model | What it uses | Role |
|------|-------|--------------|------|
| 0 | Linear / Ridge | baseline only (`cdsb_0`, age, sex) | interpretable floor |
| 1 | Linear / Ridge / HistGBM | baseline + early visits (M6, M12) | value of longitudinal data |
| 2 | **Conditional RBM** | baseline + revealable multi-scale trajectories | generative twin, clamped sampling |
| 2 | **Latent Neural ODE** | encoder → ODE dynamics → decoder | continuous-time generative twin |

The generative twins produce a *distribution* over the CDR-SB trajectory.
Observed visits are clamped; revealing any scale's follow-up updates the forecast.
Both are trained on **placebo** patients only, so a treated patient can be
compared against their own untreated twin (the counterfactual).

---

## 4. Results (synthetic cohort, seeded)

**Nested regression — CDR-SB @ M24, held-out placebo test:**

| Feature set | R² |
|-------------|-----|
| A — static only | 0.691 |
| B — + CDR-SB trajectory (M0/6/12) | 0.837 |
| C — + other-scale trajectories | 0.844 |

- **Longitudinal lift (A→B): +0.15 R².** Early on-study visits are the dominant
  driver of a better endpoint forecast — the project's headline finding.
- **Multivariate lift (B→C): +0.007 R².** Other scales add a little beyond
  CDR-SB's own history; permutation importance is dominated by `cdsb_12`.
- **CRBM reveal curve.** Endpoint R² rises monotonically as follow-up visits are
  revealed (baseline-only → observe M6 → observe M6,12), confirming the twin
  behaves like a twin: more evidence ⇒ a sharper, more accurate forecast.

> These numbers describe the **synthetic** cohort and exist to demonstrate the
> methodology end-to-end; they are not clinical results.

---

## 5. Using real ADNI data

The models depend only on `data/model_dataset.parquet` with the documented
column schema. To run on real data, a holder of an approved ADNI/ADNIMERGE
extract can replace `data_synthesis/` with a loader that renames ADNIMERGE
columns to the internal keys (`CDRSB→cdsb`, `MMSE→mmse`, `ADAS13→adas`,
`FAQ→faq`, `Hippocampus→hipp`; `DX_bl→dx_sev`; `APOE4`, `PTEDUCAT→edu_years`,
etc.) and writes the same wide matrix. No model code changes are required.

---

## 6. Reproducibility

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python data_synthesis/generate_cohort.py   # -> data/adni_synth_long.csv
python data_synthesis/build_dataset.py      # -> data/model_dataset.parquet

python models/tier0_baseline.py
python models/tier1_longitudinal.py
python models/analyze_features.py
python models/tier2_crbm.py
python models/neural_ode.py

streamlit run app.py                         # interactive twin dashboard
pytest -q                                    # 7 tests
```

Everything is seeded (`SEED = 42`); synthetic data is generated locally and is
git-ignored. No real or licence-restricted data is present in this repository.
