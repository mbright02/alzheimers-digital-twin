# Alzheimer's Patient Digital Twin

A longitudinal digital twin that forecasts Alzheimer's disease progression, with
the primary endpoint **CDR-SB** (Clinical Dementia Rating – Sum of Boxes). Given
a patient's baseline profile plus any early follow-up visits, the twin produces a
*distribution* over future CDR-SB that sharpens as more visits are revealed. Two
generative twins — a conditional RBM and a latent Neural ODE — sit alongside a
tiered regression benchmark, all wrapped in an interactive Streamlit dashboard.

## Data: synthetic, ADNI-shaped, publishable

Real Alzheimer's cohorts (ADNI, OASIS, NACC, internal trial data) are all
access-controlled and cannot be redistributed. So this repository ships a **fully
synthetic, ADNI-shaped cohort** — generated locally, git-ignored, and realistic
enough that the full methodology runs end-to-end. Code holding real ADNI data can
swap in a thin loader without touching the models.

See [`docs/REPORT.md`](docs/REPORT.md) for the full data-sourcing rationale,
model descriptions, and results, and [`docs/PLAN.md`](docs/PLAN.md) for the
original project plan.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. generate the synthetic cohort + build the model matrix
python data_synthesis/generate_cohort.py
python data_synthesis/build_dataset.py

# 2. run the models
python models/tier0_baseline.py        # baseline-only floor
python models/tier1_longitudinal.py    # value of early visits
python models/analyze_features.py      # feature importance
python models/tier2_crbm.py            # conditional-RBM twin
python models/neural_ode.py            # latent Neural-ODE twin

# 3. interactive dashboard
streamlit run app.py

# 4. tests
pytest -q
```

## Layout

```
data_synthesis/   synthetic ADNI cohort generator + wide-matrix builder
models/           common helpers, tier0/1, CRBM, Neural ODE, feature analysis
app.py            Streamlit digital-twin dashboard
tests/            end-to-end pipeline + model tests
docs/             REPORT.md, PLAN.md
data/             generated locally (git-ignored)
```

## Notes

- Signature technique: longitudinal generative digital twin (CRBM + Neural ODE)
  predicting CDR-SB, trained on placebo patients for counterfactual comparison.
- Everything is seeded (`SEED = 42`) and deterministic.
- No real, internal, or licence-restricted data is present in this repository.
