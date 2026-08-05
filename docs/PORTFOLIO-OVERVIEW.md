# Data Science Portfolio — Planning Overview

Five self-contained data science projects, one per industry, each in its own
repository. Together they demonstrate the full range of techniques: supervised and
unsupervised learning, clustering, feature extraction (PCA and others), data
wrangling, advanced neural networks, energy-based models, and both static and
longitudinal data.

Each project is built as a **hybrid**: clean `src/` modules + a demo notebook +
a detailed README, using **Python** with **TensorFlow/Keras** for deep learning.
Data is **real and public** wherever possible.

## Projects

| # | Industry | Project | Signature technique | Data |
|---|----------|---------|---------------------|------|
| 1 | Sport | Striker recruitment (Plymouth Argyle) | Similarity search + budget-constrained optimization | FBref / StatsBomb (public) |
| 2 | Finance | Transaction fraud & anomaly detection | **Energy-based model** (CD/Langevin) vs supervised baseline | IEEE-CIS / PaySim (public) |
| 3 | Pharma / health | Alzheimer's patient digital twin (CDR-SB) | Longitudinal deep learning digital twin | ADNI / TADPOLE (application) |
| 4 | Consultancy | E-commerce customer analytics | Segmentation → churn → CLV → budget allocation | UCI Online Retail II (public) |
| 5 | R&D | Molecular property prediction | **GNN + energy-based model** (CD/Langevin) | QM9 (public) |

## Technique coverage matrix

| Technique | 1 Sport | 2 Finance | 3 Alz. Twin | 4 Consultancy | 5 R&D |
|---|:---:|:---:|:---:|:---:|:---:|
| Supervised learning | ✅ | ✅ | ✅ | ✅ | ✅ |
| Unsupervised / clustering | ✅ | ✅ | ✅ | ✅ | ✅ |
| Feature extraction (PCA etc.) | ✅ | ✅ | ✅ | ✅ | ✅ |
| Data wrangling (headline) | ✅ | ✅ | ✅ | ✅ | ✅ |
| Advanced neural nets | — | ✅ | ✅ | — | ✅ (GNN) |
| **Energy-based models** | — | ✅ | — | — | ✅ |
| Longitudinal data | ✅ | ✅ | ✅ | ✅ | — |
| Static data | ✅ | ✅ | ✅ | ✅ | ✅ |
| Constrained optimization | ✅ | — | — | ✅ | — |

## Conventions across all repos

- **Stack:** Python, pandas, scikit-learn, TensorFlow/Keras; RDKit (project 5),
  PuLP/scipy for optimization (projects 1 & 4).
- **Structure:** `src/` modules, `notebooks/` demo, `tests/`, `data/{raw,processed}/`
  (gitignored), `results/`, detailed `README.md`, `requirements.txt`.
- **Reproducibility:** documented data-access steps, fixed seeds, cached raw pulls,
  small "quickstart" configs where full runs are compute-heavy.
- **Data governance:** no raw datasets or credentials committed; ADNI patient data
  never leaves the local environment.
- **Documentation:** each README covers problem, motivation, data access, method,
  results, and how to run.

## Plan files

- `01-sport-striker-recruitment.md`
- `02-finance-fraud-detection.md`
- `03-alzheimers-digital-twin.md`
- `04-consultancy-customer-analytics.md`
- `05-rd-molecular-property-prediction.md`

## Suggested build order

1. **Consultancy** (project 4) — cleanest public data, fastest to a polished result.
2. **Sport** (project 1) — your motivating example; scraping + optimization.
3. **Finance** (project 2) — first EBM; establishes the CD/Langevin training pattern.
4. **R&D** (project 5) — reuses the EBM pattern; adds GNN + RDKit.
5. **Alzheimer's twin** (project 3) — gated on ADNI approval; reuses existing code.
