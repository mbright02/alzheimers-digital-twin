# Project 3 — Healthcare: Alzheimer's Patient Digital Twin

**Industry:** Pharma / clinical research / digital health
**Repo (planned):** `alzheimers-digital-twin`
**Signature technique:** Longitudinal deep learning digital twin predicting disease
progression (CDR-SB), with patient subtyping
**Data type:** Longitudinal (repeated clinical visits) + static (baseline, genetics)

---

## 1. Problem statement

Build a **digital twin** of an Alzheimer's patient: a data-driven virtual model
that ingests a patient's clinical history and forecasts their disease trajectory,
with the primary endpoint being **CDR-SB (Clinical Dementia Rating – Sum of
Boxes)**. The twin supports "what-if" simulation, progression forecasting, and
patient stratification for trial design.

> Reuses existing digital-twin modeling code; the new element is adapting it to the
> ADNI/TADPOLE data source and the CDR-SB endpoint.

## 2. Why this matters (motivation)

Alzheimer's trials are long, expensive, and frequently fail partly due to
heterogeneous progression — patients decline at very different rates. A digital
twin that forecasts individual CDR-SB trajectories enables: better trial
enrichment (recruit likely progressors), synthetic control arms, and clearer
communication of expected decline. Sum-of-boxes is a standard, clinically
meaningful global severity measure.

## 3. Data

- **Primary:** [ADNI](https://adni.loni.usc.edu/) and the
  [TADPOLE](https://tadpole.grand-challenge.org/) challenge derivative (curated for
  longitudinal progression prediction).
- **Access:** ADNI requires a **free data-use application** — README must document
  the application process; code assumes the ADNI/TADPOLE schema and never commits
  raw patient data.
- **Features:** Baseline demographics, APOE genotype (static); cognitive scores,
  MRI-derived volumes, CSF biomarkers across visits (longitudinal). Target: CDR-SB
  at future visits.

## 4. Method

1. **Data wrangling** — Align irregular visit intervals, handle missingness (large
   in ADNI) via masking / imputation, construct per-patient visit sequences,
   define prediction windows (e.g. predict CDR-SB at +12/+24 months).
2. **Feature extraction** — **PCA / autoencoder** on high-dimensional imaging and
   biomarker features; retain interpretable components.
3. **Patient subtyping (unsupervised)** — Cluster baseline + early-trajectory
   features to identify progression subtypes (slow vs. rapid decliners); characterize
   clusters clinically.
4. **Digital twin / progression model (supervised, longitudinal)** — Sequence model
   (LSTM/GRU or temporal transformer) in TensorFlow/Keras mapping a patient's
   history to future CDR-SB. Handle irregular sampling with time-delta inputs and
   masking. Reuse existing twin code, adapted to this endpoint.
5. **Uncertainty & simulation** — Probabilistic outputs (MC dropout / quantile
   loss) for trajectory confidence bands; "what-if" perturbation of inputs to
   simulate intervention scenarios.
6. **Evaluation** — Longitudinal MAE/RMSE on CDR-SB, subtype-stratified error,
   calibration of uncertainty; compare against a linear mixed-effects baseline.

## 5. Repository layout (hybrid)

```
alzheimers-digital-twin/
├── README.md               # includes ADNI data-use application steps
├── data/{raw,processed}/   # gitignored; no patient data committed
├── src/
│   ├── ingest/             # ADNI/TADPOLE loaders, visit alignment
│   ├── features/           # imputation, PCA
│   ├── subtyping/          # clustering
│   ├── twin/               # sequence progression model (reused code)
│   └── evaluation/
├── notebooks/
│   └── demo_twin_progression.ipynb
├── tests/
├── results/                # trajectory plots, subtype profiles, error tables
└── requirements.txt
```

## 6. Deliverables & results

- Individual CDR-SB trajectory forecasts with uncertainty bands.
- Progression subtypes with clinical characterization.
- Error tables vs. a mixed-effects baseline, stratified by subtype.
- "What-if" simulation demo (e.g. simulate a slower-decline scenario).

## 7. Techniques demonstrated

Longitudinal data wrangling · missing-data handling · PCA/autoencoder feature
extraction · clustering (patient subtyping) · advanced neural nets (recurrent /
temporal) · uncertainty quantification · digital-twin simulation.

## 8. Risks / notes

- **Data governance:** never commit ADNI data; keep credentials out of the repo;
  document the application/approval path.
- Missingness in ADNI is substantial — the imputation/masking strategy is a core,
  defensible design decision to document.
- State the endpoint definition and prediction horizon precisely to avoid leakage.
