# Alzheimer's Patient Digital Twin

A longitudinal deep-learning "digital twin" of an Alzheimer's patient that
forecasts disease progression, with the primary endpoint being **CDR-SB**
(Clinical Dementia Rating – Sum of Boxes). The twin supports progression
forecasting, "what-if" simulation, and patient stratification for trial design.

> Status: **planned / not yet built.** This repository currently holds the
> project plan. Implementation follows.

## Plan

See [`docs/PLAN.md`](docs/PLAN.md) for the full problem statement, data sourcing,
modelling approach, and deliverables. Portfolio context is in
[`docs/PORTFOLIO-OVERVIEW.md`](docs/PORTFOLIO-OVERVIEW.md).

## Signature technique

Longitudinal deep-learning digital twin (repeated clinical visits + static
baseline/genetics) predicting CDR-SB, with patient subtyping.

## Data

ADNI / TADPOLE (access by application).
