"""Shared helpers for the digital-twin models (loading, evaluation)."""

import os
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")

TARGET = "cdsb_18"


def load_dataset():
    """Load the wide patient-trajectory matrix built by build_dataset.py."""
    return pd.read_parquet(os.path.join(DATA_DIR, "model_dataset.parquet"))


def make_xy(df, features, target=TARGET):
    """Rows with all features + target present, split into train/test frames."""
    cols = features + [target, "split"]
    sub = df[cols].dropna(subset=features + [target])
    tr = sub[sub["split"] == "train"]
    te = sub[sub["split"] == "test"]
    return (
        tr[features].values, tr[target].values,
        te[features].values, te[target].values,
    )


def evaluate(y_true, y_pred):
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def print_metrics(name, m, n=None):
    tag = f"  (n_test={n})" if n is not None else ""
    print(f"  {name:32s}  RMSE={m['rmse']:.3f}  MAE={m['mae']:.3f}  R2={m['r2']:.3f}{tag}")
