"""Shared utilities for the Python cross-toolchain churn replication."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(path: Path | None = None) -> dict[str, Any]:
    cfg_path = path or (PROJECT_ROOT / "config" / "params.yml")
    with cfg_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def clean_telco_raw(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Apply the exact deterministic cleaning rules specified in the project plan."""
    df = raw_df.copy()

    # 1. Verify customerID uniqueness
    n_rows = len(df)
    n_unique = df["customerID"].nunique(dropna=False)
    if n_unique != n_rows:
        raise ValueError(f"Expected {n_rows} unique customerIDs, found {n_unique}.")

    # 2. Verify all blank TotalCharges rows belong strictly to tenure == 0
    tc_str = df["TotalCharges"].astype(str).str.strip()
    blank_mask = df["TotalCharges"].isna() | (tc_str == "")
    n_blank = int(blank_mask.sum())
    blank_tenures = df.loc[blank_mask, "tenure"].unique().tolist()
    if n_blank != 11 or blank_tenures != [0]:
        raise ValueError(
            f"Unexpected TotalCharges blanks: count={n_blank}, tenures={blank_tenures}"
        )

    df["TotalCharges"] = np.where(blank_mask, 0.0, pd.to_numeric(tc_str, errors="coerce"))
    df["SeniorCitizen"] = np.where(df["SeniorCitizen"] == 1, "Yes", "No")
    df["MultipleLines"] = df["MultipleLines"].replace("No phone service", "No")

    internet_dependent = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    for col in internet_dependent:
        df[col] = df[col].replace("No internet service", "No")

    df["Churn"] = (df["Churn"] == "Yes").astype(int)

    if int(df.isna().sum().sum()) != 0:
        raise ValueError("Missing values remain after cleaning.")

    return df


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    sorted_x = x[order]
    n = len(x)
    midranks = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        midranks[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    out = np.empty(n, dtype=float)
    out[order] = midranks
    return out


def delong_roc_ci(
    y_true: np.ndarray, y_prob: np.ndarray, auc_null: float = 0.50
) -> dict[str, float]:
    """Exact fast DeLong AUC, 95% CI, and one-sided z-test against H0: AUC = auc_null."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)

    pos = y_prob[y_true == 1]
    neg = y_prob[y_true == 0]
    m, n = len(pos), len(neg)

    all_scores = np.concatenate([pos, neg])
    tx = _compute_midrank(pos)
    ty = _compute_midrank(neg)
    tz = _compute_midrank(all_scores)

    auc_val = float((tz[:m].sum() - m * (m + 1) / 2.0) / (m * n))
    v01 = (tz[:m] - tx) / n
    v10 = 1.0 - (tz[m:] - ty) / m
    sx = float(np.cov(v01)) if m > 1 else 0.0
    sy = float(np.cov(v10)) if n > 1 else 0.0
    var = sx / m + sy / n
    se = float(np.sqrt(max(var, 1e-12)))

    z_crit = stats.norm.ppf(0.975)
    ci_lower = max(0.0, auc_val - z_crit * se)
    ci_upper = min(1.0, auc_val + z_crit * se)
    z_stat = (auc_val - auc_null) / se
    p_val = float(stats.norm.sf(z_stat))

    return {
        "auc_delong": auc_val,
        "auc_ci_lower": ci_lower,
        "auc_ci_upper": ci_upper,
        "auc_z_stat": float(z_stat),
        "auc_p_value": p_val,
    }


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
    auc_null: float = 0.50,
) -> dict[str, float]:
    """Compute classification metrics matching R's yardstick + pROC evaluation suite."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else np.nan
    dl = delong_roc_ci(y_true, y_prob, auc_null=auc_null)

    return {
        "threshold": float(threshold),
        "auc_sklearn": float(roc_auc_score(y_true, y_prob)),
        "auc_delong": dl["auc_delong"],
        "auc_ci_lower": dl["auc_ci_lower"],
        "auc_ci_upper": dl["auc_ci_upper"],
        "auc_z_stat": dl["auc_z_stat"],
        "auc_p_value": dl["auc_p_value"],
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "specificity": specificity,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def optimize_cv_threshold(
    y_true: np.ndarray, oof_prob: np.ndarray, cfg: dict[str, Any]
) -> tuple[dict[str, float], pd.DataFrame]:
    """Sweep thresholds strictly on out-of-fold CV predictions."""
    th_cfg = cfg["thresholds"]
    recall_target = float(cfg["hypothesis"]["recall_target"])

    n_steps = int(round((th_cfg["grid_max"] - th_cfg["grid_min"]) / th_cfg["grid_step"])) + 1
    grid = np.round(np.linspace(th_cfg["grid_min"], th_cfg["grid_max"], n_steps), 4)

    rows = []
    for th in grid:
        y_pred = (oof_prob >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        rec = float(recall_score(y_true, y_pred, zero_division=0))
        pre = float(precision_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        spc = float(tn / (tn + fp)) if (tn + fp) > 0 else np.nan
        rows.append(
            {
                "threshold": float(th),
                "recall": rec,
                "precision": pre,
                "f1": f1,
                "specificity": spc,
                "youden_j": rec + spc - 1.0,
            }
        )

    sweep_df = pd.DataFrame(rows)
    feasible = sweep_df[sweep_df["recall"] >= recall_target]
    if not feasible.empty:
        best = feasible.sort_values(["f1", "precision"], ascending=[False, False]).iloc[0]
    else:
        best = sweep_df.sort_values(["recall", "f1"], ascending=[False, False]).iloc[0]

    return best.to_dict(), sweep_df


def build_r_python_parity(
    py_test_df: pd.DataFrame, r_metrics_path: Path
) -> pd.DataFrame | None:
    """Merge Python test metrics against R's saved test evaluation table."""
    if not r_metrics_path.exists():
        return None

    r_df = pd.read_csv(r_metrics_path)
    r_sub = r_df[
        ["model", "threshold_type", "threshold", "auc_yardstick", "recall", "precision", "f1"]
    ].rename(
        columns={
            "threshold": "r_threshold",
            "auc_yardstick": "r_auc",
            "recall": "r_recall",
            "precision": "r_precision",
            "f1": "r_f1",
        }
    )

    py_sub = py_test_df[
        ["model", "threshold_type", "threshold", "auc_sklearn", "recall", "precision", "f1"]
    ].rename(
        columns={
            "threshold": "py_threshold",
            "auc_sklearn": "py_auc",
            "recall": "py_recall",
            "precision": "py_precision",
            "f1": "py_f1",
        }
    )

    merged = pd.merge(r_sub, py_sub, on=["model", "threshold_type"], how="inner")
    merged["delta_auc_py_minus_r"] = merged["py_auc"] - merged["r_auc"]
    merged["delta_recall_py_minus_r"] = merged["py_recall"] - merged["r_recall"]
    merged["delta_f1_py_minus_r"] = merged["py_f1"] - merged["r_f1"]
    return merged
