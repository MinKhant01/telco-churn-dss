"""End-to-end Python (scikit-learn + XGBoost + imbalanced-learn) replication pipeline."""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from utils import (
    PROJECT_ROOT,
    build_r_python_parity,
    clean_telco_raw,
    compute_binary_metrics,
    load_config,
    optimize_cv_threshold,
)

warnings.filterwarnings("ignore", category=UserWarning)


def save_seaborn_boxplots(clean_df: pd.DataFrame, out_path: Path) -> None:
    """Draw outlier review boxplots using seaborn per project specification."""
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    plot_df = clean_df[["Churn", *num_cols]].copy()
    plot_df["Churn Status"] = np.where(plot_df["Churn"] == 1, "Yes", "No")

    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.4))
    palette = {"Yes": "#D55E00", "No": "#0072B2"}

    for ax, col in zip(axes, num_cols):
        sns.boxplot(
            data=plot_df,
            x="Churn Status",
            y=col,
            hue="Churn Status",
            order=["Yes", "No"],
            palette=palette,
            legend=False,
            width=0.55,
            ax=ax,
        )
        ax.set_title(col, fontweight="bold")
        ax.set_xlabel("Churn Status")
        ax.set_ylabel("Observed Value")

    fig.suptitle(
        "Python (Seaborn) Outlier Review of Continuous Customer Features (n = 7,043)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_parity_plot(parity_df: pd.DataFrame, out_path: Path) -> None:
    """Plot R vs. Python held-out test AUC and CV-tuned Recall side-by-side."""
    tuned = parity_df[parity_df["threshold_type"] == "cv_tuned"].copy()

    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

    auc_long = tuned.melt(
        id_vars="model",
        value_vars=["r_auc", "py_auc"],
        var_name="Toolchain",
        value_name="AUC",
    )
    auc_long["Toolchain"] = auc_long["Toolchain"].map(
        {"r_auc": "R (tidymodels)", "py_auc": "Python (scikit-learn/XGB)"}
    )

    sns.barplot(
        data=auc_long,
        x="model",
        y="AUC",
        hue="Toolchain",
        palette={"R (tidymodels)": "#0072B2", "Python (scikit-learn/XGB)": "#009E73"},
        ax=axes[0],
    )
    axes[0].axhline(0.80, color="#D55E00", linestyle="--", linewidth=1.1, label="Target (0.80)")
    axes[0].set_ylim(0.65, 0.92)
    axes[0].set_title("Held-Out Test AUC: R vs. Python", fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=15)

    rec_long = tuned.melt(
        id_vars="model",
        value_vars=["r_recall", "py_recall"],
        var_name="Toolchain",
        value_name="Recall",
    )
    rec_long["Toolchain"] = rec_long["Toolchain"].map(
        {"r_recall": "R (tidymodels)", "py_recall": "Python (scikit-learn/XGB)"}
    )

    sns.barplot(
        data=rec_long,
        x="model",
        y="Recall",
        hue="Toolchain",
        palette={"R (tidymodels)": "#0072B2", "Python (scikit-learn/XGB)": "#009E73"},
        ax=axes[1],
    )
    axes[1].axhline(0.70, color="#D55E00", linestyle="--", linewidth=1.1, label="Target (0.70)")
    axes[1].set_ylim(0.30, 0.90)
    axes[1].set_title("Held-Out Test Recall (CV-Tuned): R vs. Python", fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=15)

    fig.suptitle(
        "Cross-Toolchain Verification on Identical Held-Out Test Split (n = 1,409)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    cfg = load_config()
    seed = int(cfg["project"]["seed"])

    raw_path = PROJECT_ROOT / cfg["paths"]["raw_data"]
    manifest_path = PROJECT_ROOT / cfg["paths"]["processed_dir"] / "split_manifest.csv"
    tables_dir = PROJECT_ROOT / cfg["paths"]["tables_dir"]
    figures_dir = PROJECT_ROOT / cfg["paths"]["figures_dir"]
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("=== [PY-01] Loading, auditing, and aligning with shared R/Python split ===")
    raw_df = pd.read_csv(raw_path, dtype={"TotalCharges": str})
    clean_df = clean_telco_raw(raw_df)
    save_seaborn_boxplots(clean_df, figures_dir / "py_01_outlier_boxplots.png")

    manifest_df = pd.read_csv(manifest_path)
    aligned = clean_df.merge(manifest_df, on="customerID", how="inner", validate="one_to_one")
    if len(aligned) != len(clean_df):
        raise ValueError("split_manifest.csv does not match all raw customerID records.")

    train_df = aligned[aligned["split"] == "train"].drop(columns=["customerID", "split"]).reset_index(drop=True)
    test_df = aligned[aligned["split"] == "test"].drop(columns=["customerID", "split"]).reset_index(drop=True)

    X_train = train_df.drop(columns=["Churn"])
    y_train = train_df["Churn"].to_numpy(dtype=int)
    X_test = test_df.drop(columns=["Churn"])
    y_test = test_df["Churn"].to_numpy(dtype=int)

    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    class_weight_ratio = n_neg / n_pos
    print(
        f"Aligned split -> Train: {len(train_df)} (churn={y_train.mean():.4f}) | "
        f"Test: {len(test_df)} (churn={y_test.mean():.4f}) | "
        f"Weight ratio: {class_weight_ratio:.4f}"
    )

    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    cat_cols = [c for c in X_train.columns if c not in num_cols]

    # Reference-level encoding for linear model; full one-hot for tree ensembles
    prep_linear = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )
    prep_tree = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(drop=None, handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )

    cv = StratifiedKFold(n_splits=int(cfg["modeling"]["cv_folds"]), shuffle=True, random_state=seed)
    class_wts = {0: 1.0, 1: class_weight_ratio}

    print("=== [PY-02] 5-Fold Stratified CV Tuning & OOF Threshold Optimization ===")

    # 1. Logistic Regression (Class-Weighted)
    print("--- Model 1: Logistic Regression (Class-Weighted) ---")
    lr_pipe = Pipeline(
        [
            ("prep", prep_linear),
            (
                "clf",
                LogisticRegression(
                    class_weight=class_wts,
                    max_iter=1000,
                    solver="lbfgs",
                ),
            ),
        ]
    )
    lr_search = GridSearchCV(
        lr_pipe,
        param_grid={"clf__C": [0.01, 0.1, 1.0, 10.0, 100.0]},
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    lr_search.fit(X_train, y_train)

    # 2. Random Forest (Class-Weighted)
    print("--- Model 2: Random Forest (Class-Weighted) ---")
    rf_pipe = Pipeline(
        [
            ("prep", prep_tree),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=int(cfg["modeling"]["rf_trees"]),
                    class_weight=class_wts,
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_search = RandomizedSearchCV(
        rf_pipe,
        param_distributions={
            "clf__max_features": randint(2, 16),
            "clf__min_samples_leaf": randint(2, 41),
            "clf__max_depth": [None, 6, 10, 14, 20],
        },
        n_iter=int(cfg["modeling"]["rf_grid_size"]),
        scoring="roc_auc",
        cv=cv,
        random_state=seed,
        n_jobs=-1,
        refit=True,
    )
    rf_search.fit(X_train, y_train)

    # 3. Gradient Boosting (XGBoost with scale_pos_weight)
    print("--- Model 3: XGBoost (scale_pos_weight) ---")
    xgb_pipe = Pipeline(
        [
            ("prep", prep_tree),
            (
                "clf",
                XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    scale_pos_weight=class_weight_ratio,
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    xgb_param_dist = {
        "clf__n_estimators": randint(150, 1400),
        "clf__max_depth": randint(1, 8),
        "clf__learning_rate": loguniform(0.005, 0.2),
        "clf__min_child_weight": randint(1, 25),
        "clf__gamma": loguniform(1e-5, 2.0),
    }
    xgb_search = RandomizedSearchCV(
        xgb_pipe,
        param_distributions=xgb_param_dist,
        n_iter=int(cfg["modeling"]["xgb_grid_size"]),
        scoring="roc_auc",
        cv=cv,
        random_state=seed,
        n_jobs=-1,
        refit=True,
    )
    xgb_search.fit(X_train, y_train)

    # 4. SMOTE Benchmark (Unweighted XGBoost + imbalanced-learn SMOTE inside CV folds)
    print("--- Model 4: XGBoost (SMOTE Benchmark, Training Folds Only) ---")
    xgb_smote_pipe = ImbPipeline(
        [
            ("prep", prep_tree),
            ("smote", SMOTE(random_state=seed)),
            (
                "clf",
                XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    xgb_smote_search = RandomizedSearchCV(
        xgb_smote_pipe,
        param_distributions=xgb_param_dist,
        n_iter=int(cfg["modeling"]["xgb_grid_size"]),
        scoring="roc_auc",
        cv=cv,
        random_state=seed,
        n_jobs=-1,
        refit=True,
    )
    xgb_smote_search.fit(X_train, y_train)

    searches = {
        "logistic_weighted": lr_search,
        "rf_weighted": rf_search,
        "xgb_weighted": xgb_search,
        "xgb_smote": xgb_smote_search,
    }

    cv_rows = []
    test_rows = []
    param_rows = []

    print("=== [PY-03] Leak-Free Threshold Selection & Single Held-Out Test Evaluation ===")
    for model_name, search in searches.items():
        best_est = search.best_estimator_
        oof_probs = cross_val_predict(
            best_est, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
        )[:, 1]
        cv_auc = float(roc_auc_score(y_train, oof_probs))
        best_th_info, _ = optimize_cv_threshold(y_train, oof_probs, cfg)
        tuned_th = float(best_th_info["threshold"])

        cv_rows.append(
            {
                "model": model_name,
                "cv_auc": cv_auc,
                "cv_auc_grid_mean": float(search.best_score_),
                **best_th_info,
            }
        )
        param_rows.append({"model": model_name, "best_params": str(search.best_params_)})

        # Single evaluation on untouched held-out test set
        test_probs = best_est.predict_proba(X_test)[:, 1]
        for label, th in [("default_0.50", 0.50), ("cv_tuned", tuned_th)]:
            m = compute_binary_metrics(
                y_test,
                test_probs,
                threshold=th,
                auc_null=float(cfg["hypothesis"]["auc_null"]),
            )
            m["meets_auc_target"] = m["auc_sklearn"] >= float(cfg["hypothesis"]["auc_target"])
            m["meets_recall_target"] = m["recall"] >= float(cfg["hypothesis"]["recall_target"])
            test_rows.append({"model": model_name, "threshold_type": label, **m})

    cv_df = pd.DataFrame(cv_rows)
    test_df = pd.DataFrame(test_rows)
    params_df = pd.DataFrame(param_rows)

    cv_df.to_csv(tables_dir / "py_02_cv_model_comparison.csv", index=False)
    test_df.to_csv(tables_dir / "py_03_test_evaluation_metrics.csv", index=False)
    params_df.to_csv(tables_dir / "py_02_best_hyperparameters.csv", index=False)

    print("\n--- Python 5-Fold CV Summary ---")
    print(cv_df[["model", "cv_auc", "threshold", "recall", "precision", "f1"]].to_string(index=False))

    print("\n--- Python Held-Out Test Evaluation (CV-Tuned) ---")
    tuned_test = test_df[test_df["threshold_type"] == "cv_tuned"]
    print(
        tuned_test[
            ["model", "threshold", "auc_sklearn", "recall", "precision", "f1", "auc_z_stat", "meets_auc_target", "meets_recall_target"]
        ].to_string(index=False)
    )

    # 5. Cross-Toolchain Parity Comparison against R
    r_metrics_path = tables_dir / "03_test_evaluation_metrics.csv"
    parity_df = build_r_python_parity(test_df, r_metrics_path)
    if parity_df is not None:
        parity_df.to_csv(tables_dir / "py_04_r_vs_python_parity.csv", index=False)
        save_parity_plot(parity_df, figures_dir / "py_02_r_vs_python_parity.png")
        print("\n--- Cross-Toolchain Parity (R vs. Python, CV-Tuned) ---")
        p_tuned = parity_df[parity_df["threshold_type"] == "cv_tuned"]
        print(
            p_tuned[
                ["model", "r_auc", "py_auc", "delta_auc_py_minus_r", "r_recall", "py_recall", "r_f1", "py_f1"]
            ].to_string(index=False)
        )

    elapsed = (time.perf_counter() - t0) / 60.0
    print(f"\n=== Python replication completed cleanly in {elapsed:.2f} minutes ===")


if __name__ == "__main__":
    main()
