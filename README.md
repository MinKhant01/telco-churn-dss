# Telco Customer Churn Decision Support System (DSS)

An end-to-end, reproducible machine learning pipeline and interactive Shiny Decision Support System predicting customer churn on the [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) dataset ($n = 7{,}043$).

## Key Findings (Held-Out Test Set, $n = 1{,}409$)

| Model | 5-Fold CV AUC | Test AUC (95% DeLong CI) | CV Threshold | Test Recall | Test Precision | Test F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Weighted — Champion)** | **0.8441** | **0.8474** [0.8254, 0.8695] | **0.55** | **77.8%** | **55.6%** | **0.649** |
| XGBoost (Weighted, `scale_pos_weight`) | 0.8470 | 0.8488 [0.8271, 0.8705] | 0.58 | 74.6% | 56.1% | 0.641 |
| Random Forest (`ranger`, Weighted) | 0.8453 | 0.8462 [0.8243, 0.8681] | 0.54 | 71.7% | 57.1% | 0.636 |
| XGBoost (SMOTE Benchmark) | 0.8446 | 0.7440 [0.7159, 0.7720] | 0.59 | 39.0% | 52.9% | 0.449 |

* **Hypothesis Verdict:** Rejects $H_0: \text{AUC} = 0.50$ ($z = 30.86$, $p = 2.31 \times 10^{-209}$) and exceeds both pre-specified targets ($\text{AUC} \ge 0.80$, $\text{Recall} \ge 70\%$).
* **Parsimony Rule:** Weighted logistic regression was selected as the DSS champion because tuned XGBoost improved 5-fold CV AUC by only $+0.0029$ (below the $0.01$ margin), while logistic regression achieved the highest held-out F1 ($0.649$) and provides directly interpretable odds ratios.
* **Simulated Retention Impact:** At a 25% campaign save rate, flagging 523 accounts (291 true churners) projects a **19.45% overall churn reduction** (exceeding the 15% DSS goal; break-even save rate = **19.28%**) and **$67,901/year** in retained test-cohort revenue.

## Quickstart & Reproducibility

```zsh
# 1. Clone repository
git clone [https://github.com/MinKhant01/telco-churn-dss.git](https://github.com/MinKhant01/telco-churn-dss.git)
cd telco-churn-dss

# 2. Restore pinned R environment
Rscript -e 'renv::restore()'

# 3. Reproduce full R modeling pipeline
Rscript scripts/run_all.R

# 4. Launch interactive Shiny DSS locally
Rscript -e 'shiny::runApp("app", launch.browser = TRUE)'
```

## Cross-Toolchain Verification (R vs. Python)

To verify implementation integrity, the full pipeline was independently replicated in Python (`pandas`, `scikit-learn`, `xgboost`, `imbalanced-learn`) using the exact same `data/processed/split_manifest.csv` 80/20 split and `config/params.yml` configuration:

| Model | R Test AUC | Python Test AUC | Δ AUC (Py − R) | R Recall | Py Recall | R F1 | Py F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Weighted — Champion)** | **0.8474** | **0.8474** | **−0.0001** | **77.8%** | **78.1%** | **0.649** | **0.645** |
| Random Forest (Weighted) | 0.8462 | 0.8471 | +0.0009 | 71.7% | 76.2% | 0.636 | 0.635 |
| XGBoost (Weighted, `scale_pos_weight`) | 0.8488 | 0.8498 | +0.0010 | 74.6% | 77.0% | 0.641 | 0.630 |
| XGBoost (SMOTE Benchmark) | 0.7440 | 0.8489 | +0.1049 | 39.0% | 77.0% | 0.449 | 0.641 |

* All three class-weighted models agree within **0.0010 AUC** across R and Python, and both toolchains independently select weighted logistic regression under the 0.01 CV-AUC parsimony rule.
* Cross-toolchain verification also demonstrated that while Python's `imbalanced-learn` SMOTE avoided the R `themis` refit instability, SMOTE still offered no advantage over class weighting.

### Reproducing the Python Replication

```zsh
# Create and activate isolated virtual environment (macOS requires `brew install libomp` for xgboost)
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

# Run end-to-end Python replication and R-vs-Python parity check
python python/run_replication.py
```
