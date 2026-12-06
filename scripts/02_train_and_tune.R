# scripts/02_train_and_tune.R
# Five-fold stratified CV training, hyperparameter tuning, SMOTE comparison, and CV threshold optimization

suppressPackageStartupMessages({
  library(tidyverse)
  library(tidymodels)
  library(themis)
  library(ranger)
  library(xgboost)
  library(here)
})

tidymodels::tidymodels_prefer()
source(here::here("R", "utils.R"))

cfg <- load_config()
ensure_dirs(cfg)

message("=== [02] Loading training partition ===")
train_clean <- readRDS(here::here(cfg$paths$processed_dir, "train_clean.rds"))

# Compute class imbalance weight strictly from training data (~2.77)
n_train_no  <- sum(train_clean$Churn == "No")
n_train_yes <- sum(train_clean$Churn == "Yes")
class_weight_ratio <- n_train_no / n_train_yes
message(sprintf(
  "Training class balance -> Retained: %d, Churned: %d | Weight ratio (No/Yes): %.4f",
  n_train_no, n_train_yes, class_weight_ratio
))

# Weighted training frame for glm and ranger (xgboost uses scale_pos_weight directly)
train_weighted <- train_clean |>
  mutate(
    case_wts = hardhat::importance_weights(
      if_else(Churn == "Yes", class_weight_ratio, 1.0)
    )
  )

# Identical 5-fold stratified CV splits across unweighted and weighted frames
set.seed(cfg$project$seed)
cv_folds_unweighted <- rsample::vfold_cv(
  train_clean,
  v = cfg$modeling$cv_folds,
  strata = Churn
)

set.seed(cfg$project$seed)
cv_folds_weighted <- rsample::vfold_cv(
  train_weighted,
  v = cfg$modeling$cv_folds,
  strata = Churn
)

# Recipes (fit strictly inside each CV fold)
rec_linear <- recipe(Churn ~ ., data = train_weighted) |>
  step_dummy(all_nominal_predictors(), one_hot = FALSE) |>
  step_zv(all_predictors()) |>
  step_normalize(tenure, MonthlyCharges, TotalCharges)

rec_tree_weighted <- recipe(Churn ~ ., data = train_weighted) |>
  step_dummy(all_nominal_predictors(), one_hot = TRUE) |>
  step_zv(all_predictors()) |>
  step_normalize(tenure, MonthlyCharges, TotalCharges)

rec_tree_unweighted <- recipe(Churn ~ ., data = train_clean) |>
  step_dummy(all_nominal_predictors(), one_hot = TRUE) |>
  step_zv(all_predictors()) |>
  step_normalize(tenure, MonthlyCharges, TotalCharges)

rec_tree_smote <- rec_tree_unweighted |>
  themis::step_smote(Churn, skip = TRUE, seed = cfg$project$seed)

# Shared metric set (event_level = "first" -> "Yes")
cv_metrics <- yardstick::metric_set(
  yardstick::roc_auc,
  yardstick::pr_auc,
  yardstick::recall,
  yardstick::precision,
  yardstick::f_meas
)

ctrl_resamples <- tune::control_resamples(save_pred = TRUE)
ctrl_grid      <- tune::control_grid(save_pred = TRUE)

# -------------------------------------------------------------------------
# 1. Baseline: Weighted Logistic Regression (glm)
# -------------------------------------------------------------------------
message("--- Tuning/Evaluating Model 1: Logistic Regression (Class-Weighted) ---")
lr_spec <- parsnip::logistic_reg() |>
  parsnip::set_engine("glm") |>
  parsnip::set_mode("classification")

lr_wf <- workflows::workflow() |>
  workflows::add_recipe(rec_linear) |>
  workflows::add_model(lr_spec) |>
  workflows::add_case_weights(case_wts)

# Note: non-integer importance weights in binomial glm emit an expected harmless warning
lr_res <- suppressWarnings(
  tune::fit_resamples(
    lr_wf,
    resamples = cv_folds_weighted,
    metrics = cv_metrics,
    control = ctrl_resamples
  )
)

# -------------------------------------------------------------------------
# 2. Random Forest (ranger, Class-Weighted)
# -------------------------------------------------------------------------
message("--- Tuning Model 2: Random Forest (ranger, Class-Weighted) ---")
rf_spec <- parsnip::rand_forest(
  mtry  = tune(),
  min_n = tune(),
  trees = !!cfg$modeling$rf_trees
) |>
  parsnip::set_engine(
    "ranger",
    importance = "impurity",
    seed = !!cfg$project$seed
  ) |>
  parsnip::set_mode("classification")

rf_wf <- workflows::workflow() |>
  workflows::add_recipe(rec_tree_weighted) |>
  workflows::add_model(rf_spec) |>
  workflows::add_case_weights(case_wts)

# Finalize mtry upper bound against the baked training predictors
baked_x_rf <- prep(rec_tree_weighted, training = train_weighted) |>
  bake(new_data = NULL) |>
  select(-Churn, -case_wts)

rf_params <- hardhat::extract_parameter_set_dials(rf_wf) |>
  dials::finalize(baked_x_rf)

set.seed(cfg$project$seed)
rf_grid <- dials::grid_space_filling(rf_params, size = cfg$modeling$rf_grid_size)

set.seed(cfg$project$seed)
rf_res <- tune::tune_grid(
  rf_wf,
  resamples = cv_folds_weighted,
  grid = rf_grid,
  metrics = cv_metrics,
  control = ctrl_grid
)

rf_best <- tune::select_best(rf_res, metric = "roc_auc")
rf_final_wf <- tune::finalize_workflow(rf_wf, rf_best)

# -------------------------------------------------------------------------
# 3. Gradient Boosting (xgboost with scale_pos_weight)
# -------------------------------------------------------------------------
message("--- Tuning Model 3: Gradient Boosting (xgboost, scale_pos_weight) ---")
xgb_spec <- parsnip::boost_tree(
  trees          = tune(),
  tree_depth     = tune(),
  learn_rate     = tune(),
  min_n          = tune(),
  loss_reduction = tune()
) |>
  parsnip::set_engine(
    "xgboost",
    scale_pos_weight = !!class_weight_ratio,
    event_level      = "first"
  ) |>
  parsnip::set_mode("classification")

xgb_wf <- workflows::workflow() |>
  workflows::add_recipe(rec_tree_unweighted) |>
  workflows::add_model(xgb_spec)

xgb_params <- hardhat::extract_parameter_set_dials(xgb_wf)

set.seed(cfg$project$seed)
xgb_grid <- dials::grid_space_filling(xgb_params, size = cfg$modeling$xgb_grid_size)

set.seed(cfg$project$seed)
xgb_res <- tune::tune_grid(
  xgb_wf,
  resamples = cv_folds_unweighted,
  grid = xgb_grid,
  metrics = cv_metrics,
  control = ctrl_grid
)

xgb_best <- tune::select_best(xgb_res, metric = "roc_auc")
xgb_final_wf <- tune::finalize_workflow(xgb_wf, xgb_best)

# -------------------------------------------------------------------------
# 4. Leak-Free CV Threshold Selection (Out-of-Fold Predictions Only)
# -------------------------------------------------------------------------
message("--- Optimizing Decision Thresholds on Out-of-Fold CV Predictions ---")

get_oof_best <- function(res_obj, best_tbl = NULL) {
  if (is.null(best_tbl)) {
    tune::collect_predictions(res_obj)
  } else {
    tune::collect_predictions(res_obj, parameters = best_tbl)
  }
}

oof_list <- list(
  logistic_weighted = get_oof_best(lr_res),
  rf_weighted       = get_oof_best(rf_res, rf_best),
  xgb_weighted      = get_oof_best(xgb_res, xgb_best)
)

threshold_results <- purrr::imap(oof_list, function(oof_df, model_name) {
  opt <- optimize_cv_threshold(oof_df, cfg)
  auc_val <- yardstick::roc_auc_vec(oof_df$Churn, oof_df$.pred_Yes, event_level = "first")
  list(
    model = model_name,
    cv_auc = auc_val,
    selected = opt$selected |> mutate(model = model_name, cv_auc = auc_val, .before = 1),
    sweep = opt$sweep |> mutate(model = model_name, .before = 1)
  )
})

cv_summary_tbl <- purrr::map_dfr(threshold_results, "selected")
cv_sweep_tbl   <- purrr::map_dfr(threshold_results, "sweep")

# -------------------------------------------------------------------------
# 5. Conditional / Benchmark SMOTE Evaluation (Training Folds Only)
# -------------------------------------------------------------------------
need_smote <- max(cv_summary_tbl$recall) < cfg$hypothesis$recall_target ||
  isTRUE(cfg$modeling$always_benchmark_smote)

xgb_smote_bundle <- NULL
if (need_smote) {
  message("--- Running SMOTE Benchmark on XGBoost (Unweighted + themis::step_smote) ---")
  xgb_smote_spec <- parsnip::boost_tree(
    trees          = tune(),
    tree_depth     = tune(),
    learn_rate     = tune(),
    min_n          = tune(),
    loss_reduction = tune()
  ) |>
    parsnip::set_engine("xgboost", event_level = "first") |>
    parsnip::set_mode("classification")

  xgb_smote_wf <- workflows::workflow() |>
    workflows::add_recipe(rec_tree_smote) |>
    workflows::add_model(xgb_smote_spec)

  set.seed(cfg$project$seed)
  xgb_smote_res <- tune::tune_grid(
    xgb_smote_wf,
    resamples = cv_folds_unweighted,
    grid = xgb_grid,
    metrics = cv_metrics,
    control = ctrl_grid
  )

  xgb_smote_best <- tune::select_best(xgb_smote_res, metric = "roc_auc")
  xgb_smote_final_wf <- tune::finalize_workflow(xgb_smote_wf, xgb_smote_best)

  oof_smote <- get_oof_best(xgb_smote_res, xgb_smote_best)
  opt_smote <- optimize_cv_threshold(oof_smote, cfg)
  auc_smote <- yardstick::roc_auc_vec(oof_smote$Churn, oof_smote$.pred_Yes, event_level = "first")

  smote_row <- opt_smote$selected |>
    mutate(model = "xgb_smote", cv_auc = auc_smote, .before = 1)

  cv_summary_tbl <- bind_rows(cv_summary_tbl, smote_row)
  cv_sweep_tbl   <- bind_rows(
    cv_sweep_tbl,
    opt_smote$sweep |> mutate(model = "xgb_smote", .before = 1)
  )

  xgb_smote_bundle <- list(
    workflow = xgb_smote_final_wf,
    best_params = xgb_smote_best,
    threshold = opt_smote$selected$threshold
  )
}

# Save CV results and finalized candidate workflows
print(cv_summary_tbl)
readr::write_csv(cv_summary_tbl, here::here(cfg$paths$tables_dir, "02_cv_model_comparison.csv"))
readr::write_csv(cv_sweep_tbl,   here::here(cfg$paths$tables_dir, "02_cv_threshold_sweep.csv"))

tuning_artifacts <- list(
  class_weight_ratio = class_weight_ratio,
  train_weighted = train_weighted,
  candidates = list(
    logistic_weighted = list(
      workflow    = lr_wf,
      uses_wts    = TRUE,
      best_params = tibble(),
      threshold   = threshold_results$logistic_weighted$selected$threshold,
      cv_auc      = threshold_results$logistic_weighted$cv_auc
    ),
    rf_weighted = list(
      workflow    = rf_final_wf,
      uses_wts    = TRUE,
      best_params = rf_best,
      threshold   = threshold_results$rf_weighted$selected$threshold,
      cv_auc      = threshold_results$rf_weighted$cv_auc
    ),
    xgb_weighted = list(
      workflow    = xgb_final_wf,
      uses_wts    = FALSE,
      best_params = xgb_best,
      threshold   = threshold_results$xgb_weighted$selected$threshold,
      cv_auc      = threshold_results$xgb_weighted$cv_auc
    )
  ),
  xgb_smote = xgb_smote_bundle,
  cv_summary = cv_summary_tbl
)

saveRDS(tuning_artifacts, here::here(cfg$paths$models_dir, "02_tuning_artifacts.rds"))
message("=== [02] CV training, tuning, and threshold optimization complete ===")
