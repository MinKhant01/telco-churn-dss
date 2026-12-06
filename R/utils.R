# R/utils.R
# Shared utilities for metrics, hypothesis testing, threshold tuning, and DSS simulation

suppressPackageStartupMessages({
  library(dplyr)
  library(tibble)
  library(yardstick)
  library(pROC)
  library(yaml)
  library(here)
})

load_config <- function(path = here::here("config", "params.yml")) {
  yaml::read_yaml(path)
}

ensure_dirs <- function(cfg) {
  dirs <- c(
    here::here(cfg$paths$processed_dir),
    here::here(cfg$paths$figures_dir),
    here::here(cfg$paths$tables_dir),
    here::here(cfg$paths$models_dir)
  )
  invisible(lapply(dirs, dir.create, recursive = TRUE, showWarnings = FALSE))
}

#' Evaluate binary classification predictions using both yardstick and pROC
#' Expects truth as factor with levels c("Yes", "No") where "Yes" is the churn event.
compute_binary_metrics <- function(truth, prob_yes, threshold = 0.50, auc_null = 0.50) {
  stopifnot(is.factor(truth), identical(levels(truth), c("Yes", "No")))

  pred_class <- factor(
    if_else(prob_yes >= threshold, "Yes", "No"),
    levels = c("Yes", "No")
  )

  eval_df <- tibble(
    truth = truth,
    prob_yes = prob_yes,
    pred_class = pred_class
  )

  # yardstick metrics (explicitly locking event_level = "first" -> "Yes")
  ys_auc <- yardstick::roc_auc_vec(truth, prob_yes, event_level = "first")
  ys_rec <- yardstick::recall_vec(truth, pred_class, event_level = "first")
  ys_pre <- yardstick::precision_vec(truth, pred_class, event_level = "first")
  ys_f1  <- yardstick::f_meas_vec(truth, pred_class, event_level = "first")
  ys_spc <- yardstick::specificity_vec(truth, pred_class, event_level = "first")
  ys_acc <- yardstick::accuracy_vec(truth, pred_class)

  # pROC AUC, 95% DeLong CI, and one-sided z-test against H0: AUC = 0.50
  roc_obj <- pROC::roc(
    response = truth,
    predictor = prob_yes,
    levels = c("No", "Yes"),
    direction = "<",
    quiet = TRUE
  )
  proc_auc <- as.numeric(pROC::auc(roc_obj))
  ci_vals  <- as.numeric(pROC::ci.auc(roc_obj, method = "delong"))
  auc_var  <- as.numeric(pROC::var(roc_obj, method = "delong"))
  z_stat   <- (proc_auc - auc_null) / sqrt(auc_var)
  p_val    <- stats::pnorm(z_stat, lower.tail = FALSE)

  list(
    metrics = tibble(
      threshold     = threshold,
      auc_yardstick = ys_auc,
      auc_proc      = proc_auc,
      auc_ci_lower  = ci_vals[1],
      auc_ci_upper  = ci_vals[3],
      auc_z_stat    = z_stat,
      auc_p_value   = p_val,
      recall        = ys_rec,
      precision     = ys_pre,
      f1            = ys_f1,
      specificity   = ys_spc,
      accuracy      = ys_acc
    ),
    roc_obj = roc_obj,
    eval_df = eval_df
  )
}

#' Sweep decision thresholds strictly on out-of-fold CV predictions
#' Selects threshold meeting recall_target with highest F1 (fallback: max recall then F1)
optimize_cv_threshold <- function(oof_df, cfg) {
  grid <- seq(
    cfg$thresholds$grid_min,
    cfg$thresholds$grid_max,
    by = cfg$thresholds$grid_step
  )

  sweep_tbl <- purrr::map_dfr(grid, function(th) {
    pred_cls <- factor(
      if_else(oof_df$.pred_Yes >= th, "Yes", "No"),
      levels = c("Yes", "No")
    )
    rec <- yardstick::recall_vec(oof_df$Churn, pred_cls, event_level = "first")
    pre <- yardstick::precision_vec(oof_df$Churn, pred_cls, event_level = "first")
    f1  <- yardstick::f_meas_vec(oof_df$Churn, pred_cls, event_level = "first")
    spc <- yardstick::specificity_vec(oof_df$Churn, pred_cls, event_level = "first")

    tibble(
      threshold   = th,
      recall      = rec,
      precision   = pre,
      f1          = f1,
      specificity = spc,
      youden_j    = rec + spc - 1
    )
  })

  feasible <- sweep_tbl |>
    filter(!is.na(f1), recall >= cfg$hypothesis$recall_target)

  best_row <- if (nrow(feasible) > 0) {
    feasible |> arrange(desc(f1), desc(precision)) |> slice(1)
  } else {
    sweep_tbl |> filter(!is.na(f1)) |> arrange(desc(recall), desc(f1)) |> slice(1)
  }

  list(
    selected = best_row,
    sweep = sweep_tbl
  )
}

#' Simulate retention campaign impact from held-out test predictions
simulate_retention_impact <- function(test_df, prob_yes, threshold, rates, target_reduction) {
  pred_flag <- prob_yes >= threshold
  actual_churn <- test_df$Churn == "Yes"

  n_test          <- nrow(test_df)
  n_actual_churn  <- sum(actual_churn)
  n_flagged       <- sum(pred_flag)
  n_true_pos      <- sum(pred_flag & actual_churn)
  n_false_pos     <- sum(pred_flag & !actual_churn)
  achieved_recall <- n_true_pos / n_actual_churn
  achieved_prec   <- if (n_flagged > 0) n_true_pos / n_flagged else NA_real_

  tp_monthly_rev  <- sum(test_df$MonthlyCharges[pred_flag & actual_churn])
  total_churn_rev <- sum(test_df$MonthlyCharges[actual_churn])

  purrr::map_dfr(rates, function(r) {
    saved_customers      <- n_true_pos * r
    overall_churn_red    <- achieved_recall * r
    monthly_rev_retained <- tp_monthly_rev * r
    annual_rev_retained  <- monthly_rev_retained * 12

    tibble(
      retention_success_rate   = r,
      test_customers           = n_test,
      actual_churners          = n_actual_churn,
      flagged_customers        = n_flagged,
      true_positives           = n_true_pos,
      false_positives          = n_false_pos,
      test_recall              = achieved_recall,
      test_precision           = achieved_prec,
      expected_churners_saved  = saved_customers,
      projected_churn_reduction = overall_churn_red,
      exceeds_target           = overall_churn_red >= target_reduction,
      est_monthly_rev_saved    = monthly_rev_retained,
      est_annual_rev_saved     = annual_rev_retained,
      share_churn_rev_protected = monthly_rev_retained / total_churn_rev
    )
  })
}
