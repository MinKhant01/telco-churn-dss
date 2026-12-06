# scripts/03_evaluate_and_simulate.R
# Single held-out test evaluation, DeLong hypothesis test, feature importance, business simulation, & artifact export

suppressPackageStartupMessages({
  library(tidyverse)
  library(tidymodels)
  library(themis)
  library(pROC)
  library(broom)
  library(ranger)
  library(xgboost)
  library(scales)
  library(here)
})

tidymodels::tidymodels_prefer()
source(here::here("R", "utils.R"))

cfg <- load_config()
ensure_dirs(cfg)

message("=== [03] Loading untouched test partition & tuning artifacts ===")
train_clean <- readRDS(here::here(cfg$paths$processed_dir, "train_clean.rds"))
test_clean  <- readRDS(here::here(cfg$paths$processed_dir, "test_clean.rds"))
artifacts   <- readRDS(here::here(cfg$paths$models_dir, "02_tuning_artifacts.rds"))

# Include SMOTE candidate in final comparison if benchmarked
candidates <- artifacts$candidates
if (!is.null(artifacts$xgb_smote)) {
  candidates$xgb_smote <- list(
    workflow    = artifacts$xgb_smote$workflow,
    uses_wts    = FALSE,
    best_params = artifacts$xgb_smote$best_params,
    threshold   = artifacts$xgb_smote$threshold,
    cv_auc      = artifacts$cv_summary |> filter(model == "xgb_smote") |> pull(cv_auc)
  )
}

# 1. Fit finalized workflows once on full training set and evaluate once on test set
fitted_models <- list()
test_metrics_list <- list()
roc_objects <- list()
test_preds_store <- list()

for (m_name in names(candidates)) {
  message(sprintf("--- Fitting & evaluating %s on held-out test set ---", m_name))
  cand <- candidates[[m_name]]
  fit_data <- if (isTRUE(cand$uses_wts)) artifacts$train_weighted else train_clean

  set.seed(cfg$project$seed)
  fit_obj <- suppressWarnings(parsnip::fit(cand$workflow, data = fit_data))
  fitted_models[[m_name]] <- fit_obj

  prob_tbl <- predict(fit_obj, new_data = test_clean, type = "prob")
  test_preds_store[[m_name]] <- prob_tbl$.pred_Yes

  # Evaluate at both default 0.50 and CV-selected threshold
  eval_default <- compute_binary_metrics(
    truth = test_clean$Churn,
    prob_yes = prob_tbl$.pred_Yes,
    threshold = 0.50,
    auc_null = cfg$hypothesis$auc_null
  )

  eval_tuned <- compute_binary_metrics(
    truth = test_clean$Churn,
    prob_yes = prob_tbl$.pred_Yes,
    threshold = cand$threshold,
    auc_null = cfg$hypothesis$auc_null
  )

  roc_objects[[m_name]] <- eval_tuned$roc_obj

  test_metrics_list[[m_name]] <- bind_rows(
    eval_default$metrics |> mutate(model = m_name, threshold_type = "default_0.50", .before = 1),
    eval_tuned$metrics   |> mutate(model = m_name, threshold_type = "cv_tuned",     .before = 1)
  )
}

test_metrics_tbl <- bind_rows(test_metrics_list) |>
  mutate(
    meets_auc_target    = auc_yardstick >= cfg$hypothesis$auc_target,
    meets_recall_target = recall >= cfg$hypothesis$recall_target
  )

print(test_metrics_tbl |> select(model, threshold_type, threshold, auc_yardstick, auc_proc, recall, precision, f1, auc_p_value))
readr::write_csv(test_metrics_tbl, here::here(cfg$paths$tables_dir, "03_test_evaluation_metrics.csv"))

# 2. Champion selection (CV AUC + parsimony rule favoring logistic regression if gain < margin)
cv_tbl <- artifacts$cv_summary
lr_cv_auc <- cv_tbl |> filter(model == "logistic_weighted") |> pull(cv_auc)
top_cv_row <- cv_tbl |> arrange(desc(cv_auc)) |> slice(1)

if (top_cv_row$model != "logistic_weighted" &&
    (top_cv_row$cv_auc - lr_cv_auc) < cfg$modeling$parsimony_auc_margin) {
  champion_name <- "logistic_weighted"
  selection_note <- sprintf(
    "Parsimony rule triggered: top model (%s, CV AUC = %.4f) did not exceed logistic regression (CV AUC = %.4f) by >= %.2f.",
    top_cv_row$model, top_cv_row$cv_auc, lr_cv_auc, cfg$modeling$parsimony_auc_margin
  )
} else {
  champion_name <- top_cv_row$model
  selection_note <- sprintf(
    "Selected %s based on highest 5-fold CV AUC (%.4f).",
    champion_name, top_cv_row$cv_auc
  )
}
message("Champion DSS Model -> ", champion_name, " | ", selection_note)

champion_fit <- fitted_models[[champion_name]]
champion_threshold <- candidates[[champion_name]]$threshold
champion_probs <- test_preds_store[[champion_name]]

# 3. ROC Curves Comparison Plot
roc_plot_df <- purrr::imap_dfr(roc_objects, function(r_obj, m_name) {
  tibble(
    model = sprintf("%s (AUC = %.3f)", m_name, as.numeric(pROC::auc(r_obj))),
    fpr = 1 - r_obj$specificities,
    tpr = r_obj$sensitivities
  )
})

p_roc <- ggplot(roc_plot_df, aes(x = fpr, y = tpr, color = model)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "grey50") +
  geom_line(linewidth = 1.05) +
  coord_equal() +
  labs(
    title = "Held-Out Test Set ROC Curves Across Candidate Models",
    subtitle = sprintf("Stratified 20%% Test Set (n = %d); dashed line = H0 (AUC = 0.50)", nrow(test_clean)),
    x = "False Positive Rate (1 - Specificity)",
    y = "True Positive Rate (Recall / Sensitivity)",
    color = "Model"
  ) +
  theme_minimal(base_size = 12) +
  theme(
    legend.position = "bottom",
    legend.direction = "vertical",
    plot.title = element_text(face = "bold")
  )

ggsave(
  here::here(cfg$paths$figures_dir, "02_roc_curves.png"),
  p_roc, width = 7.5, height = 7.0, dpi = 300, bg = "white"
)

# 4. Native Variable Importance (XGBoost Gain, Ranger Impurity, & Logistic Odds Ratios)
extract_native_importance <- function(fit_obj, model_name) {
  eng <- workflows::extract_fit_engine(fit_obj)
  if (grepl("^xgb", model_name)) {
    imp <- xgboost::xgb.importance(model = eng)
    tibble(feature = imp$Feature, importance = imp$Gain, metric = "Gain")
  } else if (grepl("^rf", model_name)) {
    imp <- ranger::importance(eng)
    tibble(feature = names(imp), importance = as.numeric(imp), metric = "Impurity")
  } else {
    # stats::glm() models the 2nd factor level ("No" = Retained); negate to report Churn ("Yes") odds
    broom::tidy(eng) |>
      filter(term != "(Intercept)") |>
      mutate(
        estimate   = -estimate,
        odds_ratio = exp(estimate),
        direction  = if_else(estimate > 0, "Increases Churn", "Reduces Churn"),
        importance = abs(statistic)
      ) |>
      select(feature = term, estimate, odds_ratio, direction, p.value, importance) |>
      mutate(metric = "|z-statistic|")
  }
}

champ_imp <- extract_native_importance(champion_fit, champion_name) |>
  arrange(desc(importance))

readr::write_csv(champ_imp, here::here(cfg$paths$tables_dir, "03_champion_feature_importance.csv"))

# Also save Logistic Regression odds ratios for executive transparency
lr_odds <- extract_native_importance(fitted_models$logistic_weighted, "logistic_weighted") |>
  arrange(desc(importance))
readr::write_csv(lr_odds, here::here(cfg$paths$tables_dir, "03_logistic_odds_ratios.csv"))

p_vip <- champ_imp |>
  slice_head(n = 15) |>
  ggplot(aes(x = reorder(feature, importance), y = importance)) +
  geom_col(fill = "#0072B2", width = 0.72) +
  coord_flip() +
  labs(
    title = sprintf("Top 15 Churn Risk Drivers — %s", champion_name),
    subtitle = sprintf("Native importance metric: %s", champ_imp$metric[1]),
    x = NULL,
    y = champ_imp$metric[1]
  ) +
  theme_minimal(base_size = 12) +
  theme(plot.title = element_text(face = "bold"))

ggsave(
  here::here(cfg$paths$figures_dir, "03_feature_importance.png"),
  p_vip, width = 8.5, height = 5.5, dpi = 300, bg = "white"
)

# 5. Confusion Matrix Plot for Champion Model at CV-Tuned Threshold
champ_pred_cls <- factor(
  if_else(champion_probs >= champion_threshold, "Yes", "No"),
  levels = c("Yes", "No")
)

cm_df <- yardstick::conf_mat(
  tibble(truth = test_clean$Churn, estimate = champ_pred_cls),
  truth = truth,
  estimate = estimate
)$table |>
  as_tibble()

p_cm <- ggplot(cm_df, aes(x = Truth, y = Prediction, fill = n)) +
  geom_tile(color = "white", linewidth = 1.2) +
  geom_text(aes(label = scales::comma(n)), size = 6, fontface = "bold", color = "white") +
  scale_fill_gradient(low = "#56B4E9", high = "#004C7F") +
  labs(
    title = sprintf("Confusion Matrix — %s (CV Threshold = %.2f)", champion_name, champion_threshold),
    subtitle = sprintf("Held-out test set (n = %d)", nrow(test_clean)),
    x = "Actual Churn",
    y = "Predicted Churn"
  ) +
  theme_minimal(base_size = 12) +
  theme(legend.position = "none", plot.title = element_text(face = "bold"))

ggsave(
  here::here(cfg$paths$figures_dir, "04_confusion_matrix.png"),
  p_cm, width = 6.2, height = 5.2, dpi = 300, bg = "white"
)

# 6. Business Value / Retention Campaign Simulation
sim_tbl <- simulate_retention_impact(
  test_df          = test_clean,
  prob_yes         = champion_probs,
  threshold        = champion_threshold,
  rates            = cfg$simulation$sensitivity_rates,
  target_reduction = cfg$simulation$churn_reduction_target
)

print(sim_tbl |> select(retention_success_rate, test_recall, projected_churn_reduction, exceeds_target, est_monthly_rev_saved, est_annual_rev_saved))
readr::write_csv(sim_tbl, here::here(cfg$paths$tables_dir, "04_business_simulation.csv"))

p_sim <- ggplot(sim_tbl, aes(x = retention_success_rate, y = projected_churn_reduction)) +
  geom_hline(yintercept = cfg$simulation$churn_reduction_target, linetype = "dashed", color = "#D55E00", linewidth = 0.9) +
  geom_line(color = "#0072B2", linewidth = 1.2) +
  geom_point(size = 3.2, color = "#0072B2") +
  scale_x_continuous(labels = scales::percent_format(accuracy = 1)) +
  scale_y_continuous(labels = scales::percent_format(accuracy = 1)) +
  annotate(
    "text",
    x = min(sim_tbl$retention_success_rate) + 0.01,
    y = cfg$simulation$churn_reduction_target + 0.008,
    label = "DSS Target: 15% Overall Churn Reduction",
    hjust = 0, color = "#D55E00", fontface = "bold", size = 3.8
  ) +
  labs(
    title = "Simulated Overall Churn Reduction Across Retention Success Rates",
    subtitle = sprintf("Modeled estimate using %s held-out test recall (%.1f%%)", champion_name, sim_tbl$test_recall[1] * 100),
    x = "Assumed Retention Campaign Success Rate",
    y = "Projected Overall Churn Reduction"
  ) +
  theme_minimal(base_size = 12) +
  theme(plot.title = element_text(face = "bold"))

ggsave(
  here::here(cfg$paths$figures_dir, "05_retention_simulation.png"),
  p_sim, width = 8.0, height = 5.0, dpi = 300, bg = "white"
)

# 7. Export Self-Contained Deployment Artifacts for Shiny DSS
saveRDS(champion_fit, here::here(cfg$paths$models_dir, "champion_workflow.rds"))
saveRDS(
  list(
    champion_name      = champion_name,
    selection_note     = selection_note,
    decision_threshold = champion_threshold,
    test_metrics       = test_metrics_tbl |> filter(model == champion_name, threshold_type == "cv_tuned"),
    feature_levels     = lapply(train_clean |> select(-Churn), function(x) if (is.factor(x)) levels(x) else range(x))
  ),
  here::here(cfg$paths$models_dir, "dss_metadata.rds")
)

message("=== [03] Evaluation, simulation, and DSS artifact export complete ===")
