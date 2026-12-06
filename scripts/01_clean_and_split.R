# scripts/01_clean_and_split.R
# Data audit, deterministic cleaning, outlier visualization, and canonical 80/20 split

suppressPackageStartupMessages({
  library(tidyverse)
  library(rsample)
  library(here)
  library(scales)
})

source(here::here("R", "utils.R"))

cfg <- load_config()
ensure_dirs(cfg)

message("=== [01] Loading raw dataset ===")
raw_df <- readr::read_csv(
  here::here(cfg$paths$raw_data),
  col_types = cols(
    TotalCharges = col_character(),
    .default = col_guess()
  ),
  trim_ws = FALSE,
  show_col_types = FALSE
)

# 1. Verify customerID uniqueness
n_rows <- nrow(raw_df)
n_unique_ids <- n_distinct(raw_df$customerID)
stopifnot(n_unique_ids == n_rows)
message(sprintf("Verified customerID uniqueness: %d unique IDs across %d rows.", n_unique_ids, n_rows))

# 2. Verify TotalCharges blank rows correspond strictly to tenure == 0
blank_tc_idx <- is.na(raw_df$TotalCharges) | trimws(raw_df$TotalCharges) == ""
n_blank_tc <- sum(blank_tc_idx)
blank_tenures <- unique(raw_df$tenure[blank_tc_idx])
stopifnot(n_blank_tc == 11L, length(blank_tenures) == 1L, blank_tenures == 0L)
message(sprintf("Verified all %d blank TotalCharges entries have tenure == 0.", n_blank_tc))

# 3. Clean fields per project specification
clean_with_id <- raw_df |>
  mutate(
    TotalCharges = if_else(blank_tc_idx, 0, as.numeric(trimws(TotalCharges))),
    SeniorCitizen = factor(if_else(SeniorCitizen == 1, "Yes", "No"), levels = c("No", "Yes")),
    MultipleLines = if_else(MultipleLines == "No phone service", "No", MultipleLines),
    across(
      c(OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies),
      ~ if_else(.x == "No internet service", "No", .x)
    ),
    Churn = factor(Churn, levels = c("Yes", "No"))
  ) |>
  mutate(
    across(where(is.character) & !matches("^customerID$"), as.factor)
  )

stopifnot(sum(is.na(clean_with_id)) == 0L)

# 4. Outlier review (retained as valid customer values) + audit table
numeric_vars <- c("tenure", "MonthlyCharges", "TotalCharges")

outlier_audit <- purrr::map_dfr(numeric_vars, function(v) {
  x <- clean_with_id[[v]]
  q1 <- quantile(x, 0.25)
  q3 <- quantile(x, 0.75)
  iqr <- q3 - q1
  lower <- q1 - 1.5 * iqr
  upper <- q3 + 1.5 * iqr
  tibble(
    variable = v,
    n = length(x),
    mean = mean(x),
    sd = sd(x),
    median = median(x),
    q1 = as.numeric(q1),
    q3 = as.numeric(q3),
    min = min(x),
    max = max(x),
    n_iqr_outliers = sum(x < lower | x > upper)
  )
})

readr::write_csv(
  outlier_audit,
  here::here(cfg$paths$tables_dir, "01_data_audit.csv")
)

p_outliers <- clean_with_id |>
  select(Churn, all_of(numeric_vars)) |>
  pivot_longer(cols = all_of(numeric_vars), names_to = "feature", values_to = "value") |>
  mutate(feature = factor(feature, levels = numeric_vars)) |>
  ggplot(aes(x = Churn, y = value, fill = Churn)) +
  geom_boxplot(alpha = 0.80, outlier.alpha = 0.45, width = 0.55) +
  facet_wrap(~ feature, scales = "free_y", ncol = 3) +
  scale_fill_manual(values = c("Yes" = "#D55E00", "No" = "#0072B2")) +
  labs(
    title = "Distribution and Outlier Review of Continuous Customer Features",
    subtitle = "IBM Telco Customer Churn (n = 7,043); all observed values retained as valid billing/tenure records",
    x = "Churn Status",
    y = "Observed Value",
    fill = "Churn"
  ) +
  theme_minimal(base_size = 12) +
  theme(
    legend.position = "bottom",
    strip.text = element_text(face = "bold"),
    plot.title = element_text(face = "bold")
  )

ggsave(
  filename = here::here(cfg$paths$figures_dir, "01_outlier_boxplots.png"),
  plot = p_outliers,
  width = 10,
  height = 4.5,
  dpi = 300,
  bg = "white"
)

# 5. Stratified 80/20 train-test split BEFORE any scaling or resampling
set.seed(cfg$project$seed)
data_split <- rsample::initial_split(
  clean_with_id,
  prop = cfg$split$train_prop,
  strata = all_of(cfg$split$strata)
)

train_with_id <- rsample::training(data_split)
test_with_id  <- rsample::testing(data_split)

# Save shared split manifest for exact R <-> Python parity
split_manifest <- bind_rows(
  tibble(customerID = train_with_id$customerID, split = "train"),
  tibble(customerID = test_with_id$customerID,  split = "test")
)

readr::write_csv(split_manifest, here::here(cfg$paths$processed_dir, "split_manifest.csv"))

# Drop customerID from modeling frames
train_clean <- train_with_id |> select(-customerID)
test_clean  <- test_with_id  |> select(-customerID)

saveRDS(train_clean, here::here(cfg$paths$processed_dir, "train_clean.rds"))
saveRDS(test_clean,  here::here(cfg$paths$processed_dir, "test_clean.rds"))

# Export Python-ready CSVs (with binary 1/0 Churn target)
train_clean |>
  mutate(Churn = if_else(Churn == "Yes", 1L, 0L)) |>
  readr::write_csv(here::here(cfg$paths$processed_dir, "train_clean.csv"))

test_clean |>
  mutate(Churn = if_else(Churn == "Yes", 1L, 0L)) |>
  readr::write_csv(here::here(cfg$paths$processed_dir, "test_clean.csv"))

# Log split verification
split_summary <- tibble(
  partition = c("Full", "Train (80%)", "Test (20%)"),
  n = c(nrow(clean_with_id), nrow(train_clean), nrow(test_clean)),
  n_churn = c(sum(clean_with_id$Churn == "Yes"), sum(train_clean$Churn == "Yes"), sum(test_clean$Churn == "Yes")),
  churn_rate = n_churn / n
)
print(split_summary)
readr::write_csv(split_summary, here::here(cfg$paths$tables_dir, "01_split_summary.csv"))

message("=== [01] Cleaning and stratified split complete ===")
