# app/app.R
# Interactive Decision Support System (DSS) for Telecom Customer Churn

suppressPackageStartupMessages({
  library(shiny)
  library(bslib)
  library(tidyverse)
  library(tidymodels)
  library(scales)
})

# Resolve repo paths whether launched from project root or inside app/
resolve_path <- function(rel_path) {
  candidates <- c(rel_path, file.path("..", rel_path))
  found <- candidates[file.exists(candidates)][1]
  if (is.na(found)) return(NULL)
  found
}

model_path <- resolve_path(file.path("outputs", "models", "champion_workflow.rds"))
meta_path  <- resolve_path(file.path("outputs", "models", "dss_metadata.rds"))
if (is.null(model_path) || is.null(meta_path)) {
  stop("Missing DSS model artifacts in outputs/models/. Run Rscript scripts/run_all.R first.")
}

champion_fit <- readRDS(model_path)
dss_meta     <- readRDS(meta_path)
default_th   <- dss_meta$decision_threshold

# Optional tables for Model Card & one-click demo
imp_path  <- resolve_path(file.path("outputs", "tables", "03_champion_feature_importance.csv"))
test_path <- resolve_path(file.path("data", "processed", "test_clean.csv"))
imp_tbl   <- if (!is.null(imp_path)) readr::read_csv(imp_path, show_col_types = FALSE) else NULL

clean_telco_batch <- function(df, feature_levels) {
  blank_tc <- is.na(df$TotalCharges) | trimws(as.character(df$TotalCharges)) == ""
  clean <- df |>
    mutate(
      TotalCharges  = if_else(blank_tc, 0, suppressWarnings(as.numeric(trimws(as.character(TotalCharges))))),
      SeniorCitizen = factor(
        if_else(as.character(SeniorCitizen) %in% c("1", "Yes"), "Yes", "No"),
        levels = feature_levels$SeniorCitizen
      ),
      MultipleLines = if_else(as.character(MultipleLines) == "No phone service", "No", as.character(MultipleLines)),
      across(
        any_of(c("OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies")),
        ~ if_else(as.character(.x) == "No internet service", "No", as.character(.x))
      )
    )

  for (col in names(feature_levels)) {
    if (is.character(feature_levels[[col]]) && col %in% names(clean)) {
      clean[[col]] <- factor(as.character(clean[[col]]), levels = feature_levels[[col]])
    }
  }
  clean
}

ui <- page_navbar(
  title = "Telco Churn Decision Support System",
  theme = bs_theme(version = 5, bootswatch = "flatly", primary = "#0072B2"),

  # -------------------------------------------------------------------------
  # Tab 1: Single Customer Scoring
  # -------------------------------------------------------------------------
  nav_panel(
    "Single Customer Scoring",
    layout_sidebar(
      sidebar = sidebar(
        width = 340,
        title = "Customer Profile",
        selectInput("Contract", "Contract Type", c("Month-to-month", "One year", "Two year")),
        sliderInput("tenure", "Tenure (Months)", min = 0, max = 72, value = 6, step = 1),
        numericInput("MonthlyCharges", "Monthly Charges ($)", value = 79.50, min = 18, max = 120, step = 0.5),
        selectInput("InternetService", "Internet Service", c("Fiber optic", "DSL", "No")),
        selectInput(
          "PaymentMethod", "Payment Method",
          c("Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)")
        ),
        selectInput("PaperlessBilling", "Paperless Billing", c("Yes", "No")),
        selectInput("SeniorCitizen", "Senior Citizen", c("No", "Yes")),
        accordion(
          open = FALSE,
          accordion_panel(
            "Additional Account & Add-On Services",
            selectInput("gender", "Gender", c("Female", "Male")),
            selectInput("Partner", "Partner", c("No", "Yes")),
            selectInput("Dependents", "Dependents", c("No", "Yes")),
            selectInput("PhoneService", "Phone Service", c("Yes", "No")),
            selectInput("MultipleLines", "Multiple Lines", c("No", "Yes")),
            selectInput("OnlineSecurity", "Online Security", c("No", "Yes")),
            selectInput("OnlineBackup", "Online Backup", c("No", "Yes")),
            selectInput("DeviceProtection", "Device Protection", c("No", "Yes")),
            selectInput("TechSupport", "Tech Support", c("No", "Yes")),
            selectInput("StreamingTV", "Streaming TV", c("No", "Yes")),
            selectInput("StreamingMovies", "Streaming Movies", c("No", "Yes"))
          )
        ),
        sliderInput(
          "threshold", "DSS Alert Threshold",
          min = 0.20, max = 0.80, value = default_th, step = 0.01
        )
      ),
      layout_column_wrap(
        width = 1 / 3,
        uiOutput("risk_prob_box"),
        uiOutput("risk_action_box"),
        value_box(
          title = "Champion Benchmark (Test)",
          value = sprintf("AUC %.3f", dss_meta$test_metrics$auc_yardstick[1]),
          p(sprintf("Recall: %.1f%% @ %.2f", dss_meta$test_metrics$recall[1] * 100, default_th)),
          theme = "secondary"
        )
      ),
      card(
        card_header("Recommended Retention Playbook & Account Summary"),
        uiOutput("recommendation_text"),
        tableOutput("profile_summary")
      )
    )
  ),

  # -------------------------------------------------------------------------
  # Tab 2: Batch Scoring & ROI Simulator
  # -------------------------------------------------------------------------
  nav_panel(
    "Batch Scoring & ROI Simulator",
    layout_sidebar(
      sidebar = sidebar(
        width = 330,
        actionButton("load_demo", "Load Held-Out Test Cohort (n = 1,409)", class = "btn-outline-primary w-100 mb-3"),
        fileInput("batch_csv", "Or Upload Custom CSV (Telco Schema)", accept = ".csv"),
        sliderInput("batch_th", "Flagging Threshold", min = 0.20, max = 0.80, value = default_th, step = 0.01),
        sliderInput("save_rate", "Assumed Retention Success Rate", min = 0.10, max = 0.50, value = 0.25, step = 0.01),
        numericInput("offer_cost", "Offer Cost per Flagged Account ($)", value = 25, min = 0, step = 5),
        downloadButton("download_scored", "Download Ranked Risk CSV", class = "btn-primary w-100")
      ),
      layout_column_wrap(
        width = 1 / 3,
        uiOutput("batch_flagged_box"),
        uiOutput("batch_rev_box"),
        uiOutput("batch_roi_box")
      ),
      card(
        card_header("Top 20 Highest-Risk Accounts"),
        uiOutput("batch_status_note"),
        tableOutput("batch_preview")
      )
    )
  ),

  # -------------------------------------------------------------------------
  # Tab 3: Model Card & Key Drivers
  # -------------------------------------------------------------------------
  nav_panel(
    "Model Card & Drivers",
    layout_column_wrap(
      width = 1 / 2,
      card(
        card_header("Champion Model Governance"),
        p(strong("Selected Model: "), dss_meta$champion_name),
        p(strong("Selection Rationale: "), dss_meta$selection_note),
        p(strong("CV-Tuned Operating Threshold: "), sprintf("%.2f", default_th)),
        p(strong("Scope Caveat: "), "Trained on the fictional IBM Telco Customer Churn benchmark (n = 7,043). Treat retention and revenue projections as modeled proof-of-concept estimates rather than measured campaign outcomes.")
      ),
      card(
        card_header("Top 10 Statistical Drivers of Churn (Odds Ratios)"),
        tableOutput("drivers_table")
      )
    )
  )
)

server <- function(input, output, session) {

  # --- Tab 1: Single Customer ---
  single_profile <- reactive({
    total_ch <- if (input$tenure == 0) 0 else round(input$tenure * input$MonthlyCharges, 2)
    no_net   <- input$InternetService == "No"
    no_phone <- input$PhoneService == "No"

    tibble(
      gender           = factor(input$gender, levels = dss_meta$feature_levels$gender),
      SeniorCitizen    = factor(input$SeniorCitizen, levels = dss_meta$feature_levels$SeniorCitizen),
      Partner          = factor(input$Partner, levels = dss_meta$feature_levels$Partner),
      Dependents       = factor(input$Dependents, levels = dss_meta$feature_levels$Dependents),
      tenure           = as.integer(input$tenure),
      PhoneService     = factor(input$PhoneService, levels = dss_meta$feature_levels$PhoneService),
      MultipleLines    = factor(if (no_phone) "No" else input$MultipleLines, levels = dss_meta$feature_levels$MultipleLines),
      InternetService  = factor(input$InternetService, levels = dss_meta$feature_levels$InternetService),
      OnlineSecurity   = factor(if (no_net) "No" else input$OnlineSecurity, levels = dss_meta$feature_levels$OnlineSecurity),
      OnlineBackup     = factor(if (no_net) "No" else input$OnlineBackup, levels = dss_meta$feature_levels$OnlineBackup),
      DeviceProtection = factor(if (no_net) "No" else input$DeviceProtection, levels = dss_meta$feature_levels$DeviceProtection),
      TechSupport      = factor(if (no_net) "No" else input$TechSupport, levels = dss_meta$feature_levels$TechSupport),
      StreamingTV      = factor(if (no_net) "No" else input$StreamingTV, levels = dss_meta$feature_levels$StreamingTV),
      StreamingMovies  = factor(if (no_net) "No" else input$StreamingMovies, levels = dss_meta$feature_levels$StreamingMovies),
      Contract         = factor(input$Contract, levels = dss_meta$feature_levels$Contract),
      PaperlessBilling = factor(input$PaperlessBilling, levels = dss_meta$feature_levels$PaperlessBilling),
      PaymentMethod    = factor(input$PaymentMethod, levels = dss_meta$feature_levels$PaymentMethod),
      MonthlyCharges   = as.numeric(input$MonthlyCharges),
      TotalCharges     = as.numeric(total_ch)
    )
  })

  single_prob <- reactive({
    predict(champion_fit, new_data = single_profile(), type = "prob")$.pred_Yes[1]
  })

  output$risk_prob_box <- renderUI({
    p_val <- single_prob()
    theme_col <- if (p_val >= input$threshold) "danger" else if (p_val >= input$threshold - 0.15) "warning" else "success"
    value_box(
      title = "Predicted Churn Probability",
      value = percent(p_val, accuracy = 0.1),
      p(sprintf("Est. Annual Revenue: %s", dollar(input$MonthlyCharges * 12))),
      theme = theme_col
    )
  })

  output$risk_action_box <- renderUI({
    flagged <- single_prob() >= input$threshold
    value_box(
      title = "DSS Decision",
      value = if (flagged) "FLAG FOR RETENTION" else "MONITOR",
      p(sprintf("Active threshold: %.2f", input$threshold)),
      theme = if (flagged) "danger" else "success"
    )
  })

  output$recommendation_text <- renderUI({
    p_val <- single_prob()
    if (p_val >= input$threshold) {
      levers <- c()
      if (input$Contract == "Month-to-month") levers <- c(levers, "offer a discounted 1-year or 2-year contract migration")
      if (input$PaymentMethod == "Electronic check") levers <- c(levers, "incentivize switching to automatic bank/card autopay")
      if (input$InternetService == "Fiber optic") levers <- c(levers, "bundle Tech Support / Online Security or perform a service-quality check")
      if (length(levers) == 0) levers <- "schedule proactive account-manager outreach"

      tags$p(
        strong("Actionable Playbook: "),
        paste0("High attrition risk detected. Recommended levers: ", paste(levers, collapse = "; "), ".")
      )
    } else {
      tags$p(
        strong("Status: "),
        "Account sits below the active alert threshold. No immediate retention discount required."
      )
    }
  })

  output$profile_summary <- renderTable({
    single_profile() |>
      select(Contract, tenure, InternetService, PaymentMethod, MonthlyCharges, TotalCharges)
  })

  # --- Tab 2: Batch Scoring ---
  batch_data <- reactiveVal(NULL)
  batch_source <- reactiveVal(NULL)

  observeEvent(input$load_demo, {
    req(!is.null(test_path))
    df <- readr::read_csv(test_path, col_types = cols(TotalCharges = col_character(), .default = col_guess()), show_col_types = FALSE) |>
      mutate(account_row = row_number(), .before = 1)
    batch_data(df)
    batch_source("Held-Out Test Cohort (data/processed/test_clean.csv)")
  })

  observeEvent(input$batch_csv, {
    req(input$batch_csv)
    df <- readr::read_csv(input$batch_csv$datapath, col_types = cols(TotalCharges = col_character(), .default = col_guess()), show_col_types = FALSE)
    batch_data(df)
    batch_source(input$batch_csv$name)
  })

  scored_batch <- reactive({
    req(batch_data())
    clean <- clean_telco_batch(batch_data(), dss_meta$feature_levels)
    probs <- predict(champion_fit, new_data = clean, type = "prob")$.pred_Yes
    clean |>
      mutate(
        churn_prob = round(probs, 4),
        dss_flag   = if_else(churn_prob >= input$batch_th, "Flagged", "Monitor")
      ) |>
      arrange(desc(churn_prob))
  })

  output$batch_status_note <- renderUI({
    if (is.null(batch_data())) {
      tags$p(class = "text-muted", "Click 'Load Held-Out Test Cohort' or upload a Telco-schema CSV to run batch scoring.")
    } else {
      tags$p(class = "text-muted", sprintf("Active dataset: %s (%s accounts)", batch_source(), comma(nrow(scored_batch()))))
    }
  })

  output$batch_flagged_box <- renderUI({
    req(batch_data())
    df <- scored_batch()
    n_flag <- sum(df$dss_flag == "Flagged")
    value_box(
      "Accounts Flagged",
      comma(n_flag),
      p(sprintf("%.1f%% of %s accounts", n_flag / nrow(df) * 100, comma(nrow(df)))),
      theme = "primary"
    )
  })

  output$batch_rev_box <- renderUI({
    req(batch_data())
    df <- scored_batch() |> filter(dss_flag == "Flagged")
    est_annual <- sum(df$MonthlyCharges * df$churn_prob) * input$save_rate * 12
    value_box(
      "Expected Annual Revenue Saved",
      dollar(est_annual),
      p(sprintf("Risk-weighted @ %.0f%% save rate", input$save_rate * 100)),
      theme = "success"
    )
  })

  output$batch_roi_box <- renderUI({
    req(batch_data())
    df <- scored_batch() |> filter(dss_flag == "Flagged")
    est_annual <- sum(df$MonthlyCharges * df$churn_prob) * input$save_rate * 12
    campaign_cost <- nrow(df) * input$offer_cost
    net_gain <- est_annual - campaign_cost
    value_box(
      "Projected Net Value",
      dollar(net_gain),
      p(sprintf("Offer spend: %s", dollar(campaign_cost))),
      theme = if (net_gain >= 0) "info" else "warning"
    )
  })

  output$batch_preview <- renderTable({
    req(batch_data())
    scored_batch() |>
      select(any_of(c("customerID", "account_row")), Contract, tenure, InternetService, MonthlyCharges, churn_prob, dss_flag) |>
      slice_head(n = 20)
  })

  output$download_scored <- downloadHandler(
    filename = function() sprintf("telco_churn_scored_%s.csv", Sys.Date()),
    content  = function(file) readr::write_csv(scored_batch(), file)
  )

  # --- Tab 3: Model Card ---
  output$drivers_table <- renderTable({
    req(!is.null(imp_tbl))
    imp_tbl |>
      slice_head(n = 10) |>
      transmute(
        Feature     = feature,
        `Odds Ratio` = sprintf("%.2f", odds_ratio),
        Direction   = if ("direction" %in% names(imp_tbl)) direction else if_else(odds_ratio > 1, "Increases Churn", "Reduces Churn"),
        `|z|`       = sprintf("%.2f", importance)
      )
  })
}

shinyApp(ui, server)
