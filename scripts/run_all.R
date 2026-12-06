# scripts/run_all.R
# Reproduces the full R modeling pipeline end-to-end

t0 <- Sys.time()
source(here::here("scripts", "01_clean_and_split.R"))
source(here::here("scripts", "02_train_and_tune.R"))
source(here::here("scripts", "03_evaluate_and_simulate.R"))
elapsed <- round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 2)
message(sprintf("Full pipeline completed cleanly in %.2f minutes.", elapsed))
