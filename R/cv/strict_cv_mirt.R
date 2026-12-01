if (.Platform$OS.type == "windows" && !l10n_info()[["UTF-8"]]) {
  suppressWarnings(Sys.setlocale("LC_CTYPE", "English_United States.utf8"))
}
suppressPackageStartupMessages(library(mirt))
command <- commandArgs(trailingOnly = FALSE)
script_flag <- grep("^--file=", command, value = TRUE)
script_dir <- if (length(script_flag)) dirname(normalizePath(sub("^--file=", "", script_flag[[1L]]))) else getwd()
source(file.path(script_dir, "strict_cv_common.R"))

args <- commandArgs(trailingOnly = TRUE)
data_dir <- if (length(args) >= 1L) args[[1L]] else "ECPE_data"
output_dir <- if (length(args) >= 2L) args[[2L]] else file.path(data_dir, "cv_results")
method <- if (length(args) >= 3L) args[[3L]] else "EM"
fold_arg <- if (length(args) >= 4L) args[[4L]] else "all"
folds <- if (identical(fold_arg, "all")) 1:5 else as.integer(strsplit(fold_arg, ",", fixed = TRUE)[[1L]])

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
record_cv_software(output_dir, method)
long <- read.csv(file.path(output_dir, "ecpe_cv_assignments.csv"))
qmatrix <- as.matrix(read.csv(file.path(data_dir, "Qmatrix.csv")))
model_syntax <- build_confirmatory_model(qmatrix)
n_person <- max(long$user_id)
n_item <- max(long$item_id)

for (fold in folds) {
  validate_outer_fold(long, fold)
  prediction_path <- file.path(output_dir, sprintf("predictions_%s_fold%d.csv", method, fold))
  metric_path <- file.path(output_dir, sprintf("metrics_%s_fold%d.csv", method, fold))
  if (file.exists(prediction_path) && file.exists(metric_path)) {
    cat("Skipping completed", method, "fold", fold, "\n")
    next
  }

  train_long <- long[long$fold != fold, , drop = FALSE]
  test_long <- long[long$fold == fold, , drop = FALSE]
  train_matrix <- long_to_matrix(train_long, n_person, n_item)

  cat("Fitting", method, "fold", fold, "with", nrow(train_long), "training responses\n")
  start <- proc.time()[[3L]]
  fit <- mirt(
    data = train_matrix,
    model = model_syntax,
    itemtype = "Rasch",
    method = method,
    verbose = FALSE,
    SE = FALSE
  )
  converged <- isTRUE(mirt::extract.mirt(fit, "converged"))
  theta <- score_training_persons(fit, train_matrix)
  probability <- predict_mirt_pairs(fit, theta, test_long)
  elapsed <- proc.time()[[3L]] - start

  predictions <- data.frame(
    Fold = fold,
    Method = method,
    user_id = test_long$user_id,
    item_id = test_long$item_id,
    observed = test_long$score,
    probability = probability
  )
  write.csv(predictions, prediction_path, row.names = FALSE)
  metrics <- as.data.frame(as.list(metric_row(predictions$observed, predictions$probability)))
  metrics <- cbind(data.frame(Fold = fold, Method = method, TestN = nrow(predictions), RuntimeSeconds = elapsed,
                              Converged = converged), metrics)
  write.csv(metrics, metric_path, row.names = FALSE)
  saveRDS(fit, file.path(output_dir, sprintf("model_%s_fold%d.rds", method, fold)), compress = FALSE)
  print(metrics)
}
