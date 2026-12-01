if (.Platform$OS.type == "windows" && !l10n_info()[["UTF-8"]]) {
  suppressWarnings(Sys.setlocale("LC_CTYPE", "English_United States.utf8"))
}
python_path <- Sys.getenv("RETICULATE_PYTHON", unset = "")
if (!nzchar(python_path)) stop("Set RETICULATE_PYTHON to the VAE interpreter.")
reticulate::use_python(python_path, required = TRUE)
Sys.setenv(AUTOGRAPH_VERBOSITY = "0")

suppressPackageStartupMessages(library(ML2Pvae))
suppressPackageStartupMessages(library(keras))
suppressPackageStartupMessages(library(tensorflow))

command <- commandArgs(trailingOnly = FALSE)
script_flag <- grep("^--file=", command, value = TRUE)
script_dir <- if (length(script_flag)) dirname(normalizePath(sub("^--file=", "", script_flag[[1L]]))) else getwd()
source(file.path(script_dir, "strict_cv_common.R"))

args <- commandArgs(trailingOnly = TRUE)
data_dir <- if (length(args) >= 1L) args[[1L]] else "ECPE_data"
output_dir <- if (length(args) >= 2L) args[[2L]] else file.path(data_dir, "strict_cv")
fold_arg <- if (length(args) >= 3L) args[[3L]] else "all"
folds <- if (identical(fold_arg, "all")) 1:5 else as.integer(strsplit(fold_arg, ",", fixed = TRUE)[[1L]])

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
record_cv_software(output_dir, "VAE-MIRT")
long <- read.csv(file.path(output_dir, "ecpe_cv_assignments.csv"))
responses <- as.matrix(read.csv(file.path(data_dir, "y.csv"), header = TRUE))
qmatrix <- as.matrix(read.csv(file.path(data_dir, "Qmatrix.csv"), header = TRUE))
Q_matrix <- t(qmatrix)

num_items <- ncol(responses)
num_students <- nrow(responses)
num_skills <- nrow(Q_matrix)

masked_vae_loss <- function(encoder, kl_weight, rec_dim) {
  function(input, output) {
    mask <- keras::k_cast(keras::k_greater_equal(input, 0), keras::k_floatx())
    filled_input <- input * mask + 0.5 * (1 - mask)
    vals <- encoder(filled_input)
    z_mean_val <- vals[[1]]
    z_log_var_val <- vals[[2]]
    kl_loss <- 0.5 * keras::k_sum(
      keras::k_square(z_mean_val) + keras::k_exp(z_log_var_val) - 1 - z_log_var_val,
      axis = -1L
    )
    clipped_output <- keras::k_clip(output, keras::k_epsilon(), 1 - keras::k_epsilon())
    element_bce <- -(
      filled_input * keras::k_log(clipped_output) +
        (1 - filled_input) * keras::k_log(1 - clipped_output)
    ) * mask
    observed_count <- keras::k_sum(mask, axis = -1L)
    rec_loss <- rec_dim * keras::k_sum(element_bce, axis = -1L) /
      keras::k_maximum(observed_count, 1)
    keras::k_mean(kl_weight * kl_loss + rec_loss)
  }
}

set.seed(2026)

for (fold in folds) {
  validate_outer_fold(long, fold)
  prediction_path <- file.path(output_dir, sprintf("predictions_VAE-MIRT_fold%d.csv", fold))
  metric_path <- file.path(output_dir, sprintf("metrics_VAE-MIRT_fold%d.csv", fold))
  if (file.exists(prediction_path) && file.exists(metric_path)) {
    cat("Skipping completed VAE-MIRT fold", fold, "\n")
    next
  }

  test <- long[long$fold == fold, , drop = FALSE]
  train_target <- responses
  train_target[cbind(test$user_id, test$item_id)] <- -1
  train_input <- train_target
  train_input[train_input < 0] <- 0.5

  cat("Fitting VAE-MIRT fold", fold, "with", sum(train_target >= 0), "training responses\n")
  start <- proc.time()[[3L]]
  models <- build_vae_independent(
    num_items = num_items,
    num_skills = num_skills,
    Q_matrix = Q_matrix,
    model_type = 1,
    enc_hid_arch = ceiling((num_items + num_skills) / 2),
    hid_enc_activations = "sigmoid",
    output_activation = "sigmoid",
    kl_weight = 1,
    learning_rate = 0.001
  )

  encoder <- models[[1]]
  decoder <- models[[2]]
  vae <- models[[3]]
  keras::compile(
    vae,
    optimizer = keras::optimizer_adam(lr = 0.001),
    loss = masked_vae_loss(encoder, kl_weight = 1, rec_dim = num_items)
  )

  history <- keras::fit(
    vae,
    train_input,
    train_target,
    epochs = 50,
    validation_split = 0.15,
    shuffle = TRUE,
    verbose = 0,
    batch_size = 32
  )

  difficulty <- get_item_parameter_estimates(decoder, model_type = 1)[[1]]
  ability <- get_ability_parameter_estimates(encoder, train_input)[[1]]
  probability_matrix <- predict(decoder, ability, batch_size = 32, verbose = 0)
  probability <- probability_matrix[cbind(test$user_id, test$item_id)]
  elapsed <- proc.time()[[3L]] - start

  predictions <- data.frame(
    Fold = fold,
    Method = "VAE-MIRT",
    user_id = test$user_id,
    item_id = test$item_id,
    observed = test$score,
    probability = probability
  )
  write.csv(predictions, prediction_path, row.names = FALSE)
  metrics <- as.data.frame(as.list(metric_row(predictions$observed, predictions$probability)))
  metrics <- cbind(
    data.frame(Fold = fold, Method = "VAE-MIRT", TestN = nrow(test), RuntimeSeconds = elapsed),
    metrics
  )
  write.csv(metrics, metric_path, row.names = FALSE)
  write.csv(ability, file.path(output_dir, sprintf("theta_VAE-MIRT_fold%d.csv", fold)), row.names = FALSE)
  write.csv(difficulty, file.path(output_dir, sprintf("difficulty_VAE-MIRT_fold%d.csv", fold)), row.names = FALSE)
  print(metrics)

  keras::k_clear_session()
  gc()
}
