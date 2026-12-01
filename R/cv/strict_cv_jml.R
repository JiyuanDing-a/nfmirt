if (.Platform$OS.type == "windows" && !l10n_info()[["UTF-8"]]) {
  suppressWarnings(Sys.setlocale("LC_CTYPE", "English_United States.utf8"))
}
command <- commandArgs(trailingOnly = FALSE)
script_flag <- grep("^--file=", command, value = TRUE)
script_dir <- if (length(script_flag)) dirname(normalizePath(sub("^--file=", "", script_flag[[1L]]))) else getwd()
source(file.path(script_dir, "strict_cv_common.R"))

project_to_ball <- function(theta, radius) {
  norms <- sqrt(rowSums(theta^2))
  scale <- pmin(1, radius / pmax(norms, 1e-10))
  theta * scale
}

mirt_jmle_rasch <- function(y, Q, maxit = 200L, tol = 1e-4, C = NULL,
                            b_bound = 4, ridge = 1e-4, max_step = 1, eta_clip = 15) {
  N <- nrow(y); J <- ncol(y); K <- ncol(Q)
  if (is.null(C)) C <- sqrt(K + 1)
  theta_radius <- sqrt(C^2 - 1)
  theta <- matrix(rnorm(N * K, 0, 0.5), N, K)
  b <- rep(0, J)
  delta <- Inf
  for (iter in seq_len(maxit)) {
    b_old <- b; theta_old <- theta
    eta <- theta %*% t(Q) - matrix(b, N, J, byrow = TRUE)
    eta <- pmin(pmax(eta, -eta_clip), eta_clip)
    p <- 1 / (1 + exp(-eta))
    for (j in seq_len(J)) {
      idx <- which(!is.na(y[, j]))
      grad <- sum(p[idx, j] - y[idx, j])
      hess <- sum(p[idx, j] * (1 - p[idx, j])) + ridge
      step <- max(min(grad / hess, max_step), -max_step)
      b[j] <- b[j] + step
    }
    b <- pmin(pmax(b, -b_bound), b_bound)
    eta <- theta %*% t(Q) - matrix(b, N, J, byrow = TRUE)
    eta <- pmin(pmax(eta, -eta_clip), eta_clip)
    p <- 1 / (1 + exp(-eta))
    resid <- y - p
    for (i in seq_len(N)) {
      idx <- which(!is.na(y[i, ]))
      Qi <- Q[idx, , drop = FALSE]
      W <- p[i, idx] * (1 - p[i, idx])
      grad <- as.vector(t(Qi) %*% resid[i, idx])
      Hess <- t(Qi) %*% (Qi * W) + diag(ridge, K)
      step <- tryCatch(solve(Hess, grad), error = function(e) MASS::ginv(Hess) %*% grad)
      theta[i, ] <- theta[i, ] + pmax(pmin(step, max_step), -max_step)
    }
    theta <- project_to_ball(theta, theta_radius)
    shift <- colMeans(theta)
    theta <- sweep(theta, 2, shift, "-")
    b <- b - as.vector(Q %*% shift)
    theta <- project_to_ball(theta, theta_radius)
    delta <- max(max(abs(b - b_old)), max(abs(theta - theta_old)))
    if (delta < tol) break
  }
  list(b = b, theta = theta, iter = iter, converged = delta < tol)
}

args <- commandArgs(trailingOnly = TRUE)
data_dir <- if (length(args) >= 1L) args[[1L]] else "ECPE_data"
output_dir <- if (length(args) >= 2L) args[[2L]] else file.path(data_dir, "cv_results")
fold_arg <- if (length(args) >= 3L) args[[3L]] else "all"
folds <- if (identical(fold_arg, "all")) 1:5 else as.integer(strsplit(fold_arg, ",", fixed = TRUE)[[1L]])

record_cv_software(output_dir, "JML")
long <- read.csv(file.path(output_dir, "ecpe_cv_assignments.csv"))
qmatrix <- as.matrix(read.csv(file.path(data_dir, "Qmatrix.csv")))
n_person <- max(long$user_id); n_item <- max(long$item_id)
set.seed(2026)

for (fold in folds) {
  prediction_path <- file.path(output_dir, sprintf("predictions_JML_fold%d.csv", fold))
  metric_path <- file.path(output_dir, sprintf("metrics_JML_fold%d.csv", fold))
  if (file.exists(prediction_path) && file.exists(metric_path)) {
    cat("Skipping completed JML fold", fold, "\n")
    next
  }
  train <- long[long$fold != fold, , drop = FALSE]
  test <- long[long$fold == fold, , drop = FALSE]
  train_matrix <- long_to_matrix(train, n_person, n_item)
  start <- proc.time()[[3L]]
  fit <- mirt_jmle_rasch(train_matrix, qmatrix)
  linear_predictor <- rowSums(fit$theta[test$user_id, , drop = FALSE] * qmatrix[test$item_id, , drop = FALSE]) - fit$b[test$item_id]
  probability <- plogis(linear_predictor)
  elapsed <- proc.time()[[3L]] - start
  predictions <- data.frame(Fold = fold, Method = "JML", user_id = test$user_id, item_id = test$item_id,
                            observed = test$score, probability = probability)
  write.csv(predictions, prediction_path, row.names = FALSE)
  metrics <- as.data.frame(as.list(metric_row(predictions$observed, predictions$probability)))
  metrics <- cbind(data.frame(Fold = fold, Method = "JML", TestN = nrow(test), RuntimeSeconds = elapsed,
                              Iterations = fit$iter, Converged = fit$converged), metrics)
  write.csv(metrics, metric_path, row.names = FALSE)
  print(metrics)
}
