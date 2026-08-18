# Estimation algorithms used as comparison methods in the NFMIRT study.
# Estimator definitions are separated from paths and experiment loops.

project_to_ball <- function(theta, radius) {
  norms <- sqrt(rowSums(theta^2))
  scale <- pmin(1, radius / pmax(norms, 1e-10))
  theta * scale
}


fit_jml_rasch <- function(y, Q,
                          maxit = 200,
                          tol = 1e-4,
                          C = NULL,
                          b_bound = 4,
                          ridge = 1e-4,
                          max_step = 1,
                          eta_clip = 15) {
  N <- nrow(y)
  J <- ncol(y)
  K <- ncol(Q)

  if (is.null(C)) C <- sqrt(K + 1)
  theta_radius <- sqrt(C^2 - 1)
  theta <- matrix(rnorm(N * K, 0, 0.5), N, K)
  b <- rep(0, J)
  delta <- Inf

  for (iter in seq_len(maxit)) {
    b_old <- b
    theta_old <- theta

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
      step <- tryCatch(
        solve(Hess, grad),
        error = function(e) MASS::ginv(Hess) %*% grad
      )
      step <- pmax(pmin(step, max_step), -max_step)
      theta[i, ] <- theta[i, ] + step
    }

    theta <- project_to_ball(theta, theta_radius)
    shift <- colMeans(theta)
    theta <- sweep(theta, 2, shift, "-")
    b <- b - as.vector(Q %*% shift)
    theta <- project_to_ball(theta, theta_radius)

    delta <- max(max(abs(b - b_old)), max(abs(theta - theta_old)))
    if (delta < tol) break
  }

  list(
    item_parameters = b,
    person_parameters = theta,
    iterations = iter,
    converged = delta < tol,
    C = C,
    theta_radius = theta_radius
  )
}


build_confirmatory_mirt_model <- function(Q) {
  factor_lines <- vapply(
    seq_len(ncol(Q)),
    function(k) {
      measured_items <- which(Q[, k] == 1)
      paste0("F", k, " = ", paste(measured_items, collapse = ","))
    },
    character(1)
  )
  mirt::mirt.model(paste(factor_lines, collapse = "\n"))
}


fit_mirt_rasch <- function(y, Q, method) {
  if (!requireNamespace("mirt", quietly = TRUE)) {
    stop("The R package 'mirt' is required for EM and QMCEM.")
  }
  confirmatory_model <- build_confirmatory_mirt_model(Q)
  fitted_model <- mirt::mirt(
    y,
    confirmatory_model,
    itemtype = "Rasch",
    method = method
  )
  person_parameters <- mirt::fscores(fitted_model)
  coefficient_list <- mirt::coef(fitted_model)
  K <- ncol(Q)
  item_parameters <- vapply(
    seq_len(ncol(y)),
    function(j) coefficient_list[[j]][[K + 1]],
    numeric(1)
  )
  list(
    item_parameters = item_parameters,
    person_parameters = person_parameters,
    iterations = NA_integer_,
    converged = isTRUE(mirt::extract.mirt(fitted_model, "converged")),
    model = fitted_model
  )
}


fit_vae_mirt <- function(y, Q, epochs = 50, batch_size = 32,
                         validation_fraction = 0.15) {
  if (anyNA(y)) {
    stop("The preserved VAE-MIRT workflow requires a complete response matrix.")
  }
  required_packages <- c("ML2Pvae", "keras", "tensorflow")
  missing_packages <- required_packages[
    !vapply(required_packages, requireNamespace, logical(1), quietly = TRUE)
  ]
  if (length(missing_packages)) {
    stop(
      "VAE-MIRT requires the following R packages: ",
      paste(missing_packages, collapse = ", "),
      "."
    )
  }

  num_items <- ncol(y)
  num_skills <- ncol(Q)
  q_for_ml2pvae <- t(Q)
  models <- ML2Pvae::build_vae_independent(
    num_items = num_items,
    num_skills = num_skills,
    Q_matrix = q_for_ml2pvae,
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
  ML2Pvae::train_model(
    vae,
    y,
    num_epochs = epochs,
    batch_size = batch_size,
    validation_split = validation_fraction,
    shuffle = TRUE,
    verbose = 1
  )
  item_parameters <- ML2Pvae::get_item_parameter_estimates(
    decoder, model_type = 1
  )[[1]]
  person_parameters <- ML2Pvae::get_ability_parameter_estimates(
    encoder, y
  )[[1]]
  keras::k_clear_session()
  gc()
  list(
    item_parameters = item_parameters,
    person_parameters = person_parameters,
    iterations = epochs,
    converged = TRUE
  )
}
