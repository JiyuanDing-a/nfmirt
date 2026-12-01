# Estimation for the four comparison procedures.

configure_vae <- function(python) {
  if (!nzchar(python) || !file.exists(python)) stop("Supply --python with the VAE Python executable")
  Sys.setenv(RETICULATE_PYTHON = normalizePath(python), TF_DETERMINISTIC_OPS = "1")
  require_package("ML2Pvae", "1.0.0.1")
  require_package("keras")
  require_package("tensorflow")
  reticulate::use_python(python, required = TRUE)
}

estimate_comparison <- function(y, q, method, seed) {
  set.seed(seed)
  if (method == "JML") {
    fit <- jml_fit(y, q)
    return(list(theta = fit$theta, intercept = matrix(-fit$b), converged = fit$converged, iterations = fit$iter))
  }
  if (method %in% c("EM", "QMCEM")) {
    require_package("mirt", "1.41")
    specification <- paste(vapply(seq_len(ncol(q)), function(k) {
      paste0("F", k, " = ", paste(which(q[, k] == 1), collapse = ","))
    }, ""), collapse = "\n")
    fit <- mirt::mirt(y, mirt::mirt.model(specification), itemtype = "Rasch", method = method, verbose = FALSE)
    intercept <- vapply(mirt::coef(fit), function(x) x[[ncol(q) + 1]], 0)[seq_len(ncol(y))]
    return(list(theta = mirt::fscores(fit), intercept = matrix(intercept),
      converged = isTRUE(mirt::extract.mirt(fit, "converged")), iterations = NULL))
  }
  tensorflow::tf$keras$utils$set_random_seed(as.integer(seed))
  models <- ML2Pvae::build_vae_independent(num_items = ncol(y), num_skills = ncol(q),
    Q_matrix = t(q), model_type = 1, enc_hid_arch = ceiling((ncol(y) + ncol(q)) / 2),
    hid_enc_activations = "sigmoid", output_activation = "sigmoid", kl_weight = 1, learning_rate = 0.001)
  ML2Pvae::train_model(models[[3]], y, num_epochs = 50, batch_size = 32,
                       validation_split = 0.15, shuffle = TRUE, verbose = 0)
  result <- list(theta = ML2Pvae::get_ability_parameter_estimates(models[[1]], y)[[1]],
    intercept = matrix(ML2Pvae::get_item_parameter_estimates(models[[2]], 1)[[1]]),
    converged = NA, iterations = 50L)
  keras::k_clear_session()
  result
}

run_comparisons <- function(root, options, output) {
  input <- normalizePath(options$input, winslash = "/", mustWork = TRUE)
  cases <- read_inputs(input)
  methods <- if (options$method == "all") c("EM", "QMCEM", "JML", "VAE") else options$method
  if (!all(methods %in% c("EM", "QMCEM", "JML", "VAE"))) stop("Invalid comparison method")
  if ("VAE" %in% methods) configure_vae(options$python)
  for (case in cases) {
    if (!is.null(options$condition) && case$condition != options$condition) next
    if (options$study != "all" && case$study != options$study) next
    if (!is.null(options$replicate) && case$replicate != options$replicate) next
    folder <- check_case(input, case)
    y <- as.matrix(utils::read.csv(file.path(folder, "y.csv")))
    q <- as.matrix(utils::read.csv(file.path(folder, "Qmatrix.csv")))
    for (method in methods) {
      destination <- file.path(output, case$condition, case$replicate, method)
      dir.create(destination, recursive = TRUE)
      seed <- 2025L + case$replicate
      start <- proc.time()[[3]]
      fit <- estimate_comparison(y, q, method, seed)
      utils::write.csv(fit$theta, file.path(destination, "theta.csv"), row.names = FALSE)
      utils::write.csv(fit$intercept, file.path(destination, "intercept.csv"), row.names = FALSE)
      write_report(file.path(destination, "fit.json"), list(status = "completed", case_id = case$case_id,
        method = method, seed = seed, seconds = proc.time()[[3]] - start, converged = fit$converged,
        iterations = fit$iterations, input_checksums = lapply(case$files, function(x) x$sha256),
        output_checksums = list(theta.csv = file_record(file.path(destination, "theta.csv"))$sha256,
          intercept.csv = file_record(file.path(destination, "intercept.csv"))$sha256), software = software_versions()))
      cat("Completed", method, case$case_id, "\n")
    }
  }
}
