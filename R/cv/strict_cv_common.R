options(stringsAsFactors = FALSE)

record_cv_software <- function(output_dir, method) {
  packages <- c("jsonlite", "mirt", "MASS", "ML2Pvae", "keras", "tensorflow",
                "reticulate", "tfprobability")
  versions <- setNames(lapply(packages, function(name) {
    tryCatch(as.character(utils::packageVersion(name)), error = function(e) NULL)
  }), packages)
  backend <- if (method == "VAE-MIRT") {
    setNames(lapply(c("numpy", "tensorflow", "keras", "tensorflow_probability"), function(name) {
      reticulate::py_to_r(reticulate::import(name, convert = FALSE)$`__version__`)
    }), c("numpy", "tensorflow", "keras", "tensorflow_probability"))
  } else NULL
  jsonlite::write_json(list(R = as.character(getRversion()), packages = versions,
                           python_backend = backend),
                       file.path(output_dir, paste0("r_software_", method, ".json")),
                       auto_unbox = TRUE, pretty = TRUE, null = "null")
}

auc_rank <- function(y, p) {
  y <- as.integer(y)
  n1 <- sum(y == 1L)
  n0 <- sum(y == 0L)
  if (n1 == 0L || n0 == 0L) return(NA_real_)
  ranks <- rank(p, ties.method = "average")
  (sum(ranks[y == 1L]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

metric_row <- function(y, p) {
  p <- pmin(pmax(as.numeric(p), 1e-7), 1 - 1e-7)
  predicted_response <- as.integer(p >= 0.5)
  c(
    RMSE = sqrt(mean((y - p)^2)),
    ACC = mean(predicted_response == y),
    AUC = auc_rank(y, p)
  )
}

make_person_stratified_folds <- function(long, folds, seed) {
  set.seed(seed)
  long$fold <- NA_integer_
  for (uid in unique(long$user_id)) {
    idx <- which(long$user_id == uid)
    for (response_class in c(0L, 1L)) {
      class_idx <- idx[long$score[idx] == response_class]
      if (length(class_idx)) {
        complete_sets <- rep(seq_len(folds), length(class_idx) %/% folds)
        remainder <- if (length(class_idx) %% folds) {
          sample(seq_len(folds), length(class_idx) %% folds, replace = FALSE)
        } else integer()
        fold_values <- c(complete_sets, remainder)
        long$fold[class_idx] <- fold_values[sample.int(length(fold_values))]
      }
    }
  }
  if (anyNA(long$fold)) stop("Some responses were not assigned to a fold.")
  long
}

validate_outer_fold <- function(long, fold) {
  train <- long[long$fold != fold, , drop = FALSE]
  test <- long[long$fold == fold, , drop = FALSE]
  if (!all(unique(test$user_id) %in% unique(train$user_id))) {
    stop("Fold ", fold, " contains a test-only respondent.")
  }
  if (!all(unique(test$item_id) %in% unique(train$item_id))) {
    stop("Fold ", fold, " contains a test-only item.")
  }
  if (length(unique(test$score)) < 2L) stop("Fold ", fold, " has only one response class.")
  invisible(TRUE)
}

long_to_matrix <- function(long, n_person, n_item) {
  mat <- matrix(NA_integer_, nrow = n_person, ncol = n_item)
  mat[cbind(long$user_id, long$item_id)] <- long$score
  colnames(mat) <- paste0("Item", seq_len(n_item))
  mat
}

build_confirmatory_model <- function(qmatrix) {
  factors <- paste0("F", seq_len(ncol(qmatrix)))
  lines <- character(length(factors))
  for (k in seq_along(factors)) {
    items <- which(qmatrix[, k] == 1L)
    if (!length(items)) stop("Q-matrix dimension ", k, " has no items.")
    lines[k] <- paste0(factors[k], " = ", paste(items, collapse = ","))
  }
  paste(lines, collapse = "\n")
}

score_training_persons <- function(model, train_matrix) {
  theta <- as.matrix(mirt::fscores(model, method = "EAP", full.scores = TRUE))
  if (nrow(theta) != nrow(train_matrix)) {
    stop("EAP scoring did not return one score vector per respondent.")
  }
  theta
}

predict_mirt_pairs <- function(model, theta, pairs) {
  item_objects <- lapply(seq_len(max(pairs$item_id)), function(j) mirt::extract.item(model, j))
  out <- numeric(nrow(pairs))
  for (j in unique(pairs$item_id)) {
    idx <- which(pairs$item_id == j)
    out[idx] <- mirt::probtrace(item_objects[[j]], theta[pairs$user_id[idx], , drop = FALSE])[, 2L]
  }
  out
}
