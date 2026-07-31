#' nfmirt: R Interface to the NFMIRT Python Package
#'
#' This file provides an R interface to the NFMIRT Python package via the
#' \code{reticulate} package. It wraps the core training and inference
#' functions to provide a native R user experience.
#'
#' @section Prerequisites:
#' Install the NFMIRT Python package:
#' \preformatted{
#'   pip install git+https://github.com/anonymized/nfmirt.git
#' }
#'
#' @section Usage:
#' \preformatted{
#'   library(reticulate)
#'   source("nfmirt.R")
#'
#'   result <- nfmirt_train(train_df, Q_df, n_students = 1000, n_items = 50, n_dims = 5)
#'   theta <- nfmirt_get_theta(result$model, n_students = 1000)
#'   difficulty <- nfmirt_get_difficulty(result$model, n_items = 50)
#' }

# Ensure reticulate is available
if (!requireNamespace("reticulate", quietly = TRUE)) {
  stop("Package 'reticulate' is required. Install it with: install.packages('reticulate')")
}

library(reticulate)

# Import the nfmirt Python module
nfmirt <- NULL
tryCatch({
  nfmirt <- import("nfmirt")
}, error = function(e) {
  stop("Could not import nfmirt Python package. Install it with: pip install nfmirt")
})

#' Train an NFMIRT Model
#'
#' @param train_df Data frame with columns: user_id, item_id, score
#' @param Q_df      Data frame with columns: item_id, knowledge_code
#' @param n_students Integer, number of students
#' @param n_items    Integer, number of items
#' @param n_dims     Integer, number of knowledge dimensions
#' @param model_type Character, "NFMIRT" (default) or "NIRT"
#' @param epochs     Integer, maximum training epochs (default 100)
#' @param device     Character, "cpu" or "cuda:0" (default "cpu")
#' @param lr         Numeric, learning rate (default 0.005)
#' @param patience   Integer, early stopping patience (default 5)
#' @param model_dir  Character, directory to save checkpoints (default "model")
#' @param result_dir Character, directory to save logs (default "result")
#'
#' @return A list with elements: model (Python object), best_epoch (integer)
#' @export
nfmirt_train <- function(
    train_df,
    Q_df,
    n_students,
    n_items,
    n_dims,
    model_type = c("NFMIRT", "NIRT"),
    epochs = 100L,
    device = "cpu",
    lr = 0.005,
    patience = 5L,
    model_dir = "model",
    result_dir = "result"
) {
  model_type <- match.arg(model_type)

  item2knowledge <- list()
  for (i in seq_len(nrow(Q_df))) {
    item_id <- Q_df[i, "item_id"]
    codes <- eval(parse(text = Q_df[i, "knowledge_code"]))
    item2knowledge[[as.character(item_id)]] <- as.integer(codes)
  }

  train_loader <- nfmirt$data$transform(
    user = as.integer(train_df$user_id),
    item = as.integer(train_df$item_id),
    item2knowledge = item2knowledge,
    score = as.numeric(train_df$score),
    batch_size = 32L,
    knowledge_n = as.integer(n_dims)
  )
  val_loader <- train_loader

  if (model_type == "NFMIRT") {
    model <- nfmirt$NFMIRT(
      knowledge_n = as.integer(n_dims),
      exer_n = as.integer(n_items),
      student_n = as.integer(n_students)
    )
  } else {
    model <- nfmirt$NIRT(
      knowledge_n = as.integer(n_dims),
      exer_n = as.integer(n_items),
      student_n = as.integer(n_students)
    )
  }

  best_epoch <- model$train(
    train_data = train_loader,
    val_data = val_loader,
    user_n = as.integer(n_students),
    cor = 0.0,
    e = 1L,
    k = as.integer(n_dims),
    type = "Mix",
    skew = 0.0,
    epoch = as.integer(epochs),
    device = device,
    lr = lr,
    patience = as.integer(patience),
    model_dir = model_dir,
    result_dir = result_dir
  )

  list(model = model, best_epoch = as.integer(best_epoch))
}

#' Get Estimated Student Ability Parameters
#'
#' @param model      A trained NFMIRT or NIRT model object.
#' @param n_students Integer, number of students.
#' @param device     Character, "cpu" or "cuda:0" (default "cpu").
#'
#' @return A data frame with n_students rows, each row contains the
#'         estimated ability vector for one student.
#' @export
nfmirt_get_theta <- function(model, n_students, device = "cpu") {
  alpha <- model$get_alpha(as.integer(n_students), device = device)
  do.call(rbind, alpha)
}

#' Get Estimated Item Difficulty Parameters
#'
#' @param model   A trained NFMIRT or NIRT model object.
#' @param n_items Integer, number of items.
#' @param device  Character, "cpu" or "cuda:0" (default "cpu").
#'
#' @return A numeric vector of length n_items containing estimated
#'         difficulty parameters.
#' @export
nfmirt_get_difficulty <- function(model, n_items, device = "cpu") {
  d <- model$get_exer(as.integer(n_items), device = device)
  unlist(d)
}

#' Get Neural Network Layer Parameters
#'
#' @param model  A trained NFMIRT or NIRT model object.
#' @param device Character, "cpu" or "cuda:0" (default "cpu").
#'
#' @return A named list of weight and bias arrays.
#' @export
nfmirt_get_layer_params <- function(model, device = "cpu") {
  model$get_nn_layer_params(device = device)
}

#' Load a Saved Model Checkpoint
#'
#' @param model    An NFMIRT or NIRT model object.
#' @param filepath Character, path to the saved checkpoint.
#'
#' @export
nfmirt_load <- function(model, filepath) {
  model$load(filepath)
}
