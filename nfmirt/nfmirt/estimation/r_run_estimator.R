# Command-line runner for EM, QMCEM, JML, and VAE-MIRT.

parse_arguments <- function(arguments) {
  parsed <- list()
  index <- 1
  while (index <= length(arguments)) {
    key <- arguments[[index]]
    if (!startsWith(key, "--") || index == length(arguments)) {
      stop("Arguments must be provided as --name value pairs.")
    }
    parsed[[substring(key, 3)]] <- arguments[[index + 1]]
    index <- index + 2
  }
  parsed
}


script_argument <- grep(
  "^--file=", commandArgs(trailingOnly = FALSE), value = TRUE
)
if (!length(script_argument)) stop("Unable to determine the runner location.")
script_path <- sub("^--file=", "", script_argument[[1]])
source(file.path(dirname(script_path), "r_estimators.R"))

arguments <- parse_arguments(commandArgs(trailingOnly = TRUE))
required <- c("method", "responses", "q-matrix", "output", "seed")
missing <- required[!required %in% names(arguments)]
if (length(missing)) {
  stop("Missing required arguments: ", paste(missing, collapse = ", "))
}

method <- toupper(arguments[["method"]])
response_path <- arguments[["responses"]]
q_path <- arguments[["q-matrix"]]
output_dir <- arguments[["output"]]
seed <- as.integer(arguments[["seed"]])
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
set.seed(seed)

y <- as.matrix(utils::read.csv(response_path, check.names = FALSE))
Q <- as.matrix(utils::read.csv(q_path, check.names = FALSE))
storage.mode(y) <- "double"
storage.mode(Q) <- "double"
if (ncol(y) != nrow(Q)) {
  stop("The response matrix must have one column for every Q-matrix row.")
}

start_time <- proc.time()[["elapsed"]]
result <- switch(
  method,
  "EM" = fit_mirt_rasch(y, Q, "EM"),
  "QMCEM" = fit_mirt_rasch(y, Q, "QMCEM"),
  "JML" = fit_jml_rasch(y, Q),
  "VAE-MIRT" = fit_vae_mirt(
    y,
    Q,
    epochs = as.integer(arguments[["vae-epochs"]]),
    batch_size = as.integer(arguments[["vae-batch-size"]]),
    validation_fraction = as.numeric(arguments[["vae-validation-fraction"]])
  ),
  stop("Unsupported R method: ", method)
)
elapsed_seconds <- proc.time()[["elapsed"]] - start_time

person_parameters <- as.data.frame(result$person_parameters)
names(person_parameters) <- paste0("theta_", seq_len(ncol(person_parameters)))
person_parameters <- cbind(
  user_id = seq_len(nrow(person_parameters)), person_parameters
)
item_parameters <- data.frame(
  item_id = seq_len(length(result$item_parameters)),
  item_parameter = as.vector(result$item_parameters)
)
utils::write.csv(
  person_parameters,
  file.path(output_dir, "person_parameters.csv"),
  row.names = FALSE
)
utils::write.csv(
  item_parameters,
  file.path(output_dir, "item_parameters.csv"),
  row.names = FALSE
)
utils::write.csv(
  data.frame(
    method = method,
    converged = isTRUE(result$converged),
    iterations = result$iterations,
    elapsed_seconds = elapsed_seconds,
    seed = seed
  ),
  file.path(output_dir, "backend_summary.csv"),
  row.names = FALSE
)
