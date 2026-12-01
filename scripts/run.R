#!/usr/bin/env Rscript
# Public R entry point. All generated files are written outside this project.

if (.Platform$OS.type == "windows" && !l10n_info()[["UTF-8"]]) {
  suppressWarnings(Sys.setlocale("LC_CTYPE", "English_United States.utf8"))
}
flag <- grep("^--file=", commandArgs(FALSE), value = TRUE)[1]
root <- normalizePath(file.path(dirname(sub("^--file=", "", flag)), ".."), winslash = "/", mustWork = TRUE)
source(file.path(root, "R/common.R"), encoding = "UTF-8")
require_package("jsonlite", "1.8.8")
require_package("digest", "0.6.36")
args <- commandArgs(TRUE)
if (!length(args)) stop("Actions: generate, estimate, ecpe, figures, check-env")
action <- args[1]
options <- list(study = "all", condition = NULL, replicate = NULL, method = "all", output = NULL,
  input = NULL, results = NULL, python = Sys.getenv("RETICULATE_PYTHON", unset = ""))
rest <- args[-1]
if (length(rest) %% 2L != 0L) stop("Options must be --name value pairs")
if (length(rest)) for (i in seq(1, length(rest), by = 2)) {
  key <- sub("^--", "", rest[i])
  if (!key %in% names(options)) stop("Unknown option: ", rest[i])
  options[[key]] <- rest[i + 1]
}
if (!options$study %in% c("all", "study1", "study2")) stop("Invalid simulation study")
if (!is.null(options$replicate)) {
  options$replicate <- as.integer(options$replicate)
  if (!options$replicate %in% 1:50) stop("Invalid replication index")
}
if (action == "check-env") {
  print(software_versions())
  quit(status = 0)
}
if (is.null(options$output)) stop("Supply a new external --output directory")
output <- new_output(options$output, root)
if (action == "generate") {
  if (!is.null(options$replicate)) stop("Generation always produces fifty datasets per condition")
  source(file.path(root, "R/generate.R"))
  source(file.path(root, "R/simulation.R"))
  generate_studies(root, options, output)
} else if (action == "estimate") {
  if (is.null(options$input)) stop("Supply --input with generated study inputs or data/ecpe")
  source(file.path(root, "R/estimators.R"))
  source(file.path(root, "R/comparison.R"))
  run_comparisons(root, options, output)
} else if (action == "ecpe") {
  if (is.null(options$results)) stop("Supply --results with fresh ECPE estimates")
  source(file.path(root, "R/ecpe.R"))
  analyze_ecpe(root, options, output)
} else if (action == "figures") {
  if (is.null(options$input)) stop("Supply --input with a fresh simulation summary")
  source(file.path(root, "R/figures.R"))
  plot_simulations(options$input, output)
} else stop("Unknown action: ", action)
