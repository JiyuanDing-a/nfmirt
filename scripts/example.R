#!/usr/bin/env Rscript
# Fit one response-only example with a selected comparison method.

if (.Platform$OS.type == "windows" && !l10n_info()[["UTF-8"]]) {
  suppressWarnings(Sys.setlocale("LC_CTYPE", "English_United States.utf8"))
}
flag <- grep("^--file=", commandArgs(FALSE), value = TRUE)[1]
root <- normalizePath(file.path(dirname(sub("^--file=", "", flag)), ".."), winslash = "/")
source(file.path(root, "R/common.R"), encoding = "UTF-8")
require_package("jsonlite", "1.8.8")
require_package("digest", "0.6.36")
options <- list(replicate = "1", method = "JML", output = NULL,
                python = Sys.getenv("RETICULATE_PYTHON", unset = ""))
args <- commandArgs(TRUE)
if (length(args) %% 2L != 0L) stop("Options must be --name value pairs")
if (length(args)) for (i in seq(1, length(args), by = 2)) {
  key <- sub("^--", "", args[i])
  if (!key %in% names(options)) stop("Unknown option: ", args[i])
  options[[key]] <- args[i + 1]
}
replicate <- as.integer(options$replicate)
if (is.na(replicate) || !replicate %in% 1:10) stop("Choose example replication 1 to 10")
if (!options$method %in% c("EM", "QMCEM", "JML", "VAE")) stop("Invalid comparison method")
if (is.null(options$output)) stop("Supply a new external --output directory")
input <- file.path(root, "data/example")
manifest <- jsonlite::fromJSON(file.path(input, "manifest.json"), simplifyVector = FALSE)
if (manifest$operation != "simulation_example_inputs" || manifest$example_replications != 10L ||
    manifest$formal_replications_per_condition != 50L || length(manifest$cases) != 10L) {
  stop("Invalid response-only example manifest")
}
case <- Filter(function(x) x$replicate == replicate, manifest$cases)[[1]]
if (!setequal(names(case$files), c("y.csv", "train.csv", "Q.csv", "Qmatrix.csv"))) {
  stop("Only response and Q files are allowed in the example")
}
folder <- check_case(input, case)
source(file.path(root, "R/estimators.R"))
source(file.path(root, "R/comparison.R"))
if (options$method == "VAE") configure_vae(options$python)
output <- new_output(options$output, root)
y <- as.matrix(utils::read.csv(file.path(folder, "y.csv")))
q <- as.matrix(utils::read.csv(file.path(folder, "Qmatrix.csv")))
seed <- 2025L + replicate
start <- proc.time()[[3]]
fit <- estimate_comparison(y, q, options$method, seed)
utils::write.csv(fit$theta, file.path(output, "theta.csv"), row.names = FALSE)
utils::write.csv(fit$intercept, file.path(output, "intercept.csv"), row.names = FALSE)
write_report(file.path(output, "example.json"), list(
  operation = "response_only_example", case_id = case$case_id, method = options$method,
  seed = seed, seconds = proc.time()[[3]] - start, converged = fit$converged,
  iterations = fit$iterations, parameter_recovery_evaluated = FALSE,
  formal_study_replications = 50L, software = software_versions(),
  input_checksums = lapply(case$files, function(x) x$sha256),
  output_checksums = list(theta.csv = file_record(file.path(output, "theta.csv"))$sha256,
    intercept.csv = file_record(file.path(output, "intercept.csv"))$sha256)))
cat("Completed response-only example:", options$method, case$case_id, "\n")

