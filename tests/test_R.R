# Check R sources, Q-matrix dimensions, and simulation input manifests.
if (.Platform$OS.type == "windows") suppressWarnings(Sys.setlocale("LC_CTYPE", "English_United States.utf8"))
source("R/generate.R")
source("R/estimators.R")
stopifnot(identical(dim(make_q(30, 3, "Mix")), c(30L, 3L)))
stopifnot(identical(dim(make_q(50, 5, "Mix")), c(50L, 5L)))
stopifnot(all(rowSums(make_q(30, 3, "Ind")) == 1))
for (path in list.files("R", pattern = "\\.R$", recursive = TRUE, full.names = TRUE)) parse(path)
for (path in list.files("scripts", pattern = "\\.R$", recursive = TRUE, full.names = TRUE)) parse(path)
cat("R source checks passed.\n")

if (requireNamespace("jsonlite", quietly = TRUE)) {
  source("R/common.R")
  directory <- tempfile("fixed-study-")
  dir.create(directory)
  cases <- lapply(1:50, function(i) list(condition = "synthetic", replicate = i))
  write_manifest <- function(n, replications = 50L) {
    jsonlite::write_json(list(operation = "simulation_inputs", replications = replications,
      cases = cases[seq_len(n)]), file.path(directory, "manifest.json"), auto_unbox = TRUE)
  }
  write_manifest(50)
  stopifnot(length(read_inputs(directory)) == 50L)
  for (n in c(10L, 30L, 49L)) {
    write_manifest(n)
    stopifnot(inherits(try(read_inputs(directory), silent = TRUE), "try-error"))
  }
  write_manifest(30, 30L)
  stopifnot(inherits(try(read_inputs(directory), silent = TRUE), "try-error"))
  unlink(file.path(directory, "manifest.json"))
  unlink(directory)
  cat("R fifty-replication manifest checks passed.\n")
} else cat("R manifest tests skipped: jsonlite is not installed.\n")
