# Shared input validation, output protection, and software records.

require_package <- function(name, version = NULL) {
  if (!requireNamespace(name, quietly = TRUE)) stop("Missing R package: ", name)
  if (!is.null(version) && as.character(utils::packageVersion(name)) != version) {
    stop("Required version for ", name, ": ", version)
  }
}

write_report <- function(path, value) {
  jsonlite::write_json(value, path, auto_unbox = TRUE, pretty = TRUE, null = "null", digits = NA)
}

file_record <- function(path) {
  list(sha256 = digest::digest(file = path, algo = "sha256"), bytes = file.info(path)$size)
}

new_output <- function(path, root) {
  path <- normalizePath(path, winslash = "/", mustWork = FALSE)
  root <- normalizePath(root, winslash = "/", mustWork = TRUE)
  if (path == root || startsWith(path, paste0(root, "/"))) {
    stop("Save generated data and results outside the source project")
  }
  if (file.exists(path) || dir.exists(path)) stop("Output already exists: ", path)
  if (!dir.create(path, recursive = TRUE)) stop("Cannot create output: ", path)
  path
}

software_versions <- function() {
  packages <- c("jsonlite", "digest", "sn", "mnormt", "mirt", "MASS", "ML2Pvae",
                "keras", "tensorflow", "reticulate", "tfprobability", "GDINA")
  versions <- setNames(lapply(packages, function(name) {
    tryCatch(as.character(utils::packageVersion(name)), error = function(e) NULL)
  }), packages)
  backend <- if ("tensorflow" %in% loadedNamespaces() && reticulate::py_available(initialize = FALSE)) {
    setNames(lapply(c("numpy", "tensorflow", "keras", "tensorflow_probability"), function(name) {
      reticulate::py_to_r(reticulate::import(name, convert = FALSE)$`__version__`)
    }), c("numpy", "tensorflow", "keras", "tensorflow_probability"))
  } else NULL
  list(R = as.character(getRversion()), packages = versions, python_backend = backend)
}

read_inputs <- function(directory) {
  manifest <- jsonlite::fromJSON(file.path(directory, "manifest.json"), simplifyVector = FALSE)
  if (identical(manifest$dataset, "ECPE")) return(list(manifest))
  cases <- manifest$cases
  if (!identical(manifest$operation, "simulation_inputs") ||
      is.null(manifest$replications) || manifest$replications != 50 || !length(cases)) {
    stop("Expected fixed fifty-replication simulation inputs or ECPE inputs")
  }
  conditions <- vapply(cases, function(x) x$condition, "")
  for (condition in unique(conditions)) {
    replications <- vapply(cases[conditions == condition], function(x) as.integer(x$replicate), 0L)
    if (!identical(sort(replications), 1:50)) {
      stop("Each prepared condition must contain exactly fifty datasets")
    }
  }
  cases
}

check_case <- function(directory, case) {
  base <- normalizePath(directory, winslash = "/", mustWork = TRUE)
  folder <- normalizePath(file.path(base, case$directory), winslash = "/", mustWork = TRUE)
  if (folder != base && !startsWith(folder, paste0(base, "/"))) stop("Invalid case path")
  for (name in names(case$files)) {
    if (basename(name) != name || file_record(file.path(folder, name))$sha256 != case$files[[name]]$sha256) {
      stop("Input checksum mismatch: ", name)
    }
  }
  folder
}
