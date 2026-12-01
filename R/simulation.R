# Fixed fifty-replication studies generated from condition-specific RNG states.

generate_studies <- function(root, options, output) {
  require_package("sn", "2.1.1")
  require_package("mnormt", "2.1.1")
  config <- jsonlite::fromJSON(file.path(root, "config/studies.json"), simplifyVector = FALSE)
  if (config$simulation$replications != 50 || config$study1$replications != 50 || config$study2$replications != 50) {
    stop("Both simulation studies require exactly fifty replications")
  }
  initialization <- jsonlite::fromJSON(file.path(root, config$simulation$condition_states), simplifyVector = FALSE)
  selected <- Filter(function(x) (options$study == "all" || x$study == options$study) &&
    (is.null(options$condition) || x$condition == options$condition), initialization$conditions)
  if (!length(selected)) stop("No simulation conditions selected")
  RNGversion(config$simulation$rng_version)
  records <- list()
  for (condition in selected) {
    assign(".Random.seed", as.integer(unlist(condition$rng_state)), envir = .GlobalEnv)
    for (replicate in seq_len(50L)) {
      values <- if (condition$study == "study1") {
        study1_draw(condition$n, condition$correlation, condition$j, "Mix", condition$setting)
      } else study2_draw(condition$n, condition$j, condition$k, condition$correlation, as.numeric(condition$setting))
      record <- condition
      record$rng_state <- NULL
      record$replicate <- replicate
      record$seed <- replicate
      record$case_id <- record$directory <- paste(condition$condition, replicate, sep = "/")
      folder <- file.path(output, record$directory)
      dir.create(folder, recursive = TRUE)
      for (name in names(values)) utils::write.csv(values[[name]], file.path(folder, name), row.names = FALSE)
      record$files <- setNames(lapply(names(values), function(name) file_record(file.path(folder, name))), names(values))
      records[[length(records) + 1L]] <- record
    }
    cat("Generated 50 datasets:", condition$condition, "\n")
  }
  write_report(file.path(output, "manifest.json"), list(operation = "simulation_inputs", replications = 50L,
    cases = records, initialization_sha256 = file_record(file.path(root, config$simulation$condition_states))$sha256,
    software = software_versions()))
}
