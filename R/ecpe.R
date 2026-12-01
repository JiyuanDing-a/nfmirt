# Fit GDINA and compare baseline item logits with estimated item intercepts.

analyze_ecpe <- function(root, options, output) {
  require_package("GDINA", "2.9.3")
  input <- file.path(root, "data/ecpe")
  case <- read_inputs(input)[[1]]
  folder <- check_case(input, case)
  y <- as.matrix(utils::read.csv(file.path(folder, "y.csv")))
  q <- as.matrix(utils::read.csv(file.path(folder, "Qmatrix.csv")))
  roots <- strsplit(options$results, ";", fixed = TRUE)[[1]]
  methods <- c("EM", "QMCEM", "JML", "VAE", "NFMIRT")
  parameters <- setNames(lapply(methods, function(method) {
    candidates <- file.path(roots, "ECPE/1", method)
    candidates <- candidates[file.exists(file.path(candidates, "fit.json"))]
    if (length(candidates) != 1L) stop("Supply exactly one fresh ECPE fit for ", method)
    record <- jsonlite::fromJSON(file.path(candidates, "fit.json"), simplifyVector = FALSE)
    expected <- lapply(case$files, function(x) x$sha256)
    if (record$status != "completed" || record$case_id != "ECPE/1" || record$method != method ||
        !identical(record$input_checksums, expected)) stop("Invalid ECPE estimation metadata")
    for (name in c("theta.csv", "intercept.csv")) {
      if (file_record(file.path(candidates, name))$sha256 != record$output_checksums[[name]]) stop("Parameter checksum mismatch")
    }
    as.matrix(utils::read.csv(file.path(candidates, "intercept.csv")))
  }), methods)
  set.seed(2026)
  fitted <- GDINA::GDINA(dat = y, Q = q, model = "GDINA", control = list(maxitr = 2000, conv.crit = 1e-4))
  baseline <- vapply(stats::coef(fitted, "itemprob"), function(x) x[1], 0)
  baseline <- qlogis(pmax(pmin(baseline, 1 - 1e-4), 1e-4))
  comparison <- data.frame(Item = seq_len(ncol(y)), GDINA_ref = baseline)
  for (method in methods) comparison[[method]] <- as.vector(parameters[[method]])
  correlations <- do.call(rbind, lapply(methods, function(method) {
    data.frame(Method = method, Pearson_r = round(cor(comparison[[method]], baseline), 4),
      Spearman_rho = round(cor(comparison[[method]], baseline, method = "spearman"), 4))
  }))
  utils::write.csv(comparison, file.path(output, "gdina_item_comparison.csv"), row.names = FALSE)
  utils::write.csv(correlations, file.path(output, "gdina_item_correlations.csv"), row.names = FALSE)
  saveRDS(fitted, file.path(output, "GDINA_model.rds"))
  write_report(file.path(output, "analysis.json"), list(status = "completed", operation = "ECPE_GDINA_comparison",
    input_checksums = case$files, methods = methods, GDINA_seed = 2026, software = software_versions()))
}
