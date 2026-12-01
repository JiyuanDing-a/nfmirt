# Generate the fixed response-level ECPE folds from their seed.
if (.Platform$OS.type == "windows" && !l10n_info()[["UTF-8"]]) {
  suppressWarnings(Sys.setlocale("LC_CTYPE", "English_United States.utf8"))
}
flag <- grep("^--file=", commandArgs(FALSE), value = TRUE)[1]
source(file.path(dirname(sub("^--file=", "", flag)), "strict_cv_common.R"))
args <- commandArgs(TRUE)
root <- file.path(dirname(sub("^--file=", "", flag)), "../..")
settings <- jsonlite::fromJSON(file.path(root, "config/studies.json"))$cross_validation
data <- utils::read.csv(file.path(args[1], "train.csv"))
assigned <- make_person_stratified_folds(
  data, folds = as.integer(settings$folds), seed = as.integer(settings$split_seed)
)
for (fold in seq_len(settings$folds)) validate_outer_fold(assigned, fold)
utils::write.csv(assigned, file.path(args[2], "ecpe_cv_assignments.csv"), row.names = FALSE)
summary <- aggregate(score ~ fold, assigned, function(x) c(N = length(x), Mean = mean(x)))
utils::write.csv(summary, file.path(args[2], "ecpe_cv_fold_summary.csv"), row.names = FALSE)
