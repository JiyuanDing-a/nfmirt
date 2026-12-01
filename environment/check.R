#!/usr/bin/env Rscript
# Compare installed R package versions with r-packages.csv.

if (.Platform$OS.type == "windows" && !l10n_info()[["UTF-8"]]) {
  suppressWarnings(Sys.setlocale("LC_CTYPE", "English_United States.utf8"))
}
flag <- grep("^--file=", commandArgs(FALSE), value = TRUE)[1]
directory <- dirname(sub("^--file=", "", flag))
expected <- utils::read.csv(file.path(directory, "r-packages.csv"), stringsAsFactors = FALSE)
expected$installed <- vapply(expected$package, function(name) {
  tryCatch(as.character(utils::packageVersion(name)), error = function(e) NA_character_)
}, "")
expected$matched <- mapply(function(actual, target) {
  !is.na(actual) && package_version(actual) == package_version(target)
}, expected$installed, expected$version)
print(expected, row.names = FALSE)
cat("R version:", as.character(getRversion()), "\n")
if (getRversion() != "4.4.0" || !all(expected$matched)) quit(status = 1)
cat("Direct dependency version check passed.\n")
