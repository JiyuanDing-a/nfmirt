# Create PNG boxplots from simulation RMSE and Bias summaries.

plot_simulations <- function(input, output) {
  require_package("ggplot2", "4.0.3")
  metadata <- jsonlite::fromJSON(file.path(input, "summary.json"))
  if (!isTRUE(metadata$complete)) stop("Publication figures require a complete fifty-replication summary")
  values <- utils::read.csv(file.path(input, "replication_metrics.csv"))
  values$method <- factor(values$method, levels = c("EM", "QMCEM", "JML", "VAE", "NFMIRT"))
  for (study in unique(values$study)) {
    selected <- values[values$study == study, ]
    columns <- if (study == "study1") c("theta_rmse", "theta_bias", "d_rmse", "d_bias") else c("theta_rmse", "theta_bias")
    for (metric in columns) {
      selected$value <- selected[[metric]]
      figure <- ggplot2::ggplot(selected, ggplot2::aes(x = method, y = value, fill = method)) +
        ggplot2::geom_boxplot(outlier.size = 0.5) + ggplot2::facet_wrap(~condition, ncol = 4, scales = "free_y") +
        ggplot2::theme_bw(base_size = 10) + ggplot2::theme(legend.position = "none") + ggplot2::labs(x = NULL, y = metric)
      ggplot2::ggsave(file.path(output, paste0(study, "_", metric, ".png")), figure,
        width = 14, height = if (study == "study1") 18 else 5, dpi = 300)
    }
  }
}
