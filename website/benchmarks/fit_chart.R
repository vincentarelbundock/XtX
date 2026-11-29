# Bar chart of a model-fit benchmark (results/lm.csv, results/glm.csv): the
# median time of base R and of xtx.fit, one panel per model. Sourced by the
# pages fit/lm_xtx.typ and fit/glm_xtx.typ when the site is built.
library(ggplot2)
fit_chart <- function(name) {
    r <- read.csv(file.path("..", "benchmarks", "results", paste0(name, ".csv")), colClasses = "character")
    unit <- c(ns = 1e-6, "µs" = 1e-3, us = 1e-3, ms = 1, s = 1e3, m = 6e4)
    med <- trimws(r$median)
    r$ms <- as.numeric(sub("[^0-9.]+$", "", med)) * unit[sub("^[0-9.]+", "", med)]
    r$package <- ifelse(grepl("_xtx", r$expression), "xtx.fit", "Base R")
    r$model <- factor(r$model, unique(r$model))
    r$expression <- factor(r$expression, rev(unique(r$expression)))
    r$label <- paste(format(signif(r$ms, 3), big.mark = ",", drop0trailing = TRUE, trim = TRUE), "ms")
    ggplot(r, aes(ms, expression, fill = package)) +
        geom_col(width = 0.6) +
        geom_text(aes(label = label), hjust = -0.1, size = 4.2, colour = "grey30") +
        facet_wrap(~ model, scales = "free_x", ncol = 1) +
        scale_x_continuous(expand = expansion(mult = c(0, 0.3)), labels = scales::label_comma()) +
        scale_fill_manual(values = c("xtx.fit" = "#18756d", "Base R" = "#ad481e"), guide = "none") +
        labs(x = "Median time, milliseconds", y = NULL) +
        theme_minimal(base_size = 16) +
        theme(panel.grid.major.y = element_blank(), panel.grid.minor = element_blank(),
              panel.spacing = unit(1.5, "lines"),
              strip.text = element_text(face = "bold", hjust = 0),
              axis.text.y = element_text(family = "mono", colour = "grey20"),
              axis.title = element_text(colour = "grey35"))
}
