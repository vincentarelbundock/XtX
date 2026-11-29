# Bar chart of a model-fit benchmark (results/lm.csv, results/glm.csv): the
# median time of each fitter, fastest first, one panel per model; xtx.fit
# and base R in colour, the other packages in grey. A fitter whose
# coefficients differ from base R's is marked, one that stopped with an
# error is listed without a bar. Sourced by fit/lm_xtx.typ and
# fit/glm_xtx.typ when the site is built.
library(ggplot2)
fit_chart <- function(name) {
    xtx_fun <- if (name == "glm") "glm_xtx()" else "lm_xtx()"
    r <- read.csv(file.path("..", "benchmarks", "results", paste0(name, ".csv")), colClasses = "character")
    unit <- c(ns = 1e-6, "µs" = 1e-3, us = 1e-3, ms = 1, s = 1e3, m = 6e4)
    med <- trimws(r$median)
    r$ms <- as.numeric(sub("[^0-9.]+$", "", med)) * unit[sub("^[0-9.]+", "", med)]
    r$who <- ifelse(grepl("_xtx", r$expression), "xtx.fit",
                    ifelse(r$expression %in% c("lm()", "glm()", ".lm.fit()"), "Base R", "Other packages"))
    r$model <- factor(r$model, unique(r$model))
    r$label <- ifelse(is.na(r$ms), "error",
                      paste0(format(signif(r$ms, 3), big.mark = ",", drop0trailing = TRUE, trim = TRUE), " ms",
                             ifelse(r$matches == "TRUE", "", " (differs)")))
    ## fastest first within each panel (an error last)
    r$key <- paste(r$model, r$expression)
    o <- order(r$model, -ifelse(is.na(r$ms), Inf, r$ms))
    r$key <- factor(r$key, r$key[o])
    ggplot(r, aes(ifelse(is.na(ms), 0, ms), key, fill = who)) +
        geom_col(width = 0.7) +
        geom_text(aes(label = label), hjust = -0.1, size = 4, colour = "grey30") +
        facet_wrap(~ model, scales = "free", ncol = 1) +
        scale_y_discrete(labels = setNames(r$expression, r$key)) +
        scale_x_continuous(expand = expansion(mult = c(0, 0.3)), labels = scales::label_comma()) +
        scale_fill_manual(values = c("xtx.fit" = "#18756d", "Base R" = "#ad481e", "Other packages" = "#a9a9a9"),
                          breaks = c("xtx.fit", "Base R", "Other packages")) +
        labs(x = "Median time, milliseconds", y = NULL, fill = NULL,
             caption = paste0("Every fitter at its package defaults, from the formula and the data. Fitters that build a model\n",
                              "frame with na.omit() copy the data even when no value is missing: ", xtx_fun, " skips that copy,\n",
                              "and fixest builds no model frame. Part of the difference on numeric data is that copy.")) +
        theme_minimal(base_size = 15) +
        theme(legend.position = "top", legend.justification = "left",
              panel.grid.major.y = element_blank(), panel.grid.minor = element_blank(),
              panel.spacing = unit(1.5, "lines"),
              strip.text = element_text(face = "bold", hjust = 0),
              axis.text.y = element_text(family = "mono", colour = "grey20"),
              axis.title = element_text(colour = "grey35"),
              plot.caption = element_text(colour = "grey35", hjust = 0, size = 11, lineheight = 1.1),
              plot.caption.position = "plot",
              plot.margin = margin(5.5, 24, 5.5, 5.5))
}
