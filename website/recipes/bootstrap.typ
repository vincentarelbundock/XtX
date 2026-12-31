#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [Bootstrap])
#metadata((title: "Bootstrap")) <website-metadata>

#import "/benchmarks/bench.typ": bench, bench-table, bench-code

#calepin.setup(echo: true, eval: true, results: "verbatim", warning: false, message: false)

#calepin.chunk(echo: false, results: "hide")[
```r
options(width = 200)
```
]

#title()

A bootstrap resample draws $n$ rows with replacement. It is the original rows, each counted as many times as it was drawn, so a replicate is the model fitted with the counts as weights. `update()` on a fit of `lm_xtx()` or `glm_xtx()` refits with new weights on the design the fit kept, without rebuilding it or copying rows.

```r
library(xtx.fit)
set.seed(1)
n <- 1000
d <- data.frame(x = rnorm(n), f = factor(sample(letters[1:5], n, TRUE)))
d$y <- d$x + as.integer(d$f) + rnorm(n)
d$k <- rpois(n, exp(0.3 * d$x))

# one replicate: the coefficients of the model fitted to a resample
boot_once <- function(fit) {
    n <- nobs(fit)
    counts <- tabulate(sample(n, replace = TRUE), n)
    coef(update(fit, weights = counts))
}
```

A replicate gives the coefficients of the model fitted to the resampled rows:

```r
fit <- lm_xtx(y ~ x + f, d)
set.seed(2)
a <- boot_once(fit)
set.seed(2)
b <- coef(lm(y ~ x + f, d[sample(n, replace = TRUE), ]))
all.equal(a, b, check.attributes = FALSE)
```

Bootstrap standard errors from 200 replicates, for a linear model and a Poisson model:

```r
apply(replicate(200, boot_once(fit)), 1, sd)

gfit <- glm_xtx(k ~ x + f, poisson, d)
apply(replicate(200, boot_once(gfit)), 1, sd)
```

The benchmark times one replicate on 200,000 rows and 119 columns, on one thread, on top of the #link("../performance.html#code")[benchmark setup], for a linear model and a Poisson model, each fitted once before timing: the model refitted to the resampled rows, `update()` of the base R fit with the counts as weights, the base R fitter (`lm.wfit()`, `glm.fit()`) on the prebuilt dense matrix with the counts, and `update()` of the `xtx.fit` fit with the counts (in green).

#bench-code("bootstrap")

#calepin.chunk(
  echo: false,
  results: "render",
  fig-width: "100%",
  fig-device-width: 10,
  fig-device-height: 9,
  fig-alt-text: "Bar charts of the median time and the memory allocated by one bootstrap replicate of a linear model and of a Poisson model: refitting on the resampled rows, update() of the base R fit with the counts as weights, the base R fitter on the prebuilt dense matrix, and update() of the xtx.fit fit.",
)[
```r
library(ggplot2)
r <- read.csv("../benchmarks/results/bootstrap.csv", colClasses = "character")
val <- function(x, units) {
    x <- trimws(x)
    as.numeric(sub("[^0-9.]+$", "", x)) * units[sub("^[0-9.]+", "", x)]
}
r$ms <- val(r$median, c(ns = 1e-6, "\u00b5s" = 1e-3, us = 1e-3, ms = 1, s = 1e3))
r$MB <- val(r$mem_alloc, c(B = 2^-20, KB = 2^-10, MB = 1, GB = 2^10))
if (is.null(r$model)) r$model <- "Linear model"
num <- function(v) ifelse(is.na(v), "", format(signif(v, 3), big.mark = ",", drop0trailing = TRUE, trim = TRUE))
long <- rbind(data.frame(model = r$model, method = r$expression, measure = "Median time, ms", value = r$ms),
              data.frame(model = r$model, method = r$expression, measure = "Memory allocated, MB", value = r$MB))
long$label <- num(long$value)
long$key <- factor(paste(long$model, long$method), rev(unique(paste(r$model, r$expression))))
long$panel <- factor(paste0(long$model, "\n", long$measure),
                     as.vector(t(outer(unique(r$model), c("Median time, ms", "Memory allocated, MB"), paste, sep = "\n"))))
long$xtx <- grepl("xtx", long$method)
ggplot(long, aes(ifelse(is.na(value), 0, value), key, fill = xtx)) +
    geom_col(width = 0.7) +
    geom_text(aes(label = label), hjust = -0.12, size = 4, colour = "grey30") +
    facet_wrap(~ panel, ncol = 1, scales = "free") +
    scale_y_discrete(labels = setNames(long$method, long$key)) +
    scale_x_continuous(expand = expansion(mult = c(0, 0.3)), labels = scales::label_comma()) +
    scale_fill_manual(values = c("TRUE" = "#18756d", "FALSE" = "#a9a9a9")) +
    labs(x = NULL, y = NULL) +
    theme_minimal(base_size = 14) +
    theme(legend.position = "none",
          panel.grid.major.y = element_blank(), panel.grid.minor = element_blank(),
          panel.spacing = unit(2, "lines"),
          strip.text = element_text(face = "bold", hjust = 0, lineheight = 1.05),
          axis.text.y = element_text(family = "mono", colour = "grey20"))
```
]
