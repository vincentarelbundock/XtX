## Benchmark designs: the four kinds of data of the performance page
## (website/benchmarks/datasets.R: many factors, mixed, few factors, numeric
## only), plus one rank-deficient design. n rows; data built for one design
## at a time. `width` is the number of columns, given by run.sh to name the
## design; it is checked against the matrix.
local({
    here <- dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)))
    sys.source(file.path(here, "..", "..", "website", "benchmarks", "datasets.R"), envir = globalenv())
})
family_names <- c(setNames(names(datasets), vapply(datasets, `[[`, "", "key")),
                  aliased = "Aliased columns")

make_data <- function(family, width, n) {
    set.seed(1)
    if (family == "aliased") {
        ## y ~ x + f1 * f3 (12 x 4 levels) with empty cells: 49 columns,
        ## 6 aliased
        d <- data.frame(x = rnorm(n))
        d$f1 <- factor(sample(sprintf("a%02d", 1:12), n, TRUE))
        d$f3 <- factor(sample(1:4, n, TRUE))
        d$f3[d$f1 %in% c("a01", "a02")] <- "1"
        fo <- y ~ x + f1 * f3
    } else {
        spec <- datasets[[family_names[[family]]]]
        d <- spec$make(n)
        fo <- spec$f
    }
    d$y <- rnorm(n)
    environment(fo) <- globalenv()
    stopifnot(ncol(model.matrix(fo, d[1:2, ])) == width)
    list(data = d, formula = fo)
}
