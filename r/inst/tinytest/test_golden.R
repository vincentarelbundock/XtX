## Golden fixtures shared with the Python package (python/tests/test_golden.py):
## data and results written by inst/golden/make.R as hex floats. At threads =
## 1 this package must reproduce them bit for bit.

dir <- system.file("golden", package = "XtX")
if (!nzchar(dir)) dir <- file.path("..", "golden")
if (!file.exists(file.path(dir, "results.txt"))) exit_file("golden fixtures not found")

hexnum <- function(x) as.numeric(x)  # as.numeric("0x1.8p+1") reads a hex float

dat <- read.table(file.path(dir, "data.txt"), sep = "\t", header = TRUE,
                  colClasses = "character", stringsAsFactors = FALSE)
for (v in c("y", "x", "z", "w")) dat[[v]] <- hexnum(dat[[v]])
dat$f <- factor(dat$f); dat$g <- factor(dat$g); dat$by <- as.integer(dat$by)

cs <- read.table(file.path(dir, "cases.txt"), sep = "\t", quote = "",
                 col.names = c("name", "formula"), stringsAsFactors = FALSE)

lines <- readLines(file.path(dir, "results.txt"))
heads <- seq(1L, length(lines), by = 2L)
res <- list()
for (i in heads) {
    h <- strsplit(lines[i], " ")[[1L]]
    v <- hexnum(strsplit(lines[i + 1L], " ")[[1L]])
    res[[h[2L]]][[h[3L]]] <- matrix(v, as.integer(h[4L]), as.integer(h[5L]))
}

old <- options(xtx.threads = 1L)
expect_equal(XtX:::design_threads(), 1L)

bits <- function(x) matrix(as.numeric(x), nrow = NROW(x))
for (k in seq_len(nrow(cs))) {
    nm <- cs$name[k]
    r <- res[[nm]]
    D <- design_matrix(as.formula(cs$formula[k]), dat)
    info <- paste("case", nm)
    expect_identical(bits(as.matrix(D)), r$X, info = info)
    expect_identical(bits(crossprod(D)), r$xtx, info = info)
    expect_identical(bits(crossprod(D, dat$y)), r$xty, info = info)
    expect_identical(bits(D %*% drop(r$b)), r$xb, info = info)
    expect_identical(bits(quadratic_diagonal(D, r$V)), r$quad, info = info)
    expect_identical(bits(colSums(D)), r$colsums, info = info)
    expect_identical(bits(design_statistic(D, "sum", by = dat$by)), r$gsum, info = info)
    for (pre in c("", "w_")) {
        mo <- design_moments(D, dat$y, if (pre == "w_") dat$w)
        expect_identical(bits(mo$xtx), r[[paste0(pre, "mo_xtx")]], info = info)
        expect_identical(bits(mo$xty), r[[paste0(pre, "mo_xty")]], info = info)
        expect_identical(bits(mo$yty), r[[paste0(pre, "mo_yty")]], info = info)
        expect_identical(bits(mo$tss), r[[paste0(pre, "mo_tss")]], info = info)
    }
}
options(old)
