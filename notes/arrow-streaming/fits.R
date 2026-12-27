library(XtX)
library(xtx.fit)
arrow::set_cpu_count(1)
options(xtx.threads = 1L)
set.seed(813)
n <- 1000000L
path <- "wide.parquet"
if (!file.exists(path)) {
    d <- as.data.frame(matrix(rnorm(n * 30L), n))
    names(d)[1] <- "y"
    arrow::write_parquet(d, path, chunk_size = 100000L, compression = "snappy")
    rm(d)
}
out <- list()
for (p in c(3L, 29L)) {
    f <- reformulate(paste0("V", 2:(p + 1L)))
    X <- list(sql = design_matrix(f, path, chunk_size = 100000L, engine = "sql"))
    proto <- as.data.frame(setNames(rep(list(double()),p+1L),c("y",paste0("V",2:(p+1L)))))
    X$dataset <- design_matrix(f, arrow::open_dataset(path), prototype = proto, chunk_size = 100000L)
    reader <- arrow::ParquetFileReader$create(path, mmap = FALSE)
    read <- function(i) as.data.frame(reader$ReadRowGroup(i - 1L, column_indices = 0:p))
    X$manual <- design_matrix(f, read, n_chunks = reader$num_row_groups, prototype = read(1L))
    run <- function(x) optimize_xtx(x, "y", method = "reduce")
    ref <- run(X$sql)
    for (i in seq_len(5L)) for (method in sample(names(X))) {
        gc()
        tm <- system.time(z <- run(X[[method]]))[["elapsed"]]
        stopifnot(z$passes == 1L, z$nobs == n)
        err <- max(abs(coef(z) - coef(ref)))
        cov_err <- max(abs(vcov(z) - vcov(ref)))
        stopifnot(err < 1e-9, cov_err < 1e-9)
        out[[length(out)+1L]] <- data.frame(p, method, i, ms = tm*1000, err, cov_err)
    }
}
tab <- do.call(rbind, out)
print(aggregate(ms ~ p + method, tab, median))
write.csv(tab, "fits.csv", row.names = FALSE)
