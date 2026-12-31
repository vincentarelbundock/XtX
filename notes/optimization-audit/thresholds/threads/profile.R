library(XtX)
clock <- microbenchmark::get_nanotime
chunk <- XtX:::xtx_min_chunk_rows
args <- commandArgs(TRUE)
mode <- args[1]
stopifnot(mode %in% c("smoke", "floor", "threads"))
options(xtx.dedup = FALSE)
message("Default ", XtX:::design_threads(), ", max ", XtX:::xtx_max_threads())
if (mode == "floor") {
    grid <- data.frame(request = c(1L, rep(8L, 5)), floor = c(8192, 1, 2048, 8192, 32768, 131072))
    sizes <- c(2048, 4096, 8192, 16383, 16384, 32768, 65535, 65536, 131072, 524288)
} else {
    grid <- data.frame(request = c(1L, 2L, 4L, 8L, 16L), floor = 8192)
    sizes <- c(8192, 65536, 262144, 1048576)
}
if (mode == "threads") grid <- subset(grid, request <= XtX:::xtx_max_threads())
if (mode == "smoke") sizes <- 8192
set.seed(808)
cat("operation,n,p,trial,request,floor,last_choice,calls,us,cpu_us\n")
run <- function(label, p, f) {
    options(xtx.threads = 1L)
    chunk(8192)
    ref <- f(1L)
    for (trial in seq_len(if (mode == "smoke") 1 else 5)) {
        for (j in sample.int(nrow(grid))) {
            nt <- grid$request[j]
            options(xtx.threads = nt)
            chunk(grid$floor[j])
            chunk(-1)
            start <- clock()
            ans <- f(nt)
            warm <- clock() - start
            chosen <- chunk(-1)
            if (trial == 1) stopifnot(isTRUE(all.equal(ans, ref, tolerance = 1e-9)))
            reps <- as.integer(max(1, min(500, ceiling(2000000 / max(1, warm)))))
            cpu <- proc.time()
            start <- clock()
            for (i in seq_len(reps)) f(nt)
            us <- (clock() - start) / reps / 1000
            cpu_us <- sum((proc.time() - cpu)[1:2]) * 1e6 / reps
            cat(label, n, p, trial, nt, grid$floor[j], chosen, reps, us, cpu_us, sep=",")
            cat("\n")
        }
    }
}
for (n in sizes) {
    set.seed(808 + n)
    a <- data.frame(x=rnorm(n), i=sample.int(100L,n,TRUE), b=sample(c(TRUE,FALSE),n,TRUE),
                    g=factor(sample.int(64L,n,TRUE)))
    v <- a$x
    g <- as.integer(a$g)
    w <- runif(n)
    Y <- matrix(rnorm(n * 4), n)
    run("vector", 1, function(nt) .Call(XtX:::C_xtx_fe_gsum,g,64L,v,nt))
    run("four", 4, function(nt) .Call(XtX:::C_xtx_fe_gsum,g,64L,Y,nt))
    D <- design_matrix(~ x*g+i+b,a)
    run("mixed_sum", ncol(D), function(nt) .Call(XtX:::C_xtx_fe_struct_gsum,D,w,list(g),64L,nt))
    run("mixed_gram", ncol(D), function(nt) crossprod(D,weights=w))
    run("mixed_rhs", ncol(D), function(nt) crossprod(D,Y))
    if (mode != "floor") {
        run("fused", ncol(D), function(nt) design_fuse({
            list(xty=crossprod(D,Y),H=crossprod(D,w*D),diag=gram_diagonal(D,w))
        }))
        run("diagonal", ncol(D), function(nt) gram_diagonal(D,w))
        for (p in c(8L, 32L, 96L)) {
            if (p*n > 4e7) next
            A <- design_matrix(~ .,as.data.frame(matrix(rnorm(n*(p-1)),n)))
            run("numeric_gram", p, function(nt) crossprod(A))
        }
    }
}
