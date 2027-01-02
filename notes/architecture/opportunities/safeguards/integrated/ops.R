library(XtX)
stopifnot(startsWith(find.package("XtX"), paste0(Sys.getenv("XTX_EXPECT"),"/")))
options(xtx.threads = as.integer(Sys.getenv("XTX_THREADS")))
n <- 200000L
set.seed(11)
u <- as.double(sample(-20:20, n, TRUE))
data <- data.frame(f=factor(sample.int(100L,n,TRUE)),g=factor(sample.int(30L,n,TRUE)))
now <- microbenchmark::get_nanotime
measure <- function(name, fn) {
    ref <- fn()
    times <- numeric(13)
    for (k in seq_along(times)) {
        start <- now()
        got <- fn()
        times[k] <- (now() - start) / 1e6
        stopifnot(identical(ref,got))
    }
    cat(name,sum(ref),times,"\n")
}
for (label in c("single","cross")) {
    X <- design_matrix(if (label=="single") ~ f else ~ f + g, data)
    measure(paste0(label,"_sum"),function() colSums(X))
    measure(paste0(label,"_gram"),function() crossprod(X))
    measure(paste0(label,"_weighted"),function() crossprod(X,X*u))
    measure(paste0(label,"_score"),function() crossprod(X,u))
}
A <- matrix(as.double(sample(-20:20,n*32L,TRUE)),n)
X <- design_matrix(A)
measure("dense_sum",function() colSums(X))
measure("dense_score",function() crossprod(X,u))
A[seq(2,n,2),] <- -A[seq(1,n,2),]
X <- design_matrix(A)
ones <- rep(1,n)
measure("cancel_sum",function() colSums(X))
measure("cancel_score",function() crossprod(X,ones))
