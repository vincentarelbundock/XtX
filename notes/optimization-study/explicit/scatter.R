# Complete, finite numeric columns, positive total weight and bounded spread.
# Carry a reference and small offsets separately so merging preserves low bits.
library(XtX)
scatter <- function(X, w) {
    a <- design_fuse({
        origin <- design_statistic(X, "min")
        B <- design_sweep(X, origin)
        A <- cbind(1 + 0 * w, B)
        list(origin = origin, G = crossprod(A, w * A))
    })
    W <- a$G[1, 1]
    stopifnot(is.finite(W), W > 0)
    r <- a$G[-1, 1]
    list(W = W, origin = a$origin, offset = r/W,
         S = a$G[-1, -1, drop = FALSE] - tcrossprod(r/W, r))
}
combine <- function(a, b) {
    W <- a$W + b$W
    delta <- (b$origin - a$origin) + (b$offset - a$offset)
    list(W = W, origin = a$origin, offset = a$offset + delta * (b$W/W),
         S = a$S + b$S + tcrossprod(delta) * (a$W * (b$W/W)))
}
con <- DBI::dbConnect(duckdb::duckdb())
i <- 0:9999
d <- data.frame(x=1e15+i%%8,z=i%%7,w=i%%3+1)
Z <- cbind(i%%8,i%%7)
C <- sweep(Z,2,colSums(Z*d$w)/sum(d$w))
ref <- crossprod(C,C*d$w)
run <- function(rows) {
    DBI::dbWriteTable(con,"d",d[rows,],overwrite=TRUE)
    X <- design_matrix(~0+x+z,con,table="d")
    w <- with(X,w)
    scatter(X,w)
}
full <- run(seq_len(nrow(d)))
merged <- combine(run(which(i%%8 < 4)),run(which(i%%8 >= 4)))
raw <- as.matrix(d[1:2])
s <- colSums(raw*d$w)
naive <- crossprod(raw,raw*d$w) - tcrossprod(s)/sum(d$w)
for (a in list(full,merged)) stopifnot(max(abs(a$S-ref)) < 1e-6)
print(c(raw=max(abs(naive-ref)), shifted=max(abs(full$S-ref)), merged=max(abs(merged$S-ref))))
DBI::dbDisconnect(con)
