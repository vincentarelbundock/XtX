## Exercise remote component metadata and level validation without a database.
library(XtX)
keys <- XtX:::xtx_check_numeric_levels
keys(c("1", "1e+05", "9007199254740993"), "double", "f")
for (k in c("01", "foo", "1.0", "1.7")) {
    for (ty in c("integer", "double"))
        stopifnot(inherits(try(keys(c("1", k), ty, "f"), silent = TRUE), "try-error"))
}
stopifnot(inherits(try(keys(c("100000", "1e+05"), "double", "f"), silent = TRUE), "try-error"))
for (n in c(1L, 35L)) {
    vi <- seq_len(n+2L)
    D <- list(na="pass", cache=new.env(), terms=list(list(index=1L, vars=vi)))
    setup <- list(nterms=1L, count=4L, nlevs=c(rep(0L,n),3L,0L),
                  schema=list(offset=c(0L,length(vi)),slot=vi-1L,selector=rep(1L,length(vi))),
                  columns=c(rep(1L,n),0L,2L))
    setup$contr1[[n+1L]] <- contr.sum(3)
    D$sql_terms <- lapply(1:2, function(i) list(term=1L, cols=1:4, S=n+1L, L=3L,
                                  Mv=vi[-(n+1L)],u=c(rep(1L,n), i)))
    D$sql_comps <- XtX:::xtx_sql_layout(D, setup, D$sql_terms, vi, setup$columns)
    stopifnot(identical(D$sql_comps[[1L]]$kind, c(0L,1L)),
              identical(D$sql_comps[[2L]]$na_cols, 3:4),
              identical(XtX:::xtx_sql_units(D)$u, 0:1))
}
