# Logical row expressions and terminal reductions for one plain design.
# Names denote stable input slots. No user code is evaluated during lowering.
compile_stage <- function(roots) {
    code <- list()
    keys <- character()
    slots <- character()
    intern <- function(op, left=1L, right=1L, slot="") {
        key <- paste(op,left,right,slot)
        id <- match(key, keys)
        if (!is.na(id)) return(id)
        keys <<- c(keys, key)
        slots <<- c(slots,slot)
        id <- length(keys)
        code[[id]] <<- c(match(op,c("one","input","dot","quad","sub","mul","cross",
                                    "diag","gram","group","total"))-1L,left-1L,right-1L,0L)
        id
    }
    lower <- function(e) {
        if (is.name(e)) return(intern("input",slot=as.character(e)))
        stopifnot(is.call(e))
        op <- as.character(e[[1L]])
        if (op=="(") return(lower(e[[2L]]))
        if (op %in% c("*","-")) {
            a <- lower(e[[2L]])
            b <- lower(e[[3L]])
            return(intern(if(op=="*") "mul" else "sub",a,b))
        }
        if (op=="sum") return(intern("total",lower(e[[2L]])))
        if (op=="colSums" && identical(e[[2L]],quote(D))) return(intern("cross",intern("one")))
        if (!identical(e[[2L]],quote(D))) stop("different design")
        if (op %in% c("%*%","quadratic_diagonal") && is.name(e[[3L]]))
            return(intern(if(op=="%*%") "dot" else "quad",slot=as.character(e[[3L]])))
        if (op=="crossprod" && length(e)==3L && is.null(names(e)))
            return(intern("cross",lower(e[[3L]])))
        if (op=="design_statistic" && identical(e[[3L]],"sum") && identical(e$by,quote(g)))
            return(intern("group",intern("one")))
        if (op %in% c("gram_diagonal","crossprod") && (length(e)==2L || !is.null(e$weights))) {
            w <- if(is.null(e$weights)) intern("one") else lower(e$weights)
            return(intern(if(op=="crossprod") "gram" else "diag",w))
        }
        stop("unsupported")
    }
    take <- vapply(roots,lower,0L)
    ops <- do.call(cbind,code)
    ops[4,take] <- 1L
    list(ops=ops,slots=slots,take=take)
}
run_stage <- function(plan,env,workers,panel=TRUE) {
    data <- lapply(plan$slots,function(s) if(nzchar(s)) env[[s]])
    v <- .Call(XtX:::C_study_query,env$D,plan$ops,data,env$g,env$ng,workers,panel)
    out <- v[plan$take]
    attr(out,"workers") <- attr(v,"workers")
    out
}
