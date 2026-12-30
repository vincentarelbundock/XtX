## PROTOTYPE: the tile plans of a block from the shared C planner, in place of xtx_graph_tile_plans() and xtx_compile_tiles().
dyn.load(Sys.getenv("PLANR"))
local({
    ns <- asNamespace("XtX"); f <- function(n) get(n, ns)
    arithmetic <- c("+" = 3L, "-" = 4L, "*" = 5L, "/" = 6L, "^" = 7L, exp = 9L, log = 10L, log1p = 11L, expm1 = 12L,
                    sqrt = 13L, abs = 14L, plogis = 15L, sign = 16L, "<" = 17L)
    HOST <- 0L; PRODUCT <- 33L; CROSS <- 34L; GRAM <- 35L; SUM <- 36L
    is_node <- function(x) inherits(x, "xtx_graph_node")
    ## The kind of an operation and its inputs.
    kind <- function(z) {
        op <- z$op; a <- z$args; nm <- names(a)
        if (op == "crossprod" && inherits(a[[1L]], "xtx_matrix")) {
            if (identical(nm, c("x", "weights"))) return(list(GRAM, a))
            if (identical(nm, c("x", "y", "weights")) && identical(a$x, a$y)) return(list(GRAM, a[c(1L, 3L)]))
            if (length(a) == 2L && (is.null(nm) || identical(nm, c("x", "y")))) return(list(CROSS, a))
        } else if (op == "%*%" && length(a) == 2L) return(list(PRODUCT, a))
        else if (op == "sum" && identical(nm, c("", "na.rm")) && isFALSE(a[[2L]])) return(list(SUM, a[1L]))
        else if (op == "-" && length(a) == 1L) return(list(8L, a))
        else if (!is.na(k <- arithmetic[op]) && is.null(nm)) return(list(k, a))
        list(HOST, NULL)
    }
    ## What a value is: its type, whether it has rows, and its shape.
    describe <- function(x) {
        if (inherits(x, "xtx_matrix")) {
            ok <- !f("xtx_is_comb")(x) && nrow(x) && ncol(x) && nrow(x) <= .Machine$integer.max
            return(if (ok) c(1, 2, nrow(x), ncol(x)) else numeric(4L))
        }
        if (is.object(x) || !(is.double(x) || is.integer(x) || is.logical(x)) || (!is.null(dim(x)) && (!is.matrix(x) || ncol(x) != 1L))) return(numeric(4L))
        c(if (is.double(x)) 2 else if (is.integer(x)) 3 else 4, length(x) != 1L || is.matrix(x), length(x), 1)
    }
    new <- function(nodes, stages, roots) {
        if (!isTRUE(getOption("xtx.graph_tiles", TRUE))) return(list())
        outside <- list()
        number <- function(x) {
            if (is_node(x)) return(x$id - 1L)
            for (i in seq_along(outside)) if (identical(outside[[i]], x)) return(-i)
            outside[[length(outside) + 1L]] <<- x
            -length(outside)
        }
        graph <- unlist(lapply(nodes, function(z) {
            k <- if (z$done) list(HOST, NULL) else kind(z)
            inputs <- if (k[[1L]] == HOST) z$deps - 1L else vapply(k[[2L]], number, 1L)
            c(k[[1L]], (z$scan && !z$done) + 2L * (z$id %in% roots) + 4L * z$done, length(inputs), inputs)
        }), use.names = FALSE)
        done <- vapply(nodes, function(z) if (z$done) describe(z$value) else numeric(4L), numeric(4L))
        ans <- .Call("planr", as.integer(graph), as.double(vapply(outside, describe, numeric(4L))), as.double(done))
        value <- function(i) if (i < 0L) outside[[-i]] else nodes[[i + 1L]]$value
        ## The column names of an expression are those of its first operand that has some.
        labels <- function(x) {
            if (!is_node(x)) return(colnames(x))
            if (x$done || x$op == "%*%") return(if (x$done) colnames(x$value))
            for (a in x$args) if (!is.null(l <- labels(a))) return(l)
        }
        lapply(seq_along(ans[[2L]]), function(k) {
            p <- ans[[2L]][[k]]; h <- p[[1L]]
            out <- c(gram = h[1L], rhs = h[2L], value = h[3L]); out <- out[out >= 0L] + 1L
            list(outputs = out, internal = setdiff(which(ans[[3L]] == k - 1L), out), run = function() {
                X <- value(h[4L]); cn <- colnames(X)
                beta <- if (h[5L] != length(nodes)) as.double(value(h[5L]))
                ops <- t(p[[2L]]); ops[, 2:3] <- ops[, 2:3] + 1L
                z <- f("xtx_graph_tile_eval")(X, beta, ops, lapply(p[[3L]], value), h[c(8L, 7L, 9L)] + 1L)
                if (is.null(z)) return(NULL)
                if ("gram" %in% names(out)) dimnames(z$gram) <- list(cn, cn)
                rhs <- nodes[[out[["rhs"]]]]$args[[2L]]
                dimnames(z$rhs) <- list(cn, labels(rhs))
                z
            })
        })
    }
    unlockBinding("xtx_graph_tile_plans", ns); assign("xtx_graph_tile_plans_old", get("xtx_graph_tile_plans", ns), globalenv())
    environment(new) <- environment(); assign("xtx_graph_tile_plans", new, ns); lockBinding("xtx_graph_tile_plans", ns)
})
