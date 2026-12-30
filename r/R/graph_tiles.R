## Pair a one-column right hand side with a weighted Gram, a related
## sum or both. Intermediates used elsewhere retain their ordinary values.
xtx_graph_tile_plans <- function(nodes, stages, roots) {
    if (!isTRUE(getOption("xtx.graph_tiles", TRUE))) return(list())
    live <- which(stages >= 0L & !vapply(nodes, function(z) z$done, NA))
    first <- live[stages[live] == 1L]
    products <- first[vapply(nodes[first], function(z) {
        z$op == "crossprod" && length(z$args) >= 2L && inherits(z$args[[1L]], "xtx_matrix")
    }, NA)]
    if (!length(products)) return(list())
    sums <- first[vapply(nodes[first], function(z) {
        z$op == "sum" && identical(names(z$args), c("", "na.rm")) && identical(z$args[[2L]], FALSE)
    }, NA)]
    if (length(products) == 1L && !length(sums)) return(list())
    deps <- function(ids) unlist(lapply(nodes[ids], function(z) z$deps), use.names = FALSE) %||% integer()
    uses <- tabulate(c(roots, deps(live)), length(nodes))
    ## Only stage-zero arithmetic can be inlined. No evaluating earlier
    ## reductions to obtain coefficients, and no replacing cached values.
    closure <- function(ids) {
        found <- integer()
        repeat {
            ids <- setdiff(deps(ids), found)
            if (!length(ids)) return(found)
            if (any(stages[ids] != 0L) || any(!ids %in% live)) return(NULL)
            found <- c(found, ids)
            if (length(found) > 128L) return(NULL)
        }
    }
    sum_inputs <- lapply(sums, closure)
    plans <- list()
    taken <- integer()
    ## Prefer a full pair over a gradient alone. A scalar reduction is
    ## related only when it shares a row expression with the products.
    candidate <- function(b, a = NULL, weight = NULL, explicit = FALSE) {
        rhs <- nodes[[b]]$args
        X <- rhs[[1L]]
        if (length(rhs) != 2L || !(is.null(names(rhs)) || identical(names(rhs), c("x", "y")))) return(NULL)
        if (is.null(a) && !xtx_graph_node(rhs[[2L]])) return(NULL)
        if (!nrow(X) || !ncol(X) || nrow(X) > .Machine$integer.max || xtx_is_comb(X)) return(NULL)
        if (!is.null(a) && (is.null(weight) || !identical(X, nodes[[a]]$args[[1L]]))) return(NULL)
        outputs <- c(gram = a, rhs = b)
        internal <- closure(outputs)
        if (is.null(internal)) return(NULL)
        related <- sums[!sums %in% taken & vapply(sum_inputs, function(ids) any(ids %in% internal), NA)]
        if (length(related) == 1L) {
            outputs <- c(outputs, value = related)
            internal <- closure(outputs)
            if (is.null(internal)) return(NULL)
        } else if (is.null(a)) return(NULL)
        if (any(internal %in% taken) ||
            any(uses[internal] != tabulate(deps(c(outputs, internal)), length(nodes))[internal])) return(NULL)
        value <- if ("value" %in% names(outputs)) nodes[[outputs["value"]]]$args[[1L]]
        run <- xtx_compile_tiles(X, weight, rhs[[2L]], value, explicit)
        if (is.null(run)) return(NULL)
        plans[[length(plans) + 1L]] <<- list(outputs = outputs, internal = internal, run = run)
        taken <<- c(taken, outputs, internal)
        TRUE
    }
    if (length(products) > 1L) for (a in products) {
        if (a %in% taken) next
        arg <- nodes[[a]]$args
        X <- arg[[1L]]
        scale <- NULL
        if (identical(names(arg), c("x", "weights")) ||
            (identical(names(arg), c("x", "y", "weights")) && identical(X, arg$y))) {
            weight <- arg$weights
        } else {
            if (length(arg) != 2L || !(is.null(names(arg)) || identical(names(arg), c("x", "y")))) next
            scale <- arg[[2L]]
            if (!xtx_graph_node(scale) || scale$op != "*" || length(scale$args) != 2L) next
            side <- which(vapply(scale$args, identical, NA, X))
            if (length(side) != 1L) next
            weight <- scale$args[[3L - side]]
        }
        for (b in setdiff(products, c(a, taken))) {
            if (isTRUE(candidate(b, a, weight, is.null(scale)))) break
        }
    }
    if (length(setdiff(sums, taken))) {
        for (b in setdiff(products, taken)) candidate(b)
    }
    plans
}

## The instruction numbers are shared with XTX_EXPR_* in xtx_core.h.
## Inputs are referenced without reading row values until
## execution. A vector and a one-column matrix have the same tile layout.
xtx_compile_tiles <- function(X, weight, rhs, value, explicit) {
    binary <- c("+" = 3L, "-" = 4L, "*" = 5L, "/" = 6L, "^" = 7L, "<" = 17L)
    unary <- c("-" = 8L, exp = 9L, log = 10L, log1p = 11L, expm1 = 12L, sqrt = 13L,
               abs = 14L, plogis = 15L, sign = 16L)
    n <- nrow(X)
    code <- matrix(0L, 128L, 3L)
    count <- 0L
    beta <- NULL
    inputs <- list()
    memo <- new.env(parent = emptyenv())
    emit <- function(op, a = 0L, b = 0L, len = n, integer = FALSE, dn = NULL) {
        if (count == 128L) return(NULL)
        count <<- count + 1L
        code[count, ] <<- c(op, a, b)
        list(id = count, len = len, integer = integer, logical = op == 17L, dn = dn)
    }
    plain <- function(x) {
        !is.object(x) && (is.double(x) || is.integer(x) || is.logical(x)) &&
            (is.null(dim(x)) || (is.matrix(x) && ncol(x) == 1L))
    }
    compile <- function(x) {
        if (!xtx_graph_node(x)) {
            if (!plain(x) || !length(x) %in% c(1L, n) || (is.matrix(x) && length(x) != n)) return(NULL)
            inputs[[length(inputs) + 1L]] <<- x
            return(emit(2L, length(inputs), len = length(x), integer = !is.double(x), dn = dimnames(x)))
        }
        key <- as.character(x$id)
        if (!is.null(memo[[key]])) return(memo[[key]])
        args <- x$args
        op <- x$op
        if (op == "%*%" && length(args) == 2L && identical(args[[1L]], X)) {
            b <- args[[2L]]
            if (!plain(b) || is.logical(b) || length(b) != ncol(X) || (!is.null(beta) && !identical(beta, b))) return(NULL)
            beta <<- b
            result <- emit(1L)
        } else if (length(args) == 1L && op %in% names(unary)) {
            a <- compile(args[[1L]])
            if (is.null(a)) return(NULL)
            result <- emit(unary[[op]], a$id, len = a$len, integer = a$integer && op %in% c("-", "abs"), dn = a$dn)
        } else if (length(args) == 2L && op %in% names(binary)) {
            a <- compile(args[[1L]])
            if (is.null(a)) return(NULL)
            b <- compile(args[[2L]])
            ## R integer arithmetic may overflow with a warning.
            if (is.null(b) || (a$integer && b$integer && op %in% c("+", "-", "*"))) return(NULL)
            result <- emit(binary[[op]], a$id, b$id, max(a$len, b$len),
                           integer = op == "<", dn = a$dn %||% b$dn)
        } else return(NULL)
        memo[[key]] <- result
        result
    }
    ## A logical response or row scale is invalid as a direct operand,
    ## but valid inside arithmetic such as y - mu.
    if (is.logical(rhs) || (!explicit && is.logical(weight))) return(NULL)
    w <- if (!is.null(weight)) compile(weight)
    if (!is.null(weight) && (is.null(w) || (explicit && w$len != n) || (!explicit && w$logical))) return(NULL)
    y <- compile(rhs)
    if (is.null(y) || y$logical || y$len != n) return(NULL)
    v <- if (!is.null(value)) compile(value)
    if (!is.null(value) && (is.null(v) || (v$integer && !v$logical) || v$len != n)) return(NULL)
    ops <- code[seq_len(count), , drop = FALSE]
    output <- c(w$id %||% 0L, y$id, v$id %||% 0L)
    function() {
        ans <- xtx_graph_tile_eval(X, if (!is.null(beta)) as.double(beta), ops, inputs, output)
        if (is.null(ans)) return(NULL)
        cn <- colnames(X)
        if (!is.null(w)) dimnames(ans$gram) <- list(cn, cn)
        if (isTRUE(v$logical)) ans$value <- as.integer(ans$value)
        dimnames(ans$rhs) <- list(cn, y$dn[[2L]])
        ans
    }
}
