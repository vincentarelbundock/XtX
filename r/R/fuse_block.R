## How R reads the code of a design_fuse() block.
##
## A result in a block is a deferred value: an environment. Base functions
## without a method for it would answer about the environment, so a block is
## rewritten before it runs. Only the functions of `xtx_block_table`, which
## record an operation, and the user's helpers, which are rewritten like the
## block, get deferred values. Any other call runs as it is written, outside
## of the recording: the variables that it names are computed first, and it
## sees ordinary values. The rewritten code calls these functions:
##
## - `plain(call, vars)`: `call` as it is, once `vars` are computed;
## - `value(x)`: the value of a deferred result, for `if`, an index, `$`;
## - `record(f, op)(...)`: f(...), recorded also when the deferred value is
##   in an argument that R does not look at to choose a method;
## - `compute(x)`: record `x` and compute it, inside of a plain call;
## - `store(x, target)`: the new part of a list, or of a value;
## - `pick(f, name)`: the version of a function that is only known when the
##   block runs.

## The functions that record, by the way in which R calls them: `itself`
## takes deferred values in any argument; `first` has a method for its first
## argument only; `none` has no method. The planner reads these names (the
## `op` of a node). `scan` are those that sum over rows.
xtx_block_table <- local({
    itself <- c(
        "+", "-", "*", "/", "^", "%%", "%/%", "==", "!=", "<", ">", "<=", ">=", "&", "|", "!",
        "%*%", "crossprod", "cbind", "dim", "nrow", "ncol", "NROW", "NCOL", "dimnames", "rownames", "colnames",
        "is.matrix", "length", "design_statistic",
        "gram_diagonal", "quadratic_diagonal", "design_sweep", "design_compute", "design_explain",
        "identity", "force", "invisible"
    )
    first <- c(
        "abs", "sign", "sqrt", "floor", "ceiling", "trunc", "round", "signif", "exp", "log", "expm1", "log1p", "log2",
        "log10", "cos", "sin", "tan", "cospi", "sinpi", "tanpi", "acos", "asin", "atan", "cosh", "sinh", "tanh",
        "acosh", "asinh", "atanh", "lgamma", "gamma", "digamma", "trigamma", "cumsum", "cumprod", "cummax", "cummin",
        "sum", "min", "max", "range", "prod", "any", "all", "mean", "solve", "chol", "t"
    )
    none <- c(
        "tcrossprod", "colSums", "colMeans", "diag", "drop", "unname", "c", "as.vector", "as.numeric", "as.double"
    )
    kinds <- rep(c("itself", "first", "none"), lengths(list(itself, first, none)))
    names(kinds) <- c(itself, first, none)
    kinds
})
xtx_block_scans <- c(
    "sum", "min", "max", "range", "prod", "any", "all", "mean", "colSums", "colMeans"
)
## These record only what a block computed. For any other object (`qr(D)`),
## their methods run outside of the recording.
xtx_block_host <- c("solve", "chol", "diag", "drop", "unname", "c", "as.vector", "as.numeric", "as.double")
xtx_block_homes <- c("base", "stats", "methods", "Matrix", "XtX")

## The syntax of R, which is not looked up.
xtx_block_syntax <- c(
    "{", "(", "if", "for", "while", "repeat", "break", "next", "<-", "=", "<<-", "function", "return", "&&", "||",
    "[", "[[", "$", "@", "::", ":::", "~", "quote", "expression", "missing", "on.exit", "list", "switch", "stop",
    "warning", "Recall"
)

## A function that reads the code of its arguments or its caller sees it as
## the user wrote it: it is not rewritten, and neither are its arguments.
xtx_block_reads <- c(
    "substitute", "match.call", "sys.call", "sys.function", "parent.frame", "UseMethod", "NextMethod",
    "standardGeneric", "eval", "evalq", "Recall", "nargs"
)
xtx_block_opaque <- function(args, body) {
    words <- all.names(body)
    ## (computing an argument in its place would change `missing()` of it)
    any(xtx_block_reads %in% words) || "missing" %in% words && any(vapply(args, is.call, NA))
}

## These find variables that their call does not name.
xtx_block_lookups <- c(
    "get", "get0", "mget", "eval", "evalq", "environment", "parent.frame", "sys.frame", "sys.function", "ls",
    "as.list.environment"
)

## The first line of a rewritten function, which is not rewritten again.
xtx_block_mark <- "rewritten by design_fuse()"
xtx_block_marked <- function(body) as.call(list(quote(`{`), xtx_block_mark, body))

## What to do with a call of `f`, under the name `nm`, in the code of a
## function or a block of the namespace `top`.
xtx_block_kind <- function(f, nm, top) {
    if (is.null(f)) return("plain")
    if (is.name(f)) return("late")
    if (is.primitive(f)) {
        if (nm %in% names(xtx_block_table) && identical(f, get0(nm, envir = baseenv(), mode = "function"))) {
            return(xtx_block_table[[nm]])
        }
        return(if (typeof(f) == "builtin") "values" else "plain")
    }
    if (identical(f, stats::plogis) || identical(f, xtx_plogis)) return("plogis")
    if (identical(f, base::lapply)) return("lapply")
    code <- body(f)
    if (is.call(code) && length(code) == 3L && identical(code[[2L]], xtx_block_mark)) return("itself")
    home <- topenv(environment(f))
    from <- if (isNamespace(home)) getNamespaceName(home) else ""
    ## (an S4 generic is another object than the function that it extends)
    generic <- methods::is(f, "genericFunction")
    if (nm %in% names(xtx_block_table) && from %in% xtx_block_homes &&
        (generic || identical(f, get0(nm, envir = home, mode = "function")))) {
        return(xtx_block_table[[nm]])
    }
    if (generic) return("plain")
    if (from == "XtX" || xtx_block_opaque(formals(f), code)) return("plain")
    if (identical(home, globalenv()) || identical(home, top)) return("helper")
    ## (rbind() and data.frame() name their results after the arguments)
    if (from %in% c("base", "stats") && !nm %in% c("rbind", "cbind")) "values" else "plain"
}

## ---------------------------------------------------------------------------
## The code
## ---------------------------------------------------------------------------

## The parts of a call, without the empty ones (`x[, 1]`).
xtx_block_parts <- function(e) {
    parts <- as.list(e)
    if (length(parts)) parts[!vapply(parts, identical, NA, quote(expr = ))]
}

xtx_block_head <- function(e) if (is.name(e[[1L]])) as.character(e[[1L]]) else ""

## The names of the functions that a piece of code calls or gives to lapply().
xtx_block_calls <- function(e) {
    if (!is.call(e)) return(NULL)
    nm <- xtx_block_head(e)
    if (nm %in% c("~", "quote", "expression", "::", ":::")) return(NULL)
    parts <- xtx_block_parts(e)
    if (nm == "function") parts <- c(xtx_block_parts(e[[2L]]), e[[3L]])
    c(
        if (nzchar(nm) && !nm %in% xtx_block_syntax) nm,
        if (nm == "lapply") unlist(lapply(parts[-1L], function(a) if (is.name(a)) as.character(a))),
        unlist(lapply(if (nzchar(nm) && nm != "function") parts[-1L] else parts, xtx_block_calls))
    )
}

## The variable that `x$a[1] <- v` changes.
xtx_block_root <- function(e) {
    while (is.call(e) && length(e) > 1L) e <- e[[2L]]
    if (is.name(e) || is.character(e)) as.character(e) else ""
}

## The variables that a piece of code assigns, and of these the ones that
## are only ever a function written there, which is rewritten in place.
xtx_block_assigned <- function(e) {
    vars <- funs <- others <- NULL
    walk <- function(e) {
        if (!is.call(e)) return()
        nm <- xtx_block_head(e)
        if (nm %in% c("function", "~", "quote", "expression")) return()
        if (nm %in% c("<-", "=", "<<-") && length(e) == 3L) {
            root <- xtx_block_root(e[[2L]])
            vars <<- c(vars, root)
            v <- e[[3L]]
            written <- !is.call(e[[2L]]) && is.call(v) && identical(v[[1L]], quote(`function`)) &&
                !xtx_block_opaque(v[[2L]], v[[3L]])
            if (written) funs <<- c(funs, root) else others <<- c(others, root)
        }
        if (nm == "for") {
            vars <<- c(vars, as.character(e[[2L]]))
            others <<- c(others, as.character(e[[2L]]))
        }
        for (a in xtx_block_parts(e)) walk(a)
    }
    walk(e)
    list(vars = unique(vars), funs = setdiff(funs, others))
}

## Does the code make a function that is not rewritten?
xtx_block_keeps <- function(e) {
    if (!is.call(e)) return(FALSE)
    if (identical(e[[1L]], quote(`function`))) return(xtx_block_opaque(e[[2L]], e[[3L]]) || xtx_block_keeps(e[[3L]]))
    any(vapply(xtx_block_parts(e), xtx_block_keeps, NA))
}

## The variables of a call that can be deferred: those of `local` that it
## names, also in a string, or all when it can look them up.
xtx_block_vars <- function(e, local) {
    words <- NULL
    walk <- function(e) {
        if (is.call(e) || is.pairlist(e) || is.list(e)) {
            for (a in xtx_block_parts(e)) walk(a)
        } else if (is.name(e) || is.character(e)) {
            words <<- c(words, as.character(e))
        }
    }
    walk(e)
    if (any(xtx_block_lookups %in% words)) return(local)
    c(intersect(words, local), grep("^[.][.]([.]|[0-9]+)$", unique(words), value = TRUE))
}

## Rewrite code. `kinds`: what each name in xtx_block_calls() is. `local`:
## the variables that can be deferred. `funs`: functions of the block.
## `formals`: the arguments of the function whose body it is.
xtx_block_rewrite <- function(e, kinds, local = NULL, funs = NULL, formals = NULL) {
    optional <- names(formals)[vapply(as.list(formals), identical, NA, quote(expr = ))]
    formals <- names(formals)
    a <- xtx_block_assigned(e)
    local <- setdiff(c(local, formals, a$vars), "...")
    ## (a function that stays as it is can use any of the variables)
    everything <- xtx_block_keeps(e)
    vars_of <- function(e) if (everything) union(local, xtx_block_vars(e, local)) else xtx_block_vars(e, local)
    funs <- c(setdiff(funs, c(formals, a$vars)), a$funs)
    value <- function(e) {
        e <- go(e)
        ## (a constant and a variable from outside have a value)
        if (is.call(e) && !identical(e[[1L]], xtx_block_plain) || is.name(e) && as.character(e) %in% local) {
            as.call(list(xtx_block_value, e))
        } else {
            e
        }
    }
    each <- function(e, i, f = go) {
        for (k in i) if (!identical(e[[k]], quote(expr = )) && is.language(e[[k]])) e[[k]] <- f(e[[k]])
        e
    }
    rest <- function(e, from = 2L) if (length(e) >= from) from:length(e)
    plain <- function(e, vars = vars_of(e)) {
        as.call(c(list(xtx_block_plain, e), if (length(vars)) list(vars)))
    }
    ## Does this argument record something worth sharing?
    records <- function(k, e) {
        e <- e[[k]]
        if (!is.call(e)) return(FALSE)
        nm <- xtx_block_head(e)
        if (nm == "(") return(records(2L, e))
        kind <- if (nm %in% funs) "helper" else if (!nm %in% local) kinds[nm]
        isTRUE(kind %in% c("itself", "first", "none", "helper", "plogis", "lapply")) &&
            (length(xtx_block_vars(e, local)) || !all(xtx_block_calls(e) %in% xtx_block_arith))
    }
    assign <- function(e) {
        op <- xtx_block_head(e)
        to <- e[[2L]]
        v <- e[[3L]]
        ## (`e[[3]] <- NULL` would remove the value of `a <- NULL`)
        if (!is.call(to)) {
            v <- go(v)
            e[3L] <- list(if (op == "<<-" && is.language(v)) as.call(list(xtx_block_compute, v)) else v)
            return(e)
        }
        if (op != "<<-" && identical(to[[1L]], quote(names)) && !is.call(to[[2L]])) {
            e[3L] <- list(value(v))
            return(e)
        }
        ## The elements of a list stay deferred.
        part <- op != "<<-" && xtx_block_head(to) %in% c("$", "[[") && length(to) == 3L && !is.call(to[[2L]])
        if (is.language(v)) {
            e[[3L]] <- as.call(c(
                list(xtx_block_store, go(v)),
                if (part) list(as.name(xtx_block_root(to)), identical(to[[1L]], quote(`$`)))
            ))
        }
        vars <- if (part) xtx_block_vars(to[[3L]], local) else vars_of(to)
        out <- plain(e, vars)
        if (part) out$root <- xtx_block_root(to)
        out
    }
    fun <- function(e) {
        ## `function`(formals, body, source)
        args <- e[[2L]]
        if (xtx_block_opaque(args, e[[3L]])) return(plain(e))
        inner <- function(e) xtx_block_rewrite(e, kinds, local, funs, given)
        given <- args
        for (k in seq_along(args)) if (is.call(args[[k]])) args[[k]] <- inner(args[[k]])
        body <- e[[3L]]
        call("function", args, if (is.call(body)) xtx_block_marked(inner(body)) else body)
    }
    index <- function(e) {
        made <- each(each(e, 2L), rest(e, 3L), value)
        ## A data.table reads the code of its index.
        x <- e[[2L]]
        while (is.call(x) && xtx_block_head(x) == "[") x <- x[[2L]]
        code <- vapply(xtx_block_parts(e)[-(1:2)], function(k) is.call(k) && length(all.vars(k)), NA)
        if (!is.name(x) || !any(code)) return(made)
        call("if", call("inherits", x, "data.frame"), plain(e), made)
    }
    ## A call head moved to an argument still needs R's function lookup.
    ## A same-named vector hides a value, but does not hide a function.
    callee <- function(head) {
        if (is.name(head)) as.call(list(base::get, as.character(head), mode = "function")) else head
    }
    ## A call of a function known to be of this kind.
    known <- function(e, kind, nm, given = NULL) {
        ## S4 dispatch can precede Ops.xtx_graph_node. Resolve the other
        ## operand before calling such a method.
        if (kind == "itself" && nm %in% xtx_block_arith && length(e) == 3L && is.null(names(e)) &&
            length(xtx_block_parts(e)) == 3L && !any(vapply(as.list(e)[-1L], identical, NA, quote(...)))) {
            return(as.call(list(xtx_block_ops, callee(e[[1L]]), go(e[[2L]]), go(e[[3L]]))))
        }
        ## Matrix primitives also receive ordinary arrays, which cannot
        ## record through S3 dispatch. Keep extended calls (weights, dots,
        ## missing or reordered arguments) on the original method path.
        if (kind == "itself" && nm %in% c("crossprod", "%*%") && length(e) %in% 2:3 &&
            is.null(names(e)) && !any(vapply(as.list(e)[-1L], identical, NA, quote(...))) &&
            length(xtx_block_parts(e)) == length(e)) {
            e[[1L]] <- callee(e[[1L]])
            if (nm == "crossprod") return(as.call(c(list(xtx_block_cross), as.list(each(e, rest(e))))))
            if (length(e) == 3L) {
                y <- e[[3L]]
                if (is.call(y) && length(y) == 2L && is.null(names(y)) && !identical(y[[2L]], quote(...)) &&
                    !identical(y[[2L]], quote(expr = )) &&
                    (identical(y[[1L]], quote(base::t)) || (identical(y[[1L]], quote(t)) &&
                        !"t" %in% local && isTRUE(kinds["t"] == "first")))) {
                    return(as.call(list(xtx_block_product, e[[1L]], go(e[[2L]]), go(y[[2L]]), callee(y[[1L]]))))
                }
                return(as.call(c(list(xtx_block_product), as.list(each(e, rest(e))))))
            }
        }
        if (kind == "itself" || kind == "helper") return(each(e, rest(e)))
        if (kind == "plogis") {
            e[[1L]] <- xtx_plogis
            return(each(e, rest(e)))
        }
        if (kind == "first" && length(e) == 2L && !nm %in% xtx_block_host && !identical(e[[2L]], quote(...))) {
            return(each(e, 2L))
        }
        ## solve(a, b) in a function whose argument `b` can be missing
        for (k in rest(e, 3L)) {
            if (is.name(e[[k]]) && as.character(e[[k]]) %in% setdiff(optional, given)) {
                without <- known(as.call(as.list(e)[-k]), kind, nm, given)
                return(call("if", call("missing", e[[k]]), without, known(e, kind, nm, c(given, as.character(e[[k]])))))
            }
        }
        as.call(c(list(as.call(list(xtx_block_record, callee(e[[1L]]), nm))), as.list(each(e, rest(e)))[-1L]))
    }
    go <- function(e) {
        if (!is.call(e)) return(e)
        nm <- xtx_block_head(e)
        head <- e[[1L]]
        if (!nzchar(nm)) {
            ## stats::plogis(x). (The tests call the planner itself.)
            if (is.call(head) && length(head) == 3L && xtx_block_head(head) %in% c("::", ":::")) {
                if (identical(head[[1L]], quote(`:::`)) && identical(head[[2L]], quote(XtX))) return(each(e, rest(e)))
                nm <- as.character(head[[3L]])
                f <- tryCatch(eval(head, baseenv()), error = function(e) NULL)
                kind <- if (is.function(f)) xtx_block_kind(f, nm, NULL) else "plain"
                if (kind %in% c("itself", "first", "none", "plogis")) return(known(e, kind, nm))
            }
            return(plain(e))
        }
        if (nm %in% xtx_block_syntax) {
            return(switch(nm,
                `<-` = , `=` = , `<<-` = assign(e),
                `if` = each(each(e, 2L, value), rest(e, 3L)),
                `while` = as.call(list(xtx_block_loop, each(each(e, 2L, value), rest(e, 3L)))),
                `for` = as.call(list(xtx_block_loop, each(each(e, 3L, value), 4L))),
                `repeat` = as.call(list(xtx_block_loop, each(e, 2L))),
                `&&` = , `||` = , stop = , warning = each(e, rest(e), value),
                switch = each(each(e, 2L, value), rest(e, 3L)),
                `$` = , `@` = each(e, 2L, value),
                `[[` = each(e, rest(e), value),
                `[` = index(e),
                `function` = fun(e),
                `::` = , `:::` = , `~` = , quote = , expression = , missing = e,
                Recall = plain(e),
                each(e, rest(e))
            ))
        }
        if (nm %in% funs) return(each(e, rest(e)))
        if (nm %in% local || kinds[[nm]] == "late") {
            ## (a variable that can also be the name of a function)
            f <- as.call(list(xtx_block_pick, nm))
            made <- each(e, rest(e))
            made[[1L]] <- quote(f)
            return(as.call(list(
                quote(`if`), as.call(list(xtx_block_pick, nm, TRUE)),
                as.call(c(f, as.list(made)[-1L])), plain(e)
            )))
        }
        kind <- kinds[[nm]]
        if (kind %in% c("itself", "first", "none", "helper", "plogis")) return(known(e, kind, nm))
        if (kind == "lapply" && length(e) >= 3L && is.null(names(e))) {
            f <- e[[3L]]
            if (is.call(f) && identical(f[[1L]], quote(`function`)) && !xtx_block_opaque(f[[2L]], f[[3L]])) {
                return(each(each(e, 2L, value), rest(e, 3L)))
            }
            if (is.name(f) && !as.character(f) %in% local && kinds[[as.character(f)]] %in% c("itself", "helper")) {
                return(each(each(e, 2L, value), rest(e, 4L)))
            }
        }
        if (kind %in% c("values", "lapply")) {
            i <- Filter(function(k) records(k, e), rest(e))
            if (length(i)) {
                vars <- vars_of(as.list(e)[-c(1L, i)])
                return(plain(each(e, i, function(a) as.call(list(xtx_block_compute, go(a)))), vars))
            }
            ## (a base function of constants and outside vectors sees no result)
            if (!any(vapply(as.list(e)[-1L], is.language, NA))) return(e)
        }
        plain(e)
    }
    go(e)
}
xtx_block_arith <- names(xtx_block_table)[1:16]

## ---------------------------------------------------------------------------
## The functions of rewritten code
## ---------------------------------------------------------------------------

## Iterations have no common lifetime for their ordinary matrix operands.
## Run host products eagerly in this dynamic scope, including in helpers.
## A nested design_fuse() owns a fresh graph and can still fuse each step.
xtx_block_loop <- function(expr) {
    graph <- xtx_graph_context$current
    if (is.null(graph) || isTRUE(graph$loop)) return(expr)
    graph$loop <- TRUE
    on.exit(graph$loop <- NULL)
    expr
}

xtx_block_ops <- function(f, x, y) {
    if (isS4(x) && xtx_graph_node(y)) y <- xtx_block_run(y)
    if (isS4(y) && xtx_graph_node(x)) x <- xtx_block_run(x)
    f(x, y)
}

xtx_block_plain <- function(call, vars = NULL, root = NULL) {
    G <- xtx_graph_context
    env <- parent.frame()
    dots <- startsWith(as.character(vars), "..")
    if (!is.null(root)) {
        eval(as.name(root), env)
        xtx_block_settle(root, env, lists = FALSE)
    }
    if (length(vars)) {
        ## (is.null(a) reads `a`, and then its operations share their queries)
        code <- substitute(call)
        if (length(code) == 2L && is.name(code[[2L]]) && !identical(code[[2L]], quote(...)) && is.name(code[[1L]]) &&
            typeof(get0(as.character(code[[1L]]), envir = env, mode = "function")) == "builtin") eval(code[[2L]], env)
        xtx_block_settle(vars[!dots], env)
        if (any(dots)) xtx_block_dots(env)
    }
    old <- list(G$current, G$paused)
    if (!is.null(old[[1L]])) {
        on.exit({
            G$current <- old[[1L]]
            G$paused <- old[[2L]]
        })
        G$paused <- old[[1L]]
        G$current <- NULL
    }
    ## (`a$b <- v`: the list can keep a deferred result)
    if (is.null(root)) xtx_block_value(call) else call
}

xtx_block_value <- function(x) if (xtx_graph_node(x)) xtx_block_run(x) else x

## The values of a result, or of a list of results.
xtx_block_run <- function(x) {
    if (!xtx_graph_node(x) && (!is.list(x) || is.object(x))) return(x)
    G <- xtx_graph_context
    graph <- G$current %||% G$paused
    if (is.null(graph)) design_compute(x) else xtx_graph_run(graph, x)
}

xtx_block_compute <- function(x) {
    G <- xtx_graph_context
    if (is.null(G$current) && !is.null(G$paused)) {
        G$current <- G$paused
        on.exit(G$current <- NULL)
    }
    xtx_block_run(x)
}

xtx_block_store <- function(x, target = 0, dollar = FALSE) {
    G <- xtx_graph_context
    if (is.null(G$current) && !is.null(G$paused)) {
        G$current <- G$paused
        on.exit(G$current <- NULL)
    }
    force(x)
    if (is.list(target) && !is.object(target) || dollar && is.null(target)) x else xtx_block_run(x)
}

## (A function of `...` alone: an argument of the user can have any name.)
xtx_block_record <- function(f, op) function(...) {
    args <- list(...)
    nodes <- vapply(args, xtx_graph_node, NA)
    if (op == "solve" && any(nodes) && any(vapply(args, isS4, NA))) {
        return(do.call(f, xtx_block_run(args)))
    }
    if (!any(nodes)) {
        G <- xtx_graph_context
        if (op %in% xtx_block_host && !is.null(G$current)) {
            old <- G$current
            G$current <- NULL
            on.exit(G$current <- old)
        }
        return(f(...))
    }
    ## Preserve the main diagonal as one operation for the planner.
    ## Other forms of diag() read the shape and then the elements.
    if (op == "diag" && nodes[1L] &&
        (is.null(names(args)) || names(args)[1L] %in% c("", "x")) &&
        (length(args) == 1L || (length(args) == 2L && identical(names(args)[2L], "names") &&
            (identical(args[[2L]], TRUE) || identical(args[[2L]], FALSE))))) {
        x <- args[[1L]]
        graph <- x$graph
        source <- if (x$op == "t" && xtx_graph_node(x$args[[1L]])) x$args[[1L]] else x
        kind <- xtx_plan_records(graph)[[source$id]][1L]
        if (!isTRUE(graph$compress) &&
            (kind %in% the$plan$kind[c("right_transpose", "product")] ||
             kind %in% the$plan$kind[c("gram", "cross")] &&
             inherits(source$args[[1L]], c("xtx_matrix", "xtx_t")))) {
            d <- xtx_defer("diag", list(x))
            return(if (identical(args$names, FALSE)) xtx_defer("unname", list(d)) else d)
        }
    }
    if (op == "diag" && nodes[1L] && is.matrix(args[[1L]])) return(f(...))
    if (nodes[1L] && xtx_block_table[[op]] == "first" && !nzchar(names(args)[1L] %||% "")) return(f(...))
    xtx_defer(op, args, op %in% xtx_block_scans)
}

## A function that has a name of a variable of the block: can it record
## (`test`), and its version that does.
xtx_block_pick <- function(nm, test = FALSE) {
    env <- parent.frame()
    f <- get0(nm, envir = env, mode = "function")
    own <- if (is.function(f)) xtx_block_own(f)
    kind <- if (is.null(own)) xtx_block_kind(f, "", topenv(env)) else xtx_block_table[[own]]
    if (test) return(kind %in% c("itself", "first", "none", "helper", "plogis"))
    switch(kind,
        plogis = xtx_plogis,
        helper = xtx_block_helper(f),
        itself = f,
        xtx_block_record(f, own)
    )
}

## The name in the table of a function that has another name here.
xtx_block_own <- function(f) {
    if (is.primitive(f)) {
        nm <- sub('^.*"(.*)"[)]$', "\\1", deparse(f)[1L])
        return(if (nm %in% names(xtx_block_table)) nm)
    }
    home <- topenv(environment(f))
    if (!isNamespace(home) || !getNamespaceName(home) %in% xtx_block_homes) return()
    for (nm in names(xtx_block_table)) {
        if (identical(f, get0(nm, envir = home, mode = "function"))) return(nm)
    }
}

## Compute the deferred variables among `vars`, and leave their values in
## their place. An argument that nothing has used yet is never evaluated: only
## the variables that its code can see are computed. `deep`: also those that
## the values can see. `seen` has the names that were done in each frame,
## since arguments and frames can refer to each other in a circle.
xtx_block_settle <- function(vars, env, lists = TRUE, deep = FALSE, seen = utils::hashtab("identical")) {
    found <- .Call(C_xtx_block_bindings, vars, env, deep)
    for (i in seq_along(found)) {
        at <- found[[i]]
        if (is.null(at)) next
        nm <- vars[[i]]
        if (length(at) > 1L) {
            if (xtx_block_first(nm, at[[1L]], seen)) xtx_block_unused(at[[2L]], at[[3L]], seen)
            next
        }
        x <- get(nm, envir = at[[1L]], inherits = FALSE)
        if ((lists || !is.list(x)) && xtx_block_deferred(x)) {
            x <- xtx_block_run(x)
            base::assign(nm, x, envir = at[[1L]])
        }
        if (deep) xtx_block_release(x, seen)
    }
}

xtx_block_first <- function(nm, env, seen) {
    done <- utils::gethash(seen, env)
    if (nm %in% done) return(FALSE)
    utils::sethash(seen, env, c(nm, done))
    TRUE
}

## Compute what the `code` of an unused argument can see from `env`.
xtx_block_unused <- function(code, env, seen) {
    words <- unique(all.names(code))
    if (any(xtx_block_lookups %in% words)) return(xtx_block_release(env, seen))
    xtx_block_settle(words, env, deep = TRUE, seen = seen)
    if (any(startsWith(words, ".."))) xtx_block_dots(env, seen)
}

## The same for `...`: its deferred elements get their values.
xtx_block_dots <- function(env, seen = utils::hashtab("identical")) {
    while (!"..." %in% names(env)) {
        if (identical(env, emptyenv())) return()
        env <- parent.env(env)
    }
    if (!xtx_block_first("...", env, seen)) return()
    given <- as.list(eval(quote(substitute(list(...))), env))[-1L]
    unused <- .Call(C_xtx_block_given, env)
    late <- FALSE
    for (i in seq_along(given)) {
        if (identical(given[[i]], quote(expr = ))) next
        given[[i]] <- call("...elt", i)
        if (!is.null(unused[[i]])) {
            xtx_block_unused(unused[[i]][[1L]], unused[[i]][[2L]], seen)
            next
        }
        x <- eval(given[[i]], env)
        if (xtx_block_deferred(x)) {
            late <- TRUE
            x <- given[[i]] <- xtx_block_run(x)
        }
        xtx_block_release(x, seen)
    }
    if (!late) return()
    ## (the other elements are still those of the old `...`)
    old <- new.env(parent = baseenv())
    base::assign("...", get("...", envir = env), envir = old)
    base::assign("...", eval(as.call(c(list(function(...) get("...")), given)), old), envir = env)
}

## A function, a formula or an environment in the result of a block outlives
## it, with the variables that it sees: compute those of the block.
xtx_block_release <- function(x, seen) {
    if (isS4(x) || any(startsWith(class(x), "xtx_"))) return()
    env <- if (typeof(x) == "closure") environment(x) else if (is.environment(x)) x else globalenv()
    while (!identical(env, globalenv()) && !isNamespace(env) && !identical(env, emptyenv())) {
        if (!xtx_block_first("", env, seen)) break
        xtx_block_settle(names(env), env, deep = TRUE, seen = seen)
        if ("..." %in% names(env)) xtx_block_dots(env, seen)
        env <- parent.env(env)
    }
    if (is.list(x)) for (v in xtx_block_parts(x)) if (is.recursive(v)) xtx_block_release(v, seen)
    for (v in attributes(x)) if (is.recursive(v)) xtx_block_release(v, seen)
}

xtx_block_deferred <- function(x) {
    xtx_graph_node(x) || is.list(x) && !is.object(x) && any(vapply(x, xtx_block_deferred, NA))
}

## ---------------------------------------------------------------------------
## The rewritten code is kept
## ---------------------------------------------------------------------------

## A loop runs the same block again: the last pieces of code and what they
## became. Functions are compared by what they are, and those of a frame are
## kept without their environment, which can hold data.
xtx_block_cache <- new.env(parent = emptyenv())
xtx_block_cache$entries <- list()

## The rewritten `code`, and the helpers that it calls, with `env` around.
xtx_block_code <- function(code, env, formals = NULL) {
    top <- topenv(env)
    entries <- xtx_block_cache$entries
    for (i in seq_along(entries)) {
        entry <- entries[[i]]
        if (!identical(entry$code, code) || !identical(entry$formals, formals) || !identical(entry$top, top)) next
        funs <- xtx_block_funs(entry$names, env)
        if (!identical(funs, entry$funs)) {
            kinds <- xtx_block_kinds(funs, top)
            if (!identical(kinds, entry$kinds)) next
        }
        if (i > 1L) xtx_block_cache$entries <- c(entries[i], entries[-i])
        entry$funs <- funs
        return(entry)
    }
    names <- as.character(unique(unlist(lapply(c(list(code), xtx_block_parts(formals)), xtx_block_calls))))
    funs <- xtx_block_funs(names, env)
    kinds <- xtx_block_kinds(funs, top)
    entry <- list(code = code, formals = formals, top = top, names = names, kinds = kinds)
    nms <- names(formals)
    entry$made <- xtx_block_rewrite(code, kinds, formals = formals)
    entry$defaults <- as.list(formals)
    for (k in seq_along(formals)) {
        if (is.call(formals[[k]])) entry$defaults[[k]] <- xtx_block_rewrite(formals[[k]], kinds, formals = formals)
    }
    entry$helpers <- names[kinds == "helper"]
    ## (can the block return something that sees its variables?)
    entry$functions <- length(entry$helpers) || any(c("function", "~", "environment") %in% all.names(code))
    entry$free <- setdiff(union(all.vars(code), names[kinds == "late"]), c(nms, "..."))
    keep <- entry
    lasting <- vapply(funs, function(f) {
        is.primitive(f) || is.name(f) || is.function(f) && (isNamespace(environment(f)) || identical(environment(f), globalenv()))
    }, NA)
    if (all(lasting)) keep$funs <- funs
    ## (code made by another function can have data in it)
    if (utils::object.size(code) < 1e6) xtx_block_cache$entries <- c(list(keep), utils::head(entries, 63L))
    entry$funs <- funs
    entry
}

## The functions with these names. An argument of a function around the code
## (`function(link) design_fuse({ link(eta) })`) is not looked at, since the
## code may never use it: a name stands for it.
xtx_block_funs <- function(names, env) {
    late <- NULL
    rest <- names
    frame <- env
    while (length(rest) && !identical(frame, globalenv()) && !isNamespace(frame) && !identical(frame, emptyenv())) {
        there <- rest[match(rest, names(frame), 0L) > 0L]
        if (length(there)) {
            given <- as.list(eval(call("substitute", as.call(lapply(there, as.name))), frame))
            code <- vapply(given, function(x) typeof(x) %in% c("language", "symbol") && nzchar(as.character(x)[1L]), NA)
            late <- c(late, there[code])
            rest <- setdiff(rest, there[code | vapply(given, is.function, NA)])
        }
        frame <- parent.env(frame)
    }
    if (is.null(late)) {
        return(mget(names, envir = env, mode = "function", ifnotfound = list(NULL), inherits = TRUE))
    }
    funs <- rep(list(quote(late)), length(names))
    names(funs) <- names
    known <- setdiff(names, late)
    funs[known] <- mget(known, envir = env, mode = "function", ifnotfound = list(NULL), inherits = TRUE)
    funs
}

xtx_block_kinds <- function(funs, top) {
    vapply(names(funs), function(nm) xtx_block_kind(funs[[nm]], nm, top), "")
}

## Where rewritten code finds the helpers: between it and `env`. An argument
## of the function around a block that nothing has used yet is evaluated
## when the block needs it, as outside of the block.
xtx_block_scope <- function(entry, env) {
    scope <- env
    for (nm in entry$helpers) {
        if (identical(scope, env)) scope <- new.env(hash = FALSE, parent = env)
        xtx_block_later(nm, xtx_block_helper, entry$funs[[nm]], NULL, scope)
    }
    free <- entry$free
    frame <- env
    while (length(free) && !identical(frame, globalenv()) && !isNamespace(frame) && !identical(frame, emptyenv())) {
        there <- match(free, names(frame), 0L) > 0L
        if (any(there)) {
            ## (substitute() gives the code of an argument, and other values)
            given <- as.list(eval(call("substitute", as.call(lapply(free[there], as.name))), frame))
            for (i in seq_along(given)) {
                if (!is.language(given[[i]]) || identical(given[[i]], quote(expr = ))) next
                if (identical(scope, env)) scope <- new.env(hash = FALSE, parent = env)
                xtx_block_later(free[there][i], xtx_block_apart, free[there][i], frame, scope)
            }
            free <- free[!there]
        }
        frame <- parent.env(frame)
    }
    scope
}

xtx_block_later <- function(nm, f, x, env, scope) {
    force(x) # (what follows runs later)
    force(env)
    delayedAssign(nm, if (is.null(env)) f(x) else f(x, env), assign.env = scope)
}

xtx_block_apart <- function(nm, env) {
    G <- xtx_graph_context
    old <- G$current
    G$current <- NULL
    on.exit(G$current <- old)
    get(nm, envir = env)
}

xtx_block_helper <- function(f) {
    code <- body(f)
    args <- formals(f)
    env <- environment(f)
    if (!is.call(code)) return(f)
    entry <- xtx_block_code(code, env, args)
    out <- as.function(c(entry$defaults, list(xtx_block_marked(entry$made))), envir = xtx_block_scope(entry, env))
    own <- attributes(f)
    own$srcref <- NULL
    if (length(own)) attributes(out) <- own
    out
}
