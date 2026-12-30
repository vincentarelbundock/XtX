## A polynomial is a named list of cell-constant coefficients. Each name
## identifies a product of SQL columns, with "n" for the empty product.
## Plan with unit coefficients, then evaluate with the actual cell rows.
xtx_compressed_graph <- function(nodes, live, roots, result) {
    fail <- function(what) {
        stop("design_fuse(compress = TRUE) cannot compress ", what,
             ". Use compress = FALSE.", call. = FALSE)
    }
    D <- NULL
    X <- 1
    inputs <- groups <- character()
    moments <- "n"
    plan <- TRUE
    bind <- function(d) {
        if (!inherits(d, "xtx_remote") || xtx_is_db(xtx_con(d))) fail("this source (use DuckDB)")
        if (!is.null(d$scale) || length(d$nodes)) fail("a pre-scaled or joined design")
        if (!identical(d$na, "omit")) fail("a design retaining missing rows")
        if (is.null(D)) D <<- d
        if (!identical(D$id, d$id)) fail("multiple designs")
    }
    poly <- function(x) structure(x, class = "xtx_poly")
    ispoly <- function(x) inherits(x, "xtx_poly")
    operand <- function(x) {
        if (ispoly(x)) return(x)
        if (inherits(x, "xtx_remote")) {
            bind(x)
            return(poly(list(n = X)))
        }
        if (xtx_is_column(x)) {
            bind(x$frame)
            if (length(x$sql) != 1L) fail("a matrix column")
            inputs <<- unique(c(inputs, x$sql))
            return(poly(setNames(list(1), paste0("v", match(x$sql, inputs)))))
        }
        if (!plan && (!is.numeric(x) || length(x) != 1L)) fail("a non-scalar row operand")
        poly(list(n = x))
    }
    multiply <- function(a, b) {
        out <- list()
        for (i in names(a)) for (j in names(b)) {
            vars <- unlist(strsplit(c(i, j), ".", fixed = TRUE))
            vars <- sort(vars[vars != "n"])
            if (length(vars) > 32L || length(out) >= 512L) fail("a large polynomial")
            key <- if (length(vars)) paste(vars, collapse = ".") else "n"
            out[[key]] <- if (plan) 1 else (out[[key]] %||% 0) + a[[i]] * b[[j]]
        }
        poly(out)
    }
    total <- function(p) {
        if (plan) {
            moments <<- union(moments, names(p))
            return(NULL)
        }
        Reduce(`+`, lapply(names(p), function(k) p[[k]] * df[[match(k, moments) + length(keys)]]))
    }
    apply_node <- function(node, args) {
        op <- node$op
        a <- args[[1L]]
        b <- if (length(args) > 1L) args[[2L]]
        if (op == "remote_dim") {
            bind(a)
            return(if (!plan) c(sum(df$n), ncol(X)))
        }
        if (op == "crossprod" && (xtx_is_column(a) || ispoly(a))) {
            if (length(args) > 2L || !is.null(args$weights)) fail("crossprod arguments")
            rows <- total(multiply(operand(a), operand(b %||% a)))
            if (plan) return(NULL)
            if (is.matrix(rows)) fail("a matrix row operand")
            return(matrix(sum(rows), 1L, 1L))
        }
        if (op == "%*%" && inherits(a, "xtx_t")) {
            a <- a$design
            op <- "crossprod"
        }
        if (op == "crossprod" && inherits(a, "xtx_groups")) {
            key <- attr(a, "group_cache")$key
            if (is.null(key) || length(key$sql) != 1L || length(args) != 2L) fail("this grouping")
            bind(key$frame)
            groups <<- unique(c(groups, key$sql))
            rows <- total(operand(b))
            if (plan) return(NULL)
            group <- df[[paste0("g", match(key$sql, groups))]]
            if (anyNA(group)) fail("missing cluster keys")
            levels <- unique(group)
            if (xtx_key_rounded(D, key$sql, list(levels))) fail("a cluster key that R rounds")
            levels <- levels[xtx_key_order(list(levels), FALSE)]
            rows <- rowsum(as.matrix(rows), match(group, levels))
            rownames(rows) <- as.character(levels)
            return(rows)
        }
        if (op == "crossprod" && inherits(a, "xtx_remote")) {
            bind(a)
            if (length(args) > 2L || !is.null(args$by)) fail("crossprod arguments")
            response_names <- NULL
            if (is.character(b) && is.null(args$weights)) {
                cols <- xtx_remote_cols(a, b, "y", several = TRUE)
                b <- xtx_column(a, cols$sql)
                response_names <- cols$names
            }
            if (xtx_is_column(b) && length(b$sql) > 1L && is.null(args$weights)) {
                bind(b$frame)
                inputs <<- unique(c(inputs, b$sql))
                rhs <- lapply(match(b$sql, inputs), function(j) {
                    total(poly(setNames(list(1), paste0("v", j))))
                })
                if (plan) return(NULL)
                ans <- crossprod(X, do.call(cbind, rhs))
                colnames(ans) <- response_names %||% b$cn
                return(ans)
            }
            right <- if (!is.null(args$weights)) {
                w <- args$weights
                if (is.character(w)) w <- xtx_column(a, xtx_remote_cols(a, w, "weights")$sql)
                multiply(operand(a), operand(w))
            } else operand(b %||% a)
            rows <- total(right)
            if (plan) return(NULL)
            ans <- crossprod(X, rows)
            if (!is.null(response_names)) colnames(ans) <- response_names
            return(ans)
        }
        if (op == "%*%" && inherits(a, "xtx_remote")) {
            bind(a)
            if (!plan && NCOL(b) != 1L) fail("a non-vector prediction")
            return(poly(list(n = if (plan) 1 else as.vector(X %*% b))))
        }
        row <- function(x) ispoly(x) || inherits(x, c("xtx_remote", "xtx_groups")) || xtx_is_column(x)
        if (any(vapply(args, row, NA))) {
            if (op %in% c("sum", "mean")) {
                if (length(args) > 1L && (is.null(names(args)) ||
                    any(!names(args)[-1L] %in% c("na.rm", "trim")) ||
                    any(vapply(args[-1L], function(x) !isTRUE(x == 0), NA)))) fail(op)
                rows <- total(operand(a))
                if (plan) return(NULL)
                if (is.matrix(rows)) fail("a matrix summary")
                return(sum(rows) / if (op == "mean") sum(df$n) else 1)
            }
            if (op == "*") {
                if (is.character(a) && inherits(b, "xtx_remote"))
                    a <- xtx_column(b, xtx_remote_cols(b, a, "weights")$sql)
                if (is.character(b) && inherits(a, "xtx_remote"))
                    b <- xtx_column(a, xtx_remote_cols(a, b, "weights")$sql)
                return(multiply(operand(a), operand(b)))
            }
            if (op == "/" && is.numeric(b) && length(b) == 1L && is.finite(b) && b != 0)
                return(multiply(operand(a), operand(1 / b)))
            if (op %in% c("+", "-")) {
                left <- operand(if (length(args) == 1L) 0 else a)
                right <- operand(if (length(args) == 1L) a else b)
                out <- list()
                for (k in union(names(left), names(right))) {
                    out[[k]] <- if (plan) 1 else node$fun(left[[k]] %||% 0, right[[k]] %||% 0)
                }
                return(poly(out))
            }
            if (op == "^") {
                if (!is.numeric(b) || length(b) != 1L || !b %in% 0:32) fail("this power")
                p <- operand(a)
                z <- poly(list(n = 1))
                for (i in seq_len(b)) z <- multiply(z, p)
                return(z)
            }
            fail(op)
        }
        if (plan) return(NULL)
        ## Reuse the triangular structure of an ordinary Cholesky factor.
        if (op == "solve" && length(args) == 2L && is.null(names(args))) {
            factor <- node$args[[1L]]
            transposed <- xtx_graph_node(factor) && factor$op == "t"
            if (transposed) factor <- factor$args[[1L]]
            if (xtx_graph_node(factor) && factor$op == "chol" && length(factor$args) == 1L &&
                is.matrix(a) && is.double(a) && is.matrix(b) && is.double(b) &&
                nrow(a) == nrow(b) && all(a[if (transposed) upper.tri(a) else lower.tri(a)] == 0)) {
                ans <- if (transposed) forwardsolve(a, b) else backsolve(a, b)
                dimnames(ans) <- list(colnames(a), colnames(b))
                return(ans)
            }
        }
        do.call(node$fun, args)
    }

    scan <- function() {
        if (is.null(D)) fail("a block without a remote design")
        schema <- xtx_pending_schema(D)
        if (!is.null(schema)) {
            ## Before contrasts exist, use the source variables of the terms.
            ## A numeric response participates in filtering, never grouping.
            kinds <- vapply(schema$vars, function(v) v$kind, "")
            predictors <- which(!names(kinds) %in% schema$response)
            S <- predictors[kinds[predictors] %in% c("factor", "logical")]
            M <- predictors[kinds[predictors] == "numeric"]
            cells <- list(S = S, by = if (length(M)) xtx_sql_vnames(M, 1L, 1L))
        } else {
            cells <- xtx_sql_cells(D)
        }
        gn <- if (length(groups)) paste0("g", seq_along(groups)) else character()
        vn <- if (length(inputs)) paste0("v", seq_along(inputs)) else character()
        keys <<- c(if (length(cells$S)) paste0("__xtx_c", cells$S), cells$by, gn)
        source <- schema %||% D
        if (!is.null(schema)) {
            ## In DuckDB inequality with NaN drops both NULL and NaN in
            ## WHERE. Keep the native key type for simple Parquet columns.
            ok <- vapply(schema$vars, function(v) {
                if (v$kind == "numeric" && is.name(v$expr)) {
                    col <- as.character(v$expr)
                    key <- paste0("s.", xtx_qi(schema, col))
                    if (identical(v$sql, sprintf("CAST(%s AS DOUBLE)", key))) {
                        if (schema$src$types[[col]] == "integer") return(paste(key, "IS NOT NULL"))
                        if (schema$src$types[[col]] == "double") return(paste(key, "<> 'NaN'::DOUBLE"))
                    }
                }
                xtx_remote_var_ok(schema, v)
            }, "", USE.NAMES = FALSE)
            source$filter <- xtx_sql_text(schema, "filter_ok", ok)
        }
        base <- xtx_sql_base(source, setNames(c(inputs, groups), c(vn, gn)), gn)
        sums <- vapply(seq_along(moments)[-1L], function(i) {
            term <- gsub(".", " * ", moments[i], fixed = TRUE)
            sprintf("SUM(%s) AS m%d", term, i)
        }, "")
        valid <- if (length(vn)) sprintf("COUNT(%s) AS valid%d", vn, seq_along(vn))
        limit <- getOption("xtx.remote_compress_max", the$compress_max)
        checkmate::assert_int(limit, lower = 1, upper = .Machine$integer.max)
        fields <- paste(c(keys, "COUNT(*) AS n", sums, valid), collapse = ", ")
        sql <- sprintf("SELECT %s FROM (%s) AS b GROUP BY ALL LIMIT %.0f", fields, base, limit + 1)
        res <- xtx_query(D, sql)
        if (nrow(res) > limit) fail("more cells than xtx.remote_compress_max")
        if (!nrow(res) || !sum(res$n)) fail("an empty design")
        for (i in seq_along(vn)) {
            if (any(res[[paste0("valid", i)]] != res$n)) fail("missing row operands")
        }
        for (i in seq_along(moments)) {
            j <- i + length(keys)
            res[[j]] <- as.numeric(res[[j]])
            if (any(!is.finite(res[[j]]))) fail("non-finite cell moments")
        }
        if (!is.null(schema)) {
            ## The native SQL key can be text even for factor(integer).
            ## Restore its original order before R constructs the contrasts.
            cache <- schema$cache
            cache$cell_levels <- vector("list", length(schema$vars))
            on.exit(cache$cell_levels <- NULL)
            for (j in cells$S) {
                v <- schema$vars[[j]]
                if (v$kind != "factor") next
                x <- unique(res[[paste0("__xtx_c", j)]])
                if (schema$src$types[[v$col]] == "integer") x <- as.integer(x)
                cache$cell_levels[[j]] <- x
            }
            D$p  # resolve while the marginal keys are available
        }
        xtx_remote_set_n(D, sum(res$n))
        xtx_sql_decode(D, res)
    }
    if (!length(live)) return(xtx_graph_value(result))
    keys <- NULL
    for (plan in c(TRUE, FALSE)) {
        values <- vector("list", length(nodes))
        read <- function(x) {
            if (!xtx_graph_node(x)) return(x)
            if (x$done) x$value else values[[x$id]]
        }
        for (i in live) {
            node <- nodes[[i]]
            val <- apply_node(node, lapply(node$args, read))
            if (i %in% roots && ispoly(val)) fail("individual row outputs")
            values[i] <- list(val)
        }
        if (plan) {
            df <- scan()
            X <- xtx_sql_cell_design(D, df)
            if (any(!is.finite(X))) fail("non-finite predictors")
        }
    }
    for (i in live) {
        if (ispoly(values[[i]])) next
        nodes[[i]]$value <- values[[i]]
        nodes[[i]]$done <- TRUE
    }
    xtx_graph_value(result)
}

## The keys of the cells of a grouped scan: S, the factors of the design, and
## `by`, the numeric columns of the base query (xtx_sql_base()).
xtx_sql_cells <- function(D) {
    st <- Filter(function(t) length(t$cols) > 0L, D$sql_terms)
    list(
        S = sort(unique(as.integer(unlist(lapply(st, function(t) t$S))))),
        by = unique(unlist(lapply(st, function(t) t$M)))
    )
}

## The design of the cells (the rows of `res`, a result of the scan).
xtx_sql_cell_design <- function(D, res) {
    ## (each part's contrasts; the numeric columns multiplied in the locale's order, as ever)
    parts <- lapply(Filter(function(t) length(t$cols) > 0L, D$sql_terms), function(Tt) {
        list(
            as.integer(Tt$cols),
            as.integer(Tt$S),
            as.numeric(Tt$strides),
            sort(Tt$M),
            if (is.double(Tt$C)) Tt$C else matrix(as.double(Tt$C), nrow(Tt$C))
        )
    })
    X <- .Call(C_xtx_remote_cell_design, res, parts, D$p)
    dimnames(X) <- list(NULL, D$colnames)
    attr(X, "assign") <- D$assign
    X
}
