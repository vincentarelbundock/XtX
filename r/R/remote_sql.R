## The SQL engine of remote designs (see remote.R).
##
## Term t of the design has X_t[i, ] = N_t(i) C_t[F_t(i), ], where F_t(i)
## is the combined level of the factors S_t of the term (the first factor
## varying fastest), N_t(i) the product of its numeric variables, and C_t a
## small matrix with one row per combined level. Then
##
##     (X'WX)[cols_s, cols_t] = C_s' M_st C_t,
##     M_st[a, b] = sum over rows with F_s = a, F_t = b of w N_s N_t,
##
## and M_st is a GROUP BY over the factors of S_s and S_t (their columns as
## stored; levels become codes in R, on the cells). X'Wy and grouped column
## sums are the same with one term. Predictions read each term's C_t beta_t
## at the row's level (xtx_sql_predict()).
##
## C_t comes from the set-up of the prototype design of a few rows
## (xtx_sql_layout()): the contrasts and columns that set-up chose, which
## are exactly those of model.matrix().

## A numeric constant, exactly (the string is parsed with correct rounding).
xtx_sql_double <- function(x) {
    x <- as.double(x)
    s <- ifelse(is.nan(x), "NaN", ifelse(x == Inf, "Infinity", ifelse(x == -Inf, "-Infinity", sprintf("%.17g", x))))
    sprintf("CAST('%s' AS DOUBLE)", s)
}

## A formula may redefine a familiar function, including an operator.
## Translate only the implementation whose semantics the SQL reproduces.
xtx_base_call <- function(fn, env) {
    is.null(env) || identical(
        get0(fn, envir = env, mode = "function", inherits = TRUE),
        get0(fn, envir = baseenv(), mode = "function", inherits = FALSE)
    )
}

## Translate a numeric R expression into SQL over the columns of `s`.
## Returns list(sql = ) or list(reason = ).
xtx_sql_num <- function(expr, types, con, env = NULL) {
    fail <- function(msg) {
        stop(structure(class = c("xtx_untranslatable", "error", "condition"), list(message = msg, call = NULL)))
    }
    unary <- c(exp = "exp", sqrt = "sqrt", abs = "abs")
    ## The domain guards of log and the correction in log1p reuse their
    ## operand. Bind nested guarded expressions once in DuckDB. Each lambda
    ## has only one argument, and its body reads no columns of the source.
    log_sql <- function(v, f, ...) {
        if (!xtx_is_db(con) && grepl("CASE WHEN", v, fixed = TRUE)) {
            return(sprintf("list_transform([%s], lambda xtx_arg: %s)[1]", v, f("xtx_arg", ...)))
        }
        f(v, ...)
    }
    ## a constant base of log(): a number, its negation, Inf or NaN (where no
    ## column has that name, as model.frame() finds them), NA
    const <- function(e) {
        if (is.call(e) && identical(e[[1L]], as.name("-")) && length(e) == 2L && xtx_base_call("-", env)) {
            v <- const(e[[2L]])
            return(if (is.null(v)) NULL else -v)
        }
        if (is.name(e) && as.character(e) %in% c("Inf", "NaN") && is.na(types[as.character(e)])) {
            return(get(as.character(e), baseenv()))
        }
        if ((is.numeric(e) || is.logical(e)) && length(e) == 1L && is.null(attributes(e))) {
            return(as.double(e))
        }
        NULL
    }
    tr <- function(e) {
        if (is.name(e)) {
            nm <- as.character(e)
            ty <- types[nm]
            if (is.na(ty)) {
                fail(sprintf("`%s` is not a column of the remote data", nm))
            }
            if (!ty %in% c("double", "integer", "logical")) {
                fail(sprintf("column `%s` is not numeric", nm))
            }
            return(sprintf("CAST(s.%s AS DOUBLE)", xtx_db_quote(con, nm)))
        }
        if (is.numeric(e) && length(e) == 1L && is.null(attributes(e))) {
            if (is.na(e)) {
                fail("a missing constant")
            }
            return(xtx_sql_double(e))
        }
        if (is.call(e) && !is.name(e[[1L]])) {
            fail(sprintf("%s() has no SQL translation", deparse2(e[[1L]])))
        }
        if (!is.call(e)) {
            fail("an unsupported expression")
        }
        fn <- as.character(e[[1L]])
        if (!xtx_base_call(fn, env)) {
            fail(sprintf("%s() has no SQL translation", fn))
        }
        args <- as.list(e)[-1L]
        an <- names(args)
        nargs <- length(args)
        if (fn == "log") {
            if (nargs < 1L || nargs > 2L) {
                fail("log() with unsupported arguments")
            }
            if (is.null(an)) {
                an <- rep("", nargs)
            }
            if (!all(an %in% c("", "x", "base"))) {
                fail("log() with unsupported arguments")
            }
            ## match the arguments as R would: names first, then positions
            ix <- match("x", an)
            ib <- match("base", an)
            pos <- which(an == "")
            if (is.na(ix)) {
                ix <- pos[1L]
                pos <- pos[-1L]
            }
            if (is.na(ib) && nargs == 2L) {
                ib <- pos[1L]
            }
            if (is.na(ix) || (nargs == 2L && is.na(ib))) fail("log() with unsupported arguments")
            x <- args[[ix]]
            ## as R, also at 0, below, and for any base (xtx_sql_log())
            if (nargs == 1L) {
                return(log_sql(tr(x), xtx_sql_rlog))
            }
            b <- const(args[[ib]])
            if (is.null(b)) {
                fail("log() with a base that is not a number")
            }
            return(log_sql(tr(x), xtx_sql_log, b))
        }
        if (fn %in% c("log2", "log10", "log1p") && nargs == 1L && is.null(an)) {
            v <- tr(args[[1L]])
            if (fn == "log1p") return(log_sql(v, xtx_sql_log1p))
            return(log_sql(v, xtx_sql_log, if (fn == "log2") 2 else 10))
        }
        if (!is.null(an) && any(an != "")) {
            fail(sprintf("%s() with named arguments", fn))
        }
        if (fn %in% c("(", "I") && nargs == 1L) {
            return(sprintf("(%s)", tr(args[[1L]])))
        }
        if (fn %in% names(unary) && nargs == 1L) {
            return(sprintf("%s(%s)", unary[[fn]], tr(args[[1L]])))
        }
        if (fn %in% c("+", "-") && nargs == 1L) {
            return(sprintf("(%s%s)", fn, tr(args[[1L]])))
        }
        if (fn %in% c("+", "-", "*", "/") && nargs == 2L) {
            return(sprintf("(%s %s %s)", tr(args[[1L]]), fn, tr(args[[2L]])))
        }
        if (fn == "^" && nargs == 2L) {
            a <- tr(args[[1L]])
            b <- tr(args[[2L]])
            return(xtx_sql_pow(a, b, const(args[[2L]]), square = FALSE))
        }
        fail(sprintf("%s() has no SQL translation", fn))
    }
    tryCatch(list(sql = tr(expr)), xtx_untranslatable = function(e) list(reason = conditionMessage(e)))
}

## Term structures (S, M, L, strides, cols, C) of a remote design. A term
## with a matrix variable (a variable computed in R with several columns,
## such as poly(x, 2)) is the sum of one part per column of the matrix (per
## combination of columns, with several such variables): each part has the
## columns of the term, its own C and one scalar numeric per variable, so
## the parts of a design may share columns, and their products add up.
## `term`: the index of the part's term in D$terms; `M`: the names of its
## numeric columns in the base query (xtx_sql_base()).
##
## The C of each part comes from the set-up of the prepared prototype
## design (`setup`: xtx_sql_layout()), the one source of the columns of the
## design. Only when there is no such set-up is it read off a design built
## on a grid of levels (xtx_sql_layout_grid()).
xtx_sql_prepare <- function(D, setup = NULL) {
    vi <- match(xtx_terms_vars(D$plan$terms)$names, names(D$vars))
    kinds <- vapply(D$vars, function(v) v$kind, "")
    nk <- vapply(D$vars, function(v) as.integer(v[["k"]] %||% 1L), 1L)
    out <- list()
    for (k in seq_along(D$terms)) {
        t <- D$terms[[k]]
        S <- t$vars[kinds[t$vars] %in% c("factor", "logical")]
        Mv <- t$vars[kinds[t$vars] == "numeric"]
        L <- vapply(S, function(j) length(D$vars[[j]]$levels), 1L)
        parts <- if (length(Mv)) {
            as.matrix(expand.grid(lapply(nk[Mv], seq_len), KEEP.OUT.ATTRS = FALSE))
        } else {
            matrix(0L, 1L, 0L)
        }
        for (r in seq_len(nrow(parts))) {
            u <- parts[r, ]
            out[[length(out) + 1L]] <- list(
                term = k,
                S = S,
                L = L,
                Lt = as.integer(prod(L)),
                M = if (length(Mv)) xtx_sql_vnames(Mv, nk[Mv], u) else character(),
                strides = cumprod(c(1, L))[seq_along(L)],
                cols = which(D$assign == t$index),
                Mv = Mv,
                u = u
            )
        }
    }
    C <- xtx_sql_layout(D, setup, out, vi, nk)
    ## (which of the two built the layout: "setup" or "grid")
    D$sql_layout <- if (is.null(C)) "grid" else "setup"
    ## the components of each part's term (factors with their contrasts,
    ## numeric variables), for the assembly of the products
    ## (xtx_sql_units()): only from the set-up
    D$sql_comps <- attr(C, "comps")
    attr(C, "comps") <- NULL
    if (is.null(C)) {
        C <- xtx_sql_layout_grid(D, out, vi, nk)
    }
    D$sql_terms <- Map(
        function(part, Ct) {
            if (identical(D$na, "pass") && any(nk[part$Mv] > 1L)) {
                ## A matrix variable may be missing in just one of its columns.
                ## Keep the input indices and the columns written by this part.
                part$na_cols <- attr(Ct, "part_cols") %||% part$cols[colSums(Ct != 0) > 0]
                attr(Ct, "part_cols") <- NULL
            } else {
                part$Mv <- part$u <- NULL
            }
            part$C <- Ct
            part
        },
        out,
        C
    )
    D
}

## The matrices C of the parts (xtx_sql_prepare()) from the set-up of the
## prototype design (the list of C_xtx_setup: see src/modelmatrix.c), which
## fixed its columns: `factors` (variables x terms: 0, not in the term; 1,
## coded by contrasts, `contr1`; 2, by dummy variables, `contr2`), `nlevs`
## (0 for a numeric variable), `columns` (those of a numeric variable) and
## `count` (the columns of each term; 0 for a term with none). Variable i of
## the set-up is variable i of the terms of the plan, D$vars[[vi[i]]].
##
## Within a term, the column of a combination of one column per variable is
## sum_i c_i * stride_i (c_i 0-based; stride_i the product of the columns
## of the variables of the term before i, factors and numerics alike), so
## the columns of a part (the columns `u` of its numeric variables) need
## not be consecutive. The rows of C are the combined levels, the first
## factor varying fastest: C is the Kronecker product of the factors'
## contrast matrices, written into the columns of the part.
##
## Nothing here reads the values of the prototype's variables: the layout
## does not depend on whether the in-memory kernels would accept them.
## NULL when there is no set-up (a prototype built by stats::model.matrix()
## because this version of R is not recognised: xtx_prepare()), or when it
## does not describe the terms as the design does (not expected).
xtx_sql_layout <- function(D, setup, parts, vi, nk) {
    if (is.null(setup)) {
        return(NULL)
    }
    nVar <- setup$nVar
    nterms <- setup$nterms
    fac <- matrix(as.integer(setup$factors), nVar, nterms)
    out <- vector("list", length(parts))
    comps <- vector("list", length(parts))
    for (r in seq_along(parts)) {
        part <- parts[[r]]
        t <- D$terms[[part$term]]
        if (t$index == 0L) {
            if (!identical(setup$intercept, 1L)) {
                return(NULL)
            }
            out[[r]] <- matrix(1, 1L, 1L)
            comps[[r]] <- list(kind = integer(), var = integer(), size = integer(), fnc = integer(), cm = list())
            next
        }
        if (t$index > nterms) {
            return(NULL)
        }
        count <- setup$count[t$index]
        if (length(part$cols) != count) {
            return(NULL)
        }
        if (count == 0L) {
            out[[r]] <- matrix(0, part$Lt, 0L)
            next
        }
        f <- fac[, t$index]
        ii <- which(f != 0L)
        ## the variables of the term, in the order of the set-up
        if (length(ii) > length(vi) || !identical(sort(vi[ii]), sort(as.integer(t$vars)))) {
            return(NULL)
        }
        isf <- setup$nlevs[ii] > 0L
        cm <- lapply(seq_along(ii), function(a) {
            if (!isf[a]) {
                return(NULL)
            }
            m <- (if (f[ii[a]] == 1L) setup$contr1 else setup$contr2)[[ii[a]]]
            if (inherits(m, "xtx_cmap")) {
                return(m)
            } # (an index map, for the core)
            if (!is.matrix(m)) {
                m <- as.matrix(m)
            }
            if (!is.double(m)) {
                storage.mode(m) <- "double"
            }
            if (is.null(dimnames(m))) m else unname(m)
        })
        nc <- vapply(seq_along(ii), function(a) if (isf[a]) xtx_contr_ncol(cm[[a]]) else setup$columns[ii[a]], 1L)
        if (
            !identical(as.integer(vi[ii[isf]]), as.integer(part$S)) ||
                !identical(as.integer(vi[ii[!isf]]), as.integer(part$Mv)) ||
                !identical(unname(vapply(cm[isf], xtx_contr_nrow, 1L)), unname(as.integer(part$L))) ||
                !identical(unname(as.integer(nc[!isf])), unname(as.integer(nk[part$Mv]))) ||
                prod(as.numeric(nc)) != count
        ) {
            return(NULL)
        }
        stride <- cumprod(c(1, nc))[seq_along(nc)]
        comps[[r]] <- list(
            kind = as.integer(!isf),
            var = as.integer(vi[ii]),
            size = ifelse(isf, vapply(cm, function(m) if (is.null(m)) 0L else xtx_contr_nrow(m), 1L), as.integer(nc)),
            fnc = ifelse(isf, as.integer(nc), 1L),
            cm = cm
        )
        ## the Kronecker product of the contrasts, and the 0-based column
        ## of each of its columns among those of the term
        K <- NULL
        col <- sum((as.numeric(part$u) - 1) * stride[!isf])
        for (a in which(isf)) {
            ma <- if (inherits(cm[[a]], "xtx_cmap")) unname(xtx_contr_dense(cm[[a]])) else cm[[a]]
            K <- if (is.null(K)) ma else kronecker(ma, K)
            col <- as.vector(outer(col, (seq_len(nc[a]) - 1) * stride[a], `+`))
        }
        if (is.null(K)) {
            K <- matrix(1, 1L, 1L)
        }
        if (identical(as.numeric(col), as.numeric(seq_len(count) - 1L))) {
            Ct <- K
        } else {
            Ct <- matrix(0, part$Lt, count)
            Ct[, col + 1] <- K
            if (identical(D$na, "pass")) attr(Ct, "part_cols") <- part$cols[col + 1]
        }
        out[[r]] <- Ct
    }
    attr(out, "comps") <- comps
    out
}

## FALLBACK, used only when the prototype design has no set-up
## (xtx_sql_layout() returned NULL): the matrices C of the parts read off
## the in-memory design of prototype rows (every combined level of the
## factors of the term, numeric variables set to 1), built by applying the
## plan once per part. Also the reference of xtx_sql_layout() in the tests.
xtx_sql_layout_grid <- function(D, parts, vi, nk) {
    plan <- D$plan
    lapply(parts, function(part) {
        t <- D$terms[[part$term]]
        if (t$index == 0L) {
            return(matrix(1, 1L, 1L))
        }
        S <- part$S
        Mv <- part$Mv
        Lt <- part$Lt
        grid <- expand.grid(lapply(part$L, seq_len), KEEP.OUT.ATTRS = FALSE)
        vals <- lapply(vi, function(j) {
            v <- D$vars[[j]]
            s <- match(j, S)
            codes <- if (is.na(s)) rep(1L, Lt) else grid[[s]]
            if (v$kind == "factor") {
                return(factor(v$levels[codes], levels = v$levels))
            }
            if (v$kind == "logical") {
                return(c(FALSE, TRUE)[codes])
            }
            if (nk[j] == 1L) {
                return(rep(1, Lt))
            }
            ## a matrix variable: the column of this part
            m <- matrix(1, Lt, nk[j])
            if (j %in% Mv) {
                m[] <- 0
                m[, part$u[match(j, Mv)]] <- 1
            }
            m
        })
        nd <- structure(list(), row.names = c(NA_integer_, -Lt), class = "data.frame")
        X <- as.matrix(xtx_apply_general(plan, nd, stats::na.pass, vals = vals))
        unname(X[, attr(X, "assign") == t$index, drop = FALSE])
    })
}

## The keys __xtx_c<j> of a query result (xtx_sql_base()) as codes: the
## position of the level (NA: no level), 1 (FALSE) or 2 (TRUE).
xtx_sql_decode <- function(D, res) {
    for (nm in grep("^__xtx_c[0-9]+$", names(res), value = TRUE)) {
        v <- D$vars[[as.integer(substring(nm, 8L))]]
        x <- res[[nm]]
        res[[nm]] <- if (v$kind == "factor") {
            match(as.character(x), v$levels)
        } else if (is.logical(x)) {
            as.integer(x) + 1L
        } else {
            as.integer(x)
        }
    }
    res
}

## Combined level (0-based) of the factors S from their code columns.
xtx_sql_level <- function(res, S, strides) {
    out <- numeric(nrow(res))
    for (k in seq_along(S)) {
        out <- out + (res[[paste0("__xtx_c", S[k])]] - 1) * strides[k]
    }
    out
}

## The largest number of cells a trial of compressed products may have
## (`cap`: xtx_compress_cap()): at most the cap, and fewer than the rows
## (when every row is its own cell there is nothing to compress).
xtx_sql_limit <- function(D, cap) {
    n <- xtx_remote_rows(D)
    .Call(C_xtx_scan_limit, n, cap)
}

## Sums of x within the 0-based levels `a` (of L levels).
xtx_sql_fold <- function(a, x, L) {
    out <- numeric(L)
    ok <- !is.na(a)
    if (!any(ok)) {
        return(out)
    }
    r <- rowsum(x[ok], a[ok], reorder = FALSE)
    out[as.numeric(rownames(r)) + 1] <- r[, 1L]
    out
}

## With na.pass only the columns that use a missing value are missing.
## Each part reads a single column of each of its matrix variables.
xtx_sql_part_ok <- function(D, k) {
    part <- D$sql_terms[[k]]
    vars <- D$terms[[part$term]]$vars
    if (!length(vars)) {
        return("TRUE")
    }
    xtx_sql_text(D, "all_ok", vapply(vars, function(j) {
        v <- D$vars[[j]]
        if (length(v$sql) > 1L) v$sql <- v$sql[part$u[match(j, part$Mv)]]
        xtx_remote_var_ok(D, v)
    }, "", USE.NAMES = FALSE))
}

## Which parts have a missing value in a row used? (Cached.)
xtx_sql_na_parts <- function(D) {
    nt <- length(D$sql_terms)
    if (!identical(D$na, "pass") || !nt) {
        return(rep(FALSE, nt))
    }
    if (!is.null(D$cache$na_parts)) {
        return(D$cache$na_parts)
    }
    res <- xtx_query(
        D,
        xtx_sql_text(D, "na_terms", D$src$select, vapply(seq_len(nt), function(k) xtx_sql_part_ok(D, k), ""))
    )
    out <- vapply(seq_len(nt), function(k) isTRUE(as.numeric(res[[k]]) > 0), NA)
    D$cache$na_parts <- out
    out
}

xtx_sql_na_cols <- function(D) {
    unique(unlist(lapply(D$sql_terms[xtx_sql_na_parts(D)], function(t) t$na_cols %||% t$cols)))
}

## Can a row's product overflow where its cell's sum does not (opposite
## infinities cancel in no sum; a cell's sum of weights can be finite where
## w x is not)? A bound per cell from its largest |w| (`mw`) and largest
## |weighted response| (columns of `mcy`), with the largest entry of the
## cell's row of X: w x x (gram) or w x (column sums), and w y x. A NaN
## bound (a NaN in the data) leaves the result to the cells, which carry it.
xtx_sql_row_overflow <- function(X, mw, mcy, gram = TRUE) {
    if (!nrow(X) || (is.null(mw) && is.null(mcy))) {
        return(FALSE)
    }
    mx <- if (ncol(X)) apply(abs(X), 1L, max) else numeric(nrow(X))
    if (!is.null(mw) && any(is.infinite(if (gram) (mw * mx) * mx else mw * mx))) {
        return(TRUE)
    }
    !is.null(mcy) && any(is.infinite(mcy * mx))
}

## X'WX, X'WY, Y'WY, the number of rows and the sum of the weights, in one
## scan (xtx_sql_request()). Columns are SQL expressions over the source `s`
## (see xtx_remote_cols()): `ys` the columns Y (a sum with a missing value is
## NA), `w` the weights, `wy` other weights for the sums with Y (X'[wy]Y;
## Y'Y is then not computed). With sql_only, the queries instead. With
## `cap`, compressed (xtx_sql_cells(), not with `wy`): NULL when there are
## more cells than that.
xtx_sql_moments <- function(
    D,
    ys = character(),
    w = NULL,
    gram = TRUE,
    sql_only = FALSE,
    wy = NULL,
    cap = NULL,
    sum_y = FALSE,
    transpose = TRUE,
    response_gram = is.null(wy),
    scales = NULL
) {
    K <- length(ys)
    hasw <- !is.null(w) || !is.null(scales)
    plan <- xtx_sql_request(D, "moments", list(
        ys = ys, w = w, wy = wy, gram = gram, sum_y = sum_y, cap = cap,
        bad = xtx_sql_na_parts(D), transpose = transpose, response_gram = response_gram, scales = scales
    ))
    if (sql_only) {
        return(plan$sql)
    }
    ## Compressed products share the cell order of one result.
    if (!is.null(cap) && length(plan$sql) != 1L) return(NULL)
    sc <- xtx_sql_run(D, plan, cap)
    roles <- plan$roles
    ## Group item ids once. Per-response roles are emitted in response order.
    id <- split(seq_len(nrow(roles)), factor(roles[, 1L], levels = xtx_sql_roles, labels = names(xtx_sql_roles)))
    xtx <- xty <- yty <- NULL
    if (!is.null(cap)) {
        X <- xtx_sql_cell_design(D, sc$get(id$N)$res, cap)
        if (is.null(X)) {
            return(NULL)
        }
        swc <- sc$get(id$SW)$m
        mwid <- id$MAXW
        mcy <- id$MAXCY
        cym <- if (K) matrix(vapply(id$CY, function(i) sc$get(i)$m, numeric(nrow(X))), nrow(X), K)
        ## (a cell's sum of weights, or of weighted responses, that overflows
        ## where the rows' products need not: the ordinary scan)
        if ((gram && any(is.infinite(swc))) || any(is.infinite(cym))) {
            return(NULL)
        }
        mcym <- if (K) matrix(vapply(mcy, function(i) sc$get(i)$m, numeric(nrow(X))), nrow(X), K)
        if (xtx_sql_row_overflow(X, if (gram && hasw) sc$get(mwid)$m, mcym)) {
            return(NULL)
        }
        if (gram) {
            ## A tiny weighted entry can still contribute to its product
            ## with a large column. Let the ordinary scan handle these.
            WX <- swc * X
            if (hasw && (any(is.infinite(WX)) || any(abs(WX) < .Machine$double.xmin & swc != 0 & X != 0, na.rm = TRUE))) {
                return(NULL)
            }
            xtx <- crossprod(X, WX)
            xtx[lower.tri(xtx)] <- t(xtx)[lower.tri(xtx)]
        }
        if (transpose && K) {
            xty <- crossprod(X, cym)
        }
    }
    ## The role indices identify a pair of parts, or a part and response.
    if (is.null(cap)) {
        U <- xtx_sql_units(D)
        if (gram) {
            items <- lapply(id$GRAM, function(i) xtx_sql_item(U, roles[i, 2L], roles[i, 3L], sc$get(i)))
            xtx <- xtx_assemble_gram(D, items)
        }
        if (transpose && K) {
            items <- lapply(id$XTY, function(i) xtx_sql_item(U, roles[i, 2L], NA, sc$get(i), roles[i, 3L] - 1L))
            xty <- xtx_assemble_xty(D, items, K)
        }
    }
    if (gram) {
        dimnames(xtx) <- list(D$colnames, D$colnames)
    }
    if (transpose && K) dimnames(xty) <- list(D$colnames, NULL)
    sumw <- sc$total(id$SW)
    miss <- vapply(id$NAY, sc$total, 0) > 0
    if (response_gram && K) {
        ij <- roles[id$YTY, 2:3, drop = FALSE]
        yty <- matrix(0, K, K)
        yty[ij] <- yty[ij[, 2:1, drop = FALSE]] <- vapply(id$YTY, sc$total, 0)
    }
    ## missing values: the columns of terms with one, the responses with
    ## one, and a missing weight (every sum is missing, as in the dense
    ## computation)
    naw <- hasw && sc$total(id$NAW) > 0
    r <- xtx_assemble_na(D, xtx, xty, yty, xtx_sql_na_cols(D), miss, naw)
    xtx <- r$xtx
    xty <- r$xty
    yty <- r$yty
    if (naw) {
        sumw <- NA_real_
    }
    out <- list(xtx = xtx, xty = xty, yty = yty, n = sc$total(id$N), sumw = sumw)
    xtx_remote_set_n(D, out$n)
    if (sum_y) {
        out$sumy <- sc$total(id$SY)
    }
    out
}

## Column sums (or means) of the design, within the values of `group` if
## given, with the weights `w` (SQL expressions over the source `s`): one
## scan (xtx_sql_colsums_plan()). With `cap`, compressed (xtx_sql_cells()): NULL
## when there are more cells than that.
xtx_sql_colsums <- function(D, group, w, mean, cap = NULL, group_totals = NULL, diagonal = FALSE) {
    st <- D$sql_terms
    hasw <- !is.null(w) || (diagonal && !is.null(D$scale))
    grouped <- !is.null(group)
    pbad <- xtx_sql_na_parts(D)
    bad <- if (grouped) which(pbad) else integer()
    ntot <- length(group_totals)
    ## (within groups, a term with missing values is summed where it has none)
    p <- if (diagonal) {
        xtx_sql_request(D, "moments", list(diagonal = TRUE, w = w, bad = pbad, scales = c(D$scale, D$scale)))
    } else {
        xtx_sql_colsums_plan(D, group, w, group_totals, bad, grouped | !pbad, cap)
    }
    if (!is.null(cap) && length(p$sql) != 1L) return(NULL)
    r <- xtx_sql_run(D, p, cap)
    item <- function(role, a = 0L) xtx_sql_item_of(p, role, a)
    total_ids <- vapply(seq_len(ntot), function(j) item("TOTAL", j), 1L)
    null_ids <- vapply(seq_len(ntot), function(j) item("TOTALNULL", j), 1L)
    idn <- item("N")
    idw <- if (hasw) item("NAW")
    idb <- vapply(bad, function(k) item("BAD", k), 1L)
    use <- which(vapply(st, function(t) length(t$cols) > 0L, NA) & (grouped | !pbad))
    idt <- integer(length(st))
    if (is.null(cap)) {
        for (t in use) {
            idt[t] <- item("TERM", t)
        }
    } else {
        ## (compressed: the cells' sums of the weights)
        ids <- item("TERM")
        res <- r$get(idn)$res
        X <- xtx_sql_cell_design(D, res, cap)
        if (is.null(X)) {
            return(NULL)
        }
        if (any(is.infinite(r$get(ids)$m))) {
            return(NULL)
        } # (as in xtx_sql_moments())
        if (hasw && xtx_sql_row_overflow(X, r$get(item("MAXW"))$m, NULL, gram = FALSE)) return(NULL)
    }
    xtx_remote_set_n(D, r$total(idn))
    U <- xtx_sql_units(D)
    if (!grouped) {
        out <- stats::setNames(numeric(D$p), D$colnames)
        if (!is.null(cap)) {
            out[] <- .Call(C_xtx_remote_cell_colsums, X, r$get(ids)$m, 0L, NULL)
        } else if (length(use)) {
            items <- lapply(use, function(t) {
                g <- r$get(idt[t])
                xtx_sql_item(U, t, NA, g, grp = integer(length(g$m)))
            })
            out[] <- xtx_assemble_gsum(D, items, 1L)
        }
        naw <- hasw && r$total(idw) > 0
        out <- xtx_assemble_na_gsum(matrix(out, 1L), xtx_sql_na_cols(D), NULL, naw)[1L, ]
        names(out) <- D$colnames
        return(if (mean) out / xtx_remote_rows(D) else out)
    }
    ug <- unique(r$get(idn)$res$`__xtx_g`)
    if (anyNA(ug)) {
        warning("missing values for 'group'", call. = FALSE)
    }
    ug <- sort(ug, na.last = TRUE, method = "quick")
    G <- length(ug)
    ## sums of an item within the groups
    by_group <- function(id) {
        g <- r$get(id)
        xtx_sql_fold(match(g$res$`__xtx_g`, ug) - 1, g$m, G)
    }
    out <- matrix(0, G, D$p, dimnames = list(as.character(ug), D$colnames))
    if (!is.null(cap)) {
        out[] <- .Call(C_xtx_remote_cell_colsums, X, r$get(ids)$m, G, as.integer(match(res$`__xtx_g`, ug) - 1L))
    }
    terms <- use[idt[use] > 0L]
    ## With only scalar numeric terms, the scan groups solely by __xtx_g.
    ## Every sum comes from the same result rows, one per output group.
    direct <- length(terms) &&
        all(vapply(
            st[terms],
            function(t) {
                !length(t$S) && length(t$cols) == 1L && identical(as.vector(t$C), 1)
            },
            NA
        ))
    if (direct) {
        rows <- match(ug, r$get(idn)$res$`__xtx_g`)
        for (t in terms) {
            out[, st[[t]]$cols] <- r$get(idt[t])$m[rows]
        }
    } else if (length(terms)) {
        ## (rows with a missing factor are left out; their groups are set to NA below)
        items <- lapply(terms, function(t) {
            g <- r$get(idt[t])
            xtx_sql_item(U, t, NA, g, grp = match(g$res$`__xtx_g`, ug) - 1L)
        })
        out[] <- xtx_assemble_gsum(D, items, G)
    }
    nadim <- dimnames(out)
    for (j in seq_along(idb)) {
        part <- st[[bad[j]]]
        out <- xtx_assemble_na_gsum(out, part$na_cols %||% part$cols, by_group(idb[j]) > 0, FALSE)
    }
    ## (a missing weight makes the sums of its group missing)
    if (hasw) {
        out[by_group(idw) > 0, ] <- NA_real_
    }
    dimnames(out) <- nadim
    if (mean) {
        out <- out / by_group(idn)
    }
    if (!ntot) {
        return(out)
    }
    totals <- matrix(0, G, ntot)
    for (j in seq_len(ntot)) {
        if (direct) {
            values <- r$get(total_ids[j])$m[rows]
            missing <- r$get(null_ids[j])$m[rows] > 0
        } else {
            values <- by_group(total_ids[j])
            missing <- by_group(null_ids[j]) > 0
        }
        values[missing] <- NA_real_
        totals[, j] <- values
    }
    list(keys = ug, sums = out, totals = totals)
}

## Translate a logical R expression (for `subset`) into SQL over `s`:
## comparisons, &, |, !, %in% with constants, is.na(), logical columns and
## constants; numeric operands as in xtx_sql_num(). R's three-valued logic
## with NA is SQL's with NULL, and rows where the condition is NULL are
## dropped, as subset() drops rows where it is NA. With `filter`, the
## condition only selects rows and can be false where it is NA: the scan
## then skips rows by the range of a column. Returns list(sql = ) or
## list(reason = ).
xtx_sql_bool <- function(expr, types, con, env = NULL, filter = FALSE) {
    fail <- function(msg) {
        stop(structure(class = c("xtx_untranslatable", "error", "condition"), list(message = msg, call = NULL)))
    }
    col <- function(nm) sprintf("s.%s", xtx_db_quote(con, nm))
    text <- function(e) is.character(e) ||
        (is.name(e) && types[as.character(e)] %in% c("character", "factor"))
    ## an operand of a comparison: a string, a text column, or a number, and
    ## whether it can be NaN
    operand <- function(e) {
        if (is.character(e) && length(e) == 1L && !is.na(e)) {
            return(list(sql = as.character(xtx_db_string(con, e)), nan = FALSE))
        }
        if (is.name(e) && isTRUE(types[as.character(e)] %in% c("character", "factor"))) {
            return(list(sql = sprintf("CAST(%s AS VARCHAR)", col(as.character(e))), nan = FALSE))
        }
        tr <- xtx_sql_num(e, types, con, env)
        if (is.null(tr$sql)) {
            fail(tr$reason)
        }
        list(sql = tr$sql, nan = is.call(e) || (is.name(e) && types[[as.character(e)]] == "double"))
    }
    ## (the core writes the condition; see xtx_sql_condition() in C)
    condition <- function(op, a, b = list(sql = "", nan = FALSE), filter = FALSE) {
        .Call(C_xtx_c_sql_text, "condition", NULL, list(op, a$sql, a$nan, b$sql, b$nan, filter))
    }
    ## `filter`: false and missing are the same here (not under a `!`)
    tr <- function(e, filter) {
        if (is.logical(e) && length(e) == 1L && !is.na(e)) {
            return(if (e) "TRUE" else "FALSE")
        }
        if (is.name(e)) {
            nm <- as.character(e)
            if (isTRUE(types[nm] == "logical")) {
                return(col(nm))
            }
            fail(sprintf("`%s` is not a logical column of the remote data", nm))
        }
        if (!is.call(e) || !is.name(e[[1L]])) {
            fail("an unsupported expression")
        }
        fn <- as.character(e[[1L]])
        if (!xtx_base_call(fn, env)) fail(sprintf("%s() has no SQL translation", fn))
        args <- as.list(e)[-1L]
        if (fn == "(" && length(args) == 1L) {
            return(sprintf("(%s)", tr(args[[1L]], filter)))
        }
        if (fn == "!" && length(args) == 1L) {
            return(sprintf("(NOT %s)", tr(args[[1L]], FALSE)))
        }
        if (fn == "&" && length(args) == 2L) {
            return(sprintf("(%s AND %s)", tr(args[[1L]], filter), tr(args[[2L]], filter)))
        }
        if (fn == "|" && length(args) == 2L) {
            return(sprintf("(%s OR %s)", tr(args[[1L]], filter), tr(args[[2L]], filter)))
        }
        if (fn %in% c("==", "!=", "<", ">", "<=", ">=") && length(args) == 2L) {
            if (text(args[[1L]]) != text(args[[2L]])) fail("mixed text and numeric comparison")
            return(condition(fn, operand(args[[1L]]), operand(args[[2L]]), filter))
        }
        if (fn == "%in%" && length(args) == 2L) {
            v <- args[[2L]]
            if (is.call(v) && identical(v[[1L]], as.name("c")) && xtx_base_call("c", env)) {
                v <- unlist(as.list(v)[-1L])
            }
            if (!(is.numeric(v) || is.character(v)) || anyNA(v) || !length(v)) {
                fail("%in% needs a vector of constants")
            }
            if (text(args[[1L]]) != is.character(v)) fail("mixed text and numeric membership")
            vals <- if (is.character(v)) xtx_db_string(con, v) else xtx_sql_double(v)
            return(condition(fn, operand(args[[1L]]), list(sql = paste(vals, collapse = ", "), nan = FALSE), filter))
        }
        if (fn == "is.na" && length(args) == 1L) {
            a <- args[[1L]]
            if (is.name(a) && isTRUE(types[as.character(a)] %in% c("character", "factor", "logical", "integer"))) {
                return(condition(fn, list(sql = col(as.character(a)), nan = FALSE)))
            }
            return(condition(fn, operand(a)))
        }
        fail(sprintf("%s() has no SQL translation", fn))
    }
    tryCatch(list(sql = tr(expr, filter)), xtx_untranslatable = function(e) list(reason = conditionMessage(e)))
}

## A `weights`, `offset` or `subset` argument for remote data, as SQL over
## the columns of the source `s`: NULL; the name of a column (a string, or
## a bare name that is a column); a DBI::SQL() expression; or an R
## expression with a SQL translation (xtx_sql_num(), or xtx_sql_bool() for
## `subset`). A bare name that is not a column is evaluated in `env`, and
## its value resolved in turn (a string, DBI::SQL()). `filter`: a logical
## argument only selects rows (see xtx_sql_bool()). Returns NULL or
## list(sql, inputs), or list(expr, reason) for a call evaluated in R.
xtx_resolve_or_eval <- function(x, env, types, con, what, bool = FALSE, filter = FALSE) {
    if (is.null(x)) {
        return(NULL)
    }
    wrap <- function(sql) if (bool) sprintf("(%s)", sql) else sprintf("CAST((%s) AS DOUBLE)", sql)
    if (inherits(x, "SQL")) {
        return(list(sql = wrap(as.character(x)), inputs = character()))
    }
    if (is.character(x)) {
        if (length(x) != 1L || !x %in% names(types)) {
            stop(
                sprintf("`%s`: no column %s in the remote data.", what, paste0("`", x, "`", collapse = ", ")),
                call. = FALSE
            )
        }
        if (bool && types[[x]] != "logical") {
            stop(sprintf("`%s`: column `%s` is not logical.", what, x), call. = FALSE)
        }
        if (!bool && !types[[x]] %in% c("double", "integer", "logical")) {
            stop(sprintf("`%s`: column `%s` is not numeric.", what, x), call. = FALSE)
        }
        q <- sprintf("s.%s", xtx_db_quote(con, x))
        return(list(sql = if (bool) q else sprintf("CAST(%s AS DOUBLE)", q), inputs = x))
    }
    if (is.name(x) && !as.character(x) %in% names(types)) {
        val <- tryCatch(eval(x, env), error = function(e) NULL)
        if (inherits(val, "SQL") || is.character(val)) {
            return(xtx_resolve_or_eval(val, env, types, con, what, bool, filter))
        }
        stop(
            sprintf(
                "`%s` must name a column of the remote data, or be a DBI::SQL() or R expression over its columns.",
                what
            ),
            call. = FALSE
        )
    }
    if (is.call(x) && deparse2(x[[1L]]) %in% c("SQL", "DBI::SQL")) {
        return(xtx_resolve_or_eval(eval(x, env), env, types, con, what, bool, filter))
    }
    if (!is.language(x)) {
        stop(
            sprintf(
                "`%s` must name a column of the remote data, or be a DBI::SQL() or R expression over its columns (values in R cannot be used).",
                what
            ),
            call. = FALSE
        )
    }
    tr <- if (bool) xtx_sql_bool(x, types, con, env, filter) else xtx_sql_num(x, types, con, env)
    if (is.null(tr$sql)) {
        if (is.call(x)) return(list(expr = x, reason = tr$reason))
        stop(sprintf("`%s` has no SQL translation: %s.", what, tr$reason), call. = FALSE)
    }
    list(sql = tr$sql, inputs = intersect(all.vars(x), names(types)))
}
