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
    ## (the operand of a guarded function is computed once, in DuckDB)
    log_sql <- function(f, ...) xtx_sql_log(con, f, ...)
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
            return(xtx_sql_number(nm))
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
            ## as R, also at 0, below, and for any base (logb)
            if (nargs == 1L) {
                return(log_sql("log", tr(x)))
            }
            b <- const(args[[ib]])
            if (is.null(b)) {
                fail("log() with a base that is not a number")
            }
            return(log_sql("logb", tr(x), xtx_column_operand(b)))
        }
        if (fn %in% c("log2", "log10", "log1p") && nargs == 1L && is.null(an)) {
            return(log_sql(fn, tr(args[[1L]])))
        }
        if (!is.null(an) && any(an != "")) {
            fail(sprintf("%s() with named arguments", fn))
        }
        if (fn %in% c("(", "I") && nargs == 1L) {
            return(sprintf("(%s)", tr(args[[1L]])))
        }
        if (fn %in% c("exp", "sqrt", "abs") && nargs == 1L) {
            return(xtx_sql_fn(fn, tr(args[[1L]])))
        }
        if (fn %in% c("+", "-") && nargs == 1L) {
            return(sprintf("(%s%s)", fn, tr(args[[1L]])))
        }
        if (fn %in% c("+", "-", "*", "/") && nargs == 2L) {
            return(sprintf("(%s %s %s)", tr(args[[1L]]), fn, tr(args[[2L]])))
        }
        if (fn == "^" && nargs == 2L) {
            return(xtx_sql_fn("pow", tr(args[[1L]]), tr(args[[2L]])))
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
## fixed its columns. The schema records the component slots in each
## term, with selector 1 for contrasts or 2 for indicators. Use nlevs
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
## because this version of R is not understood: xtx_prepare()), or when it
## does not describe the terms as the design does (not expected).
xtx_sql_layout <- function(D, setup, parts, vi, nk) {
    if (is.null(setup)) {
        return(NULL)
    }
    nterms <- setup$nterms
    schema <- setup$schema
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
        start <- schema$offset[t$index]
        refs <- start + seq_len(schema$offset[t$index + 1L] - start)
        ii <- schema$slot[refs] + 1L
        f <- schema$selector[refs]
        ## the variables of the term, in the order of the set-up
        if (length(ii) > length(vi) || !identical(sort(vi[ii]), sort(as.integer(t$vars)))) {
            return(NULL)
        }
        isf <- setup$nlevs[ii] > 0L
        cm <- lapply(seq_along(ii), function(a) {
            if (!isf[a]) {
                return(NULL)
            }
            m <- (if (f[a] == 1L) setup$contr1 else setup$contr2)[[ii[a]]]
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

xtx_changed_msg <- function(name, value) {
    sprintf(
        paste("`%s` has the value \"%s\", which is not one of its levels: the data changed after",
              "the design read them. Make the design again."),
        name, value
    )
}

## The keys __xtx_c<j> of a query result (xtx_sql_base()) as codes: the
## position of the level (NA: a missing value), 1 (FALSE) or 2 (TRUE).
xtx_sql_decode <- function(D, res) {
    for (nm in grep("^__xtx_c[0-9]+$", names(res), value = TRUE)) {
        v <- D$vars[[as.integer(substring(nm, 8L))]]
        x <- res[[nm]]
        res[[nm]] <- if (v$kind == "factor") {
            code <- match(if (xtx_is_number(D, v)) xtx_number_labels(x) else as.character(x), v$levels)
            new <- which(is.na(code) & !is.na(x))
            if (length(new)) stop(xtx_changed_msg(v$name, x[new[1L]]), call. = FALSE)
            code
        } else if (is.logical(x)) {
            as.integer(x) + 1L
        } else {
            as.integer(x)
        }
    }
    res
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

## X'WX, X'WY, Y'WY, the number of rows and the sum of the weights, in one
## scan (xtx_sql_request()). Columns are SQL expressions over the source `s`
## (see xtx_remote_cols()): `ys` the columns Y (a sum with a missing value is
## NA), `w` the weights, `wy` other weights for the sums with Y (X'[wy]Y;
## Y'Y is then not computed). With sql_only, the queries instead.
xtx_sql_moments <- function(
    D,
    ys = character(),
    w = NULL,
    gram = TRUE,
    sql_only = FALSE,
    wy = NULL,
    sum_y = FALSE,
    transpose = TRUE,
    response_gram = is.null(wy),
    scales = NULL
) {
    K <- length(ys)
    hasw <- !is.null(w) || !is.null(scales)
    req <- list(
        ys = ys, w = w, wy = wy, gram = gram, sum_y = sum_y,
        bad = xtx_sql_na_parts(D), transpose = transpose, response_gram = response_gram, scales = scales
    )
    if (sql_only) {
        return(xtx_sql_request(D, req)$sql)
    }
    sc <- xtx_sql_products(D, req)
    roles <- sc$roles
    ## Group item ids once. Per-response roles are emitted in response order.
    id <- split(seq_len(nrow(roles)), factor(roles[, 1L], levels = xtx_sql_roles, labels = names(xtx_sql_roles)))
    xtx <- xty <- yty <- NULL
    ## The role indices identify a pair of parts, or a part and response.
    if (gram || (transpose && K)) {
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
## given (a list: its `sql`, and the `name` of the key for the row names and
## the errors), with the weights `w` (an SQL expression over the source
## `s`): one scan (xtx_sql_colsums_plan()).
xtx_sql_colsums <- function(D, group, w, mean, group_totals = NULL, diagonal = FALSE, weights = NULL) {
    st <- D$sql_terms
    hasw <- !is.null(weights) || !is.null(w) || (diagonal && !is.null(D$scale))
    grouped <- !is.null(group)
    pbad <- xtx_sql_na_parts(D)
    bad <- if (grouped) which(pbad) else integer()
    ntot <- length(group_totals)
    ## (within groups, a term with missing values is summed where it has none)
    r <- if (diagonal) {
        xtx_sql_products(D, list(diagonal = TRUE, w = w, bad = pbad, scales = c(D$scale, D$scale)))
    } else {
        ## A row scale multiplies X. Only the weights enter the divisor.
        p <- xtx_sql_colsums_plan(D, group$sql, weights %||% w, group_totals, bad, grouped | !pbad,
                                  sumw = mean && !is.null(weights), scale = if (!is.null(weights)) w)
        c(p, xtx_sql_run(D, p))
    }
    item <- function(role, a = 0L) xtx_sql_item_of(r, role, a)
    total_ids <- vapply(seq_len(ntot), function(j) item("TOTAL", j), 1L)
    null_ids <- vapply(seq_len(ntot), function(j) item("TOTALNULL", j), 1L)
    idn <- item("N")
    denominator <- if (mean && !is.null(weights)) item("SW") else idn
    idw <- if (hasw) item("NAW")
    idb <- vapply(bad, function(k) item("BAD", k), 1L)
    use <- which(vapply(st, function(t) length(t$cols) > 0L, NA) & (grouped | !pbad))
    idt <- integer(length(st))
    for (t in use) {
        idt[t] <- item("TERM", t)
    }
    xtx_remote_set_n(D, r$total(idn))
    U <- xtx_sql_units(D)
    if (!grouped) {
        out <- stats::setNames(numeric(D$p), D$colnames)
        if (length(use)) {
            items <- lapply(use, function(t) {
                g <- r$get(idt[t])
                xtx_sql_item(U, t, NA, g, grp = integer(length(g$m)))
            })
            out[] <- xtx_assemble_gsum(D, items, 1L)
        }
        naw <- hasw && r$total(idw) > 0
        out <- xtx_assemble_na_gsum(matrix(out, 1L), xtx_sql_na_cols(D), NULL, naw)[1L, ]
        names(out) <- D$colnames
        return(if (mean) out / r$total(denominator) else out)
    }
    ## the values of the key, in the order of the groups in memory
    ug <- unique(r$get(idn)$res$`__xtx_g`)
    if (anyNA(ug)) stop(xtx_groups_na_msg(group$name), call. = FALSE)
    text <- isTRUE(group$text)
    if (!text && xtx_key_rounded(D, group$sql, list(ug))) {
        group[c("sql", "text")] <- list(xtx_sql_fn("text", group$sql), TRUE)
        return(xtx_sql_colsums(D, group, w, mean, group_totals, diagonal, weights))
    }
    ug <- ug[xtx_key_order(list(ug), text)]
    G <- length(ug)
    ## sums of an item within the groups
    by_group <- function(id) {
        g <- r$get(id)
        xtx_sql_fold(match(g$res$`__xtx_g`, ug) - 1, g$m, G)
    }
    labels <- if (!is.null(group$name)) {
        as.character(xtx_key_levels(data.frame(if (text) xtx_key_numbers(ug) else ug), group$bare)[[1L]])
    }
    out <- matrix(0, G, D$p, dimnames = list(labels, D$colnames))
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
        out <- out / by_group(denominator)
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
## then skips rows by the range of a column. A name that is no column stands
## for its value in `env`, if that is one plain number or string, or after
## %in% a vector of them. Returns list(sql = ) or list(reason = ).
xtx_sql_bool <- function(expr, types, con, env = NULL, filter = FALSE) {
    constants <- function(e, several = FALSE) {
        if (is.name(e) && !as.character(e) %in% c("", names(types))) {
            v <- get0(as.character(e), envir = env)
            plain <- (is.numeric(v) || is.character(v)) && !is.object(v) && is.null(dim(v))
            ## (with 1e5 values DuckDB takes longer to read them than R to
            ## evaluate the condition)
            if (plain && length(v) >= 1L && length(v) <= (if (several) 1000L else 1L)) return(as.vector(unname(v)))
        } else if (is.call(e)) {
            within <- identical(e[[1L]], as.name("%in%"))
            for (i in seq_along(e)[-1L]) e[[i]] <- constants(e[[i]], within && i == 3L)
        }
        e
    }
    if (!is.null(env)) expr <- constants(expr)
    fail <- function(msg) {
        stop(structure(class = c("xtx_untranslatable", "error", "condition"), list(message = msg, call = NULL)))
    }
    col <- function(nm) xtx_sql_fn("column", nm)
    text <- function(e) is.character(e) ||
        (is.name(e) && types[as.character(e)] %in% c("character", "factor"))
    ## an operand of a comparison: a string, a text column, or a number, and
    ## whether it can be NaN
    operand <- function(e) {
        if (is.character(e) && length(e) == 1L && !is.na(e)) {
            return(list(sql = xtx_sql_list(e), nan = FALSE))
        }
        if (is.name(e) && isTRUE(types[as.character(e)] %in% c("character", "factor"))) {
            return(list(sql = xtx_sql_string(con, col(as.character(e))), nan = FALSE))
        }
        tr <- xtx_sql_num(e, types, con, env)
        if (is.null(tr$sql)) {
            fail(tr$reason)
        }
        list(sql = tr$sql, nan = is.call(e) || (is.name(e) && types[[as.character(e)]] == "double"))
    }
    ## A column of dates, and constant dates: a string as R writes a date,
    ## as.Date() of one, c() of several, or a variable that holds them.
    date <- function(e) !xtx_is_db(con) && is.name(e) && as.character(e) %in% attr(types, "dates")
    dates <- function(e) {
        v <- e
        if (is.call(e)) {
            fns <- setdiff(all.names(e), all.vars(e))
            known <- !length(all.vars(e)) && all(fns %in% c("c", "as.Date")) && all(vapply(fns, xtx_base_call, NA, env))
            v <- if (known) tryCatch(eval(e, baseenv()), error = function(err) NULL)
        } else if (is.name(e) && !as.character(e) %in% names(types)) {
            v <- get0(as.character(e), envir = env %||% baseenv())
        }
        if (inherits(v, "Date") && all(is.finite(v)) && all(unclass(v) %% 1 == 0)) v <- format(v, "%Y-%m-%d")
        ## (R reads other strings as dates too, and "2020-1-31" is in no
        ## column of dates for %in%: R evaluates those)
        if (!is.character(v) || !length(v) || !identical(format(as.Date(v, "%Y-%m-%d")), unname(v)) || anyNA(v)) {
            fail("a date compares with constant dates, as \"2020-01-31\"")
        }
        vapply(v, function(iso) .Call(C_xtx_c_sql_text, "date", list(iso)), "", USE.NAMES = FALSE)
    }
    day <- function(e, n = Inf) {
        sql <- if (date(e)) col(as.character(e)) else dates(e)
        if (length(sql) > n) fail("a comparison needs one date")
        list(sql = paste(sql, collapse = ", "), nan = FALSE)
    }
    ## (the core writes the condition; see xtx_sql_condition() in C)
    condition <- function(op, a, b = list(sql = "", nan = FALSE), filter = FALSE) {
        .Call(C_xtx_c_sql_text, "condition", list(op, a$sql, a$nan, b$sql, b$nan, filter))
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
            return(xtx_sql_fn("!", tr(args[[1L]], FALSE)))
        }
        if (fn %in% c("&", "|") && length(args) == 2L) {
            return(xtx_sql_fn(fn, tr(args[[1L]], filter), tr(args[[2L]], filter)))
        }
        if (fn %in% c("==", "!=", "<", ">", "<=", ">=") && length(args) == 2L) {
            if (date(args[[1L]]) || date(args[[2L]])) {
                return(condition(fn, day(args[[1L]], 1), day(args[[2L]], 1), filter))
            }
            if (text(args[[1L]]) != text(args[[2L]])) fail("mixed text and numeric comparison")
            ## (the database orders text by its bytes, and R by its locale;
            ## a factor has no order)
            if (text(args[[1L]]) && !fn %in% c("==", "!=") && (!Sys.getlocale("LC_COLLATE") %in% c("C", "POSIX", "C.UTF-8") ||
                any(types[intersect(all.vars(e), names(types))] == "factor"))) {
                fail("R orders text by its locale")
            }
            return(condition(fn, operand(args[[1L]]), operand(args[[2L]]), filter))
        }
        if (fn == "%in%" && length(args) == 2L) {
            v <- args[[2L]]
            if (date(args[[1L]]) && !date(v)) return(condition(fn, day(args[[1L]]), day(v), filter))
            if (is.call(v) && identical(v[[1L]], as.name("c")) && xtx_base_call("c", env)) {
                v <- unlist(as.list(v)[-1L])
            }
            if (!(is.numeric(v) || is.character(v)) || anyNA(v) || !length(v)) {
                fail("%in% needs a vector of constants")
            }
            if (text(args[[1L]]) != is.character(v)) fail("mixed text and numeric membership")
            vals <- list(sql = xtx_sql_list(v), nan = FALSE)
            return(condition(fn, operand(args[[1L]]), vals, filter))
        }
        if (fn == "is.na" && length(args) == 1L) {
            a <- args[[1L]]
            if (date(a) || (is.name(a) && isTRUE(types[as.character(a)] %in% c("character", "factor", "logical", "integer")))) {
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
    wrap <- function(sql) if (bool) sprintf("(%s)", sql) else xtx_sql_fn("double", sprintf("(%s)", sql))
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
        return(list(sql = if (bool) xtx_sql_fn("column", x) else xtx_sql_number(x), inputs = x))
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
