#' Designs with some variables replaced
#'
#' `design_replace()` returns the design `x` with new values for some of its
#' variables: the same rows, columns, contrasts and set-up, and products
#' with it equal to those of the design of a model frame with these values.
#' The variables are those of the model frame of `x`, as it names them
#' (`"splines::ns(x, df = 3)"`, say, for the basis of a spline), so a
#' transformation is replaced by its values, which the caller computes (for
#' a fitted model, with the parameters the model frame keeps: its
#' `predvars`). The other variables are those of `x`, shared, not copied,
#' and the new design shares the set-up of `x` and what is cached with it,
#' so that designs of the same model at many values of a few variables (the
#' counterfactual predictions of a treatment at each value of a grid, say)
#' cost little more than the products with them: the interactions of the
#' replaced variables with the others are never formed.
#'
#' @param x A design in memory, from [design_matrix()] (not a dense design
#'   nor a combination of designs).
#' @param values A list of the new values, named by the variables of the
#'   model frame of `x` they replace (a list rather than arguments, so that
#'   any name of a variable can be used). For a numeric variable, a numeric vector (or matrix,
#'   for a matrix variable such as a spline basis, with as many columns),
#'   with one value (row) per row of `x`, or a single value (row), the same
#'   in every row. For a factor, a factor with the same levels and class,
#'   of length `nrow(x)` or 1.
#' @return A design with the rows and columns of `x`.
#' @examples
#' d <- data.frame(y = rnorm(20), a = runif(20), f = gl(2, 10))
#' fit <- lm(y ~ splines::ns(a, 3) * f, data = d)
#' D <- design_matrix(fit, newdata = d)
#' ## the design with a = 0.5 in every row: the basis at 0.5, from the
#' ## parameters of the model frame
#' pv <- attr(terms(fit), "predvars")[[3L]]
#' basis <- eval(pv, list(a = 0.5))
#' D05 <- design_replace(D, list("splines::ns(a, 3)" = basis))
#' all.equal(drop(D05 %*% coef(fit)),
#'           unname(predict(fit, transform(d, a = 0.5))))
#' @noRd
design_replace <- function(x, values) {
    if (
        !inherits(x, "xtx_matrix") ||
            xtx_is_comb(x) ||
            identical(x$path, "dense") ||
            !is.list(x$vars) ||
            is.null(names(x$vars))
    ) {
        stop("`x` must be a design in memory from design_matrix().", call. = FALSE)
    }
    if (missing(values) || !length(values)) {
        return(x)
    }
    if (!is.list(values) || is.data.frame(values)) {
        stop("`values` must be a list of new values, named by variables of the design.", call. = FALSE)
    }
    vals <- values
    nms <- names(vals)
    if (is.null(nms) || !all(nzchar(nms)) || anyDuplicated(nms)) {
        stop("The new values must be named, once each, by variables of the design.", call. = FALSE)
    }
    bad <- setdiff(nms, names(x$vars))
    if (length(bad)) {
        stop(
            sprintf(
                "Not a variable of the design: %s (its variables: %s).",
                paste0("\"", bad, "\"", collapse = ", "),
                paste0("\"", names(x$vars), "\"", collapse = ", ")
            ),
            call. = FALSE
        )
    }
    n <- x$n
    vars <- x$vars
    ## numeric variables given one value (row) for every row, and factors
    ## given one level: products fold them into the coefficients (xtx_fold())
    single <- vapply(nms, function(nm) xtx_is_single(vars[[nm]], vals[[nm]], n), NA)
    for (nm in nms) {
        vars[[nm]] <- xtx_replace_var(vars[[nm]], vals[[nm]], n, nm)
    }
    out <- xtx_new_design(xtx_design_terms(x), vars, x$contrasts, setup = x$setup, path = x$path)
    ## (the scans of the variables of x, if x was checked: those of the
    ## variables not replaced are not redone, see xtx_struct_ok())
    if (is.environment(x$cache)) {
        out$cache$struct_scan <- x$cache$struct_scan
    }
    for (f in c("training_terms", "frame_terms", "plan", "data_inputs")) {
        if (!is.null(x[[f]])) out[[f]] <- x[[f]]
    }
    if (any(single) && isTRUE(getOption("xtx.fold", TRUE))) {
        const <- nms[single]
        ## (a factor: the index of its level)
        cv <- lapply(const, function(nm) {
            if (is.factor(vals[[nm]])) as.integer(vals[[nm]]) else as.double(vals[[nm]])
        })
        names(cv) <- const
        out$fold <- xtx_fold(x, out$vars, cv, base = if (all(single)) x$vars)
    }
    out
}

## The terms of a design: those it was built from, or those of its plan (the
## fast path of a plan applied to new data keeps only the plan).
xtx_design_terms <- function(x) x$training_terms %||% x$plan$terms

## terms(D): the terms of a design, with the predvars that fix the parameters
## of its transformations (see design_matrix()).
#' @exportS3Method stats::terms
terms.xtx_matrix <- function(x, ...) xtx_design_terms(x)

#' @exportS3Method stats::terms
terms.xtx_remote <- function(x, ...) xtx_design_terms(x)

## Is `new` one value (row) for a numeric variable `old` of a design with n > 1
## rows, or one level for a factor (see design_replace())?
xtx_is_single <- function(old, new, n) {
    if (n <= 1L) {
        return(FALSE)
    }
    if (is.factor(old)) {
        return(is.factor(new) && length(new) == 1L && !is.na(new))
    }
    if (!is.numeric(old) || !is.numeric(new) || is.factor(new)) {
        return(FALSE)
    }
    if (is.matrix(old)) {
        (is.matrix(new) && nrow(new) == 1L) || (!is.matrix(new) && length(new) == ncol(old))
    } else {
        is.null(dim(new)) && length(new) == 1L
    }
}

## Folding variables that are the same in every row (design_replace() with a
## single value, such as a treatment set to one value for every unit). In a
## term with such a variable, each row's columns are the products of the
## variable's value(s) and the term's other columns, so the design is a
## reduced design (the variables set to 1, which shrinks each term by their
## number of columns) times a map of its columns: column j of the design is
## column idx[j] of the reduced design times mult[j], the product of the
## values of the folded variables that column j involves (for a factor set
## to one level, the entry of that level's row of the contrast its term
## uses: a factor can be coded with contrasts in one term and with all its
## levels in another). Products with the
## design are then products with the reduced design: X b = X_red b_red, with
## b_red = rowsum(mult * b, idx), and the grouped sums of the design are
## those of the reduced design, expanded. Returns list(red, idx, mult), or
## NULL when the map cannot be made.
##
## The reduced set-up and the map depend on the set-up and on which
## variables are folded only, so they are kept with the set-up; the reduced
## design is kept in the cache of `x` when only folded variables were
## replaced (base: the variables of x, identical() to those it was made from).
xtx_fold <- function(x, vars, cv, base = NULL) {
    const <- names(cv)
    key <- paste(sort(const), collapse = "\r")
    shared <- attr(x$setup, "xtx_shared")
    n <- x$n
    ## (a factor becomes a numeric variable of ones, and leaves the contrasts)
    ones <- function(v) if (is.matrix(v)) matrix(1, nrow(v), 1L) else rep(1, length(v))
    vars_red <- vars
    for (nm in const) {
        vars_red[[nm]] <- ones(vars[[nm]])
    }
    contr_red <- x$contrasts[setdiff(names(x$contrasts), const)]
    if (!length(contr_red)) {
        contr_red <- NULL
    }
    st <- if (!is.null(shared)) shared$fold[[key]]
    if (is.null(st)) {
        tt <- xtx_design_terms(x)
        if (is.null(tt)) {
            return(NULL)
        }
        red0 <- tryCatch(xtx_new_design(tt, vars_red, contr_red), error = function(e) NULL)
        if (is.null(red0)) {
            return(NULL)
        }
        map <- xtx_fold_map(x$setup, red0$setup, match(const, rownames(x$setup$factors)))
        if (is.null(map)) {
            return(NULL)
        }
        st <- c(list(setup = red0$setup, const = const), map)
        if (!is.null(shared)) shared$fold[[key]] <- st
    }
    red <- NULL
    hit <- if (!is.null(base) && is.environment(x$cache)) x$cache$fold_red[[key]]
    if (!is.null(hit) && identical(hit$base, base)) {
        red <- hit$red
    }
    if (is.null(red)) {
        red <- xtx_new_design(xtx_design_terms(x), vars_red, contr_red, setup = st$setup, path = x$path)
        if (is.environment(x$cache)) {
            red$cache$struct_scan <- x$cache$struct_scan
        }
        if (!is.null(base) && is.environment(x$cache)) x$cache$fold_red[[key]] <- list(base = base, red = red)
    }
    ## (the columns of `digit` follow the folded variables in the order the
    ## map was made with, kept in st$const)
    mult <- rep(1, length(st$idx))
    fac_rows <- rownames(x$setup$factors)
    for (j in seq_along(st$const)) {
        nm <- st$const[j]
        dg <- st$digit[, j]
        on <- dg > 0L
        if (is.factor(x$vars[[nm]])) {
            ## the level's row of the contrast of each column's term
            i <- match(nm, fac_rows)
            lev <- cv[[nm]]
            ct <- st$ctype[, j]
            v <- numeric(length(dg))
            for (code in unique(ct[on])) {
                cm <- if (code == 1L) x$setup$contr1[[i]] else x$setup$contr2[[i]]
                sel <- on & ct == code
                v[sel] <- xtx_contr_rows(cm, lev)[, dg[sel]]
            }
            mult[on] <- mult[on] * v[on]
        } else {
            mult[on] <- mult[on] * cv[[nm]][dg[on]]
        }
    }
    list(red = red, idx = st$idx, mult = mult, vars = vars)
}

## The fold of a design, if it has one and it is for this design: a design
## made from it by copying it (a subset of its rows, say) has other variables
## or columns, and its products ignore the fold.
xtx_fold_of <- function(d) {
    f <- d$fold
    if (is.null(f) || !identical(f$vars, d$vars) || length(f$idx) != ncol(d)) NULL else f
}

## The map of the columns of a design (set-up `s`) onto those of its reduced
## design (set-up `r`, the variables `cvi` with one column of ones): for each
## column, its column of the reduced design (idx) and, for each folded
## variable, the column of the variable it involves (digit, 1-based; 0 when
## its term does not have the variable) and, for a factor, the coding of the
## factor in the column's term (ctype: 1, contrasts; 2, all its levels);
## NULL when the set-ups do not match.
## Within a term the columns follow the variables of the term in order, the
## first varying fastest, each with its number of columns (a factor: those
## of its contrast in the term), as in R's model.matrix().
xtx_fold_map <- function(s, r, cvi) {
    if (anyNA(cvi) || !identical(s$nterms, r$nterms) || !identical(s$intercept, r$intercept)) {
        return(NULL)
    }
    fac <- s$factors
    width <- function(set, i, k) {
        if (set$nlevs[i] > 0L) {
            cm <- if (fac[i, k] == 1L) set$contr1[[i]] else set$contr2[[i]]
            if (is.null(cm)) NA_integer_ else xtx_contr_ncol(cm)
        } else {
            set$columns[i]
        }
    }
    p <- length(s$xnames)
    idx <- integer(p)
    digit <- ctype <- matrix(0L, p, length(cvi))
    pos <- 0L
    pos_r <- 0L
    if (isTRUE(s$intercept > 0L)) {
        idx[1L] <- 1L
        pos <- pos_r <- 1L
    }
    for (k in seq_len(s$nterms)) {
        if (k - 1L == s$rhs_response || s$count[k] <= 0L) {
            next
        }
        vk <- which(fac[, k] != 0L & s$columns != 0L)
        w <- vapply(vk, function(i) width(s, i, k), 1L)
        wr <- vapply(vk, function(i) width(r, i, k), 1L)
        if (anyNA(w) || anyNA(wr) || prod(w) != s$count[k] || prod(wr) != r$count[k]) {
            return(NULL)
        }
        if (!all(wr[vk %in% cvi] == 1L) || !all(wr[!vk %in% cvi] == w[!vk %in% cvi])) {
            return(NULL)
        }
        c0 <- seq_len(s$count[k]) - 1L
        stride <- cumprod(c(1L, w))[seq_along(w)]
        stride_r <- cumprod(c(1L, wr))[seq_along(wr)]
        ri <- integer(length(c0))
        for (j in seq_along(vk)) {
            dj <- (c0 %/% stride[j]) %% w[j]
            if (vk[j] %in% cvi) {
                digit[pos + c0 + 1L, match(vk[j], cvi)] <- dj + 1L
                ctype[pos + c0 + 1L, match(vk[j], cvi)] <- fac[vk[j], k]
            } else {
                ri <- ri + dj * stride_r[j]
            }
        }
        idx[pos + c0 + 1L] <- pos_r + ri + 1L
        pos <- pos + s$count[k]
        pos_r <- pos_r + r$count[k]
    }
    if (pos != p || pos_r != length(r$xnames)) {
        return(NULL)
    }
    list(idx = idx, digit = digit, ctype = ctype)
}

## The coefficients of the reduced design of a fold: B (p x K) to q x K.
xtx_fold_coef <- function(fold, B) {
    q <- length(fold$red$setup$xnames)
    out <- matrix(0, q, ncol(B))
    out[sort(unique(fold$idx)), ] <- rowsum(fold$mult * B, fold$idx, reorder = TRUE)
    out
}

## The new value `new` of the variable `old` of a design with n rows (see
## design_replace()): checked, recycled from one value (row) to n, with the
## attributes the kernels read (contrasts, dimensions) of `old`.
xtx_replace_var <- function(old, new, n, nm) {
    what <- function(msg) stop(sprintf("The new value of \"%s\" %s.", nm, msg), call. = FALSE)
    if (is.factor(old)) {
        if (!is.factor(new) || !identical(levels(new), levels(old)) || !identical(class(new), class(old))) {
            what("must be a factor with the levels and class of the variable")
        }
        if (length(new) == 1L && n != 1L) {
            new <- new[rep.int(1L, n)]
        }
        if (length(new) != n) {
            what(sprintf("must have %d values or one", n))
        }
        attr(new, "contrasts") <- attr(old, "contrasts")
        return(new)
    }
    if (!is.numeric(old)) {
        what("cannot be replaced: only numeric variables and factors can")
    }
    if (!is.numeric(new) || is.factor(new)) {
        what("must be numeric")
    }
    if (is.matrix(old)) {
        k <- ncol(old)
        if (!is.matrix(new)) {
            if (length(new) != k) {
                what(sprintf("must be a matrix with %d columns, or one row of %d values", k, k))
            }
            new <- matrix(new, nrow = 1L)
        }
        if (ncol(new) != k) {
            what(sprintf("must have %d columns", k))
        }
        if (nrow(new) == 1L && n != 1L) {
            new <- new[rep.int(1L, n), , drop = FALSE]
        }
        if (nrow(new) != n) {
            what(sprintf("must have %d rows or one", n))
        }
        out <- old
        attributes(new) <- NULL
        out[] <- as.double(new)
        storage.mode(out) <- "double"
        return(out)
    }
    if (!is.null(dim(new))) {
        what("must be a vector")
    }
    if (length(new) == 1L && n != 1L) {
        new <- rep.int(new, n)
    }
    if (length(new) != n) {
        what(sprintf("must have %d values or one", n))
    }
    as.double(new)
}
