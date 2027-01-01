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
    vars <- if (inherits(x, "xtx_matrix")) xtx_vars(x)
    ## Never dispatch a replacement method on the private frame.
    frame_class <- attr(vars, "class")
    if (!is.null(frame_class)) vars <- unclass(vars)
    if (
        !inherits(x, "xtx_matrix") ||
            xtx_is_comb(x) ||
            identical(x$path, "dense") ||
            !is.list(vars) ||
            is.null(names(vars))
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
    bad <- setdiff(nms, names(vars))
    if (length(bad)) {
        stop(
            sprintf(
                "Not a variable of the design: %s (its variables: %s).",
                paste0("\"", bad, "\"", collapse = ", "),
                paste0("\"", names(vars), "\"", collapse = ", ")
            ),
            call. = FALSE
        )
    }
    n <- x$n
    encoded <- xtx_layout(x)$nlevs[match(nms, names(vars))] > 0L
    for (nm in nms[encoded]) {
        ## Raw integer membership may have been recoded. A factor carries
        ## the domain needed to check the replacement against the layout.
        if (!is.factor(vars[[nm]]) && !is.logical(vars[[nm]])) {
            stop("Rebuild the block with its new codes using design_blocks().", call. = FALSE)
        }
    }
    for (nm in nms) {
        vars[[nm]] <- xtx_replace_var(vars[[nm]], vals[[nm]], n, nm)
    }
    attr(vars, "class") <- frame_class
    out <- xtx_new_design(xtx_design_terms(x), vars, x$contrasts, setup = .subset2(x, "setup"), path = x$path,
                          owned = xtx_frame_owner(x), n = n)
    ## Only the symbolic change of basis survives a replacement. Each
    ## design computes its own shift and owns its own centered rows.
    proofs <- xtx_layout_cache(x)$center_closed
    if (!is.null(proofs)) out$cache$center_closed <- proofs
    out$alignment <- xtx_row_alignment(x)
    for (f in c("training_terms", "frame_terms", "plan", "data_inputs")) {
        if (!is.null(x[[f]])) out[[f]] <- x[[f]]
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

## The new value `new` of the variable `old` of a design with n rows (see
## design_replace()): checked, recycled from one value (row) to n, with the
## attributes the kernels read (contrasts, dimensions) of `old`.
xtx_replace_var <- function(old, new, n, nm) {
    what <- function(msg) stop(sprintf("The new value of \"%s\" %s.", nm, msg), call. = FALSE)
    if (is.factor(old)) {
        if (!is.factor(new) || !identical(levels(new), attr(old, "levels")) || !identical(class(new), class(old))) {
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
    old <- xtx_method_input(old)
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
