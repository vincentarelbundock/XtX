#' Prepare a design for repeated evaluations and products
#'
#' Validates the design once, promotes integer matrices, records the
#' indicator blocks and prepares arguments for matrix-free products.
#' Pass the result to [design_eval()] or
#' [gram_operator()]. A plan holds ordinary R references and can be
#' serialized. Treat it and its inputs as read-only. Native dense operations
#' reuse panel storage across calls. Scratch is omitted from serialization.
#' R callbacks use separate storage. This prepares products
#' for fixed rows. The formula plan from `design_matrix(..., output = "plan")`
#' instead records how to build a design on new rows.
#' @param x A nonempty finite in-memory design or numeric matrix.
#' @param cells Allow [gram_operator()] to cache the observed factor
#'   combinations or pairwise blocks on first use. Set to FALSE to avoid this setup for
#'   designs with mostly unique combinations. Single-factor shortcuts
#'   are independent of this option.
#' @return An opaque design plan. Preparing a plan again returns it unchanged.
#' @examples
#' plan <- design_prepare(design_matrix(~ wt * factor(cyl), mtcars))
#' design_eval(plan, rhs = mtcars$mpg)
#' @export
design_prepare <- function(x, cells = TRUE) {
    if (inherits(x, "xtx_execution")) {
        if (!missing(cells)) stop("Set cells when preparing the original design.")
        return(x)
    }
    checkmate::assert_flag(cells)
    if (xtx_is_remote(x) || !(inherits(x, "xtx_matrix") || xtx_is_sub(x) ||
                              is.matrix(x) && is.numeric(x))) stop("Supply an in-memory design.")
    if (!nrow(x) || !ncol(x) || !design_finite(x)) stop("Supply a nonempty finite design.")
    if (is.matrix(x) && !is.double(x)) storage.mode(x) <- "double"
    blocks <- design_blocks(x)
    args <- if (inherits(x, "xtx_matrix") && jac_kernel_ok(J <- as_jac(x))) jac_args(J)
    structure(list(x = x, blocks = blocks, args = args,
                   cells = new.env(parent = emptyenv()), joint = cells),
              class = "xtx_execution")
}

xtx_vector_arg <- function(v, n) {
    checkmate::assert_numeric(v, len = n, finite = TRUE, any.missing = FALSE)
    if (!is.null(dim(v))) stop("Expected a vector.")
    as.double(v)
}

xtx_rhs_arg <- function(v, n) {
    if (is.null(dim(v))) return(xtx_vector_arg(v, n))
    checkmate::assert_matrix(v, nrows = n, min.cols = 1L)
    checkmate::assert_numeric(v, finite = TRUE, any.missing = FALSE)
    if (!is.double(v)) storage.mode(v) <- "double"
    v
}

xtx_rhs_result <- function(z, v, cn) {
    if (is.matrix(v)) {
        if (!is.matrix(z)) dim(z) <- c(length(z) %/% ncol(v), ncol(v))
        dimnames(z) <- if (!is.null(cn) || !is.null(colnames(v))) list(cn, colnames(v))
    } else {
        if (!is.null(dim(z))) z <- as.vector(z)
        names(z) <- cn
    }
    z
}

xtx_score_groups <- function(by, n) {
    if (is.null(by)) return(list(n = 0L))
    if (!is.atomic(by) || !is.null(dim(by)) || length(by) != n || anyNA(by))
        stop("Supply one nonmissing group per row.")
    labels <- unique(by)
    list(code = match(by, labels), n = length(labels), labels = as.character(labels))
}

xtx_label_products <- function(out, x, groups, rhs = NULL) {
    cn <- colnames(x)
    if (!is.null(out$gradient)) names(out$gradient) <- cn
    if (!is.null(out$diagonal)) names(out$diagonal) <- cn
    if (!is.null(out$info)) dimnames(out$info) <- list(cn, cn)
    if (!is.null(out$scores)) dimnames(out$scores) <- list(groups$labels, cn)
    if (!is.null(out$transpose)) dimnames(out$transpose) <- list(cn, colnames(rhs))
    out
}

xtx_products <- function(plan, rhs, weights, outputs, groups) {
    x <- plan$x
    n <- nrow(x)
    gram <- "info" %in% outputs
    diagonal <- "diagonal" %in% outputs
    if (is.null(rhs) && any(c("transpose", "scores") %in% outputs)) stop("Supply right hand sides.")
    if (!is.null(rhs)) {
        rhs <- xtx_rhs_arg(rhs, n)
        if (!is.matrix(rhs)) rhs <- matrix(rhs, n)
        if (!"transpose" %in% outputs) {
            rhs <- if (groups$n) rhs[, 1L, drop = FALSE]
        }
    }
    if (!is.null(weights)) weights <- xtx_vector_arg(weights, n)
    else if (gram || diagonal) weights <- rep(1, n)
    need_diag <- diagonal && !gram
    out <- .Call(C_xtx_products, plan, rhs, weights, gram, need_diag, groups$code, groups$n)
    if (is.null(out)) {
        out <- list()
        if (!is.null(rhs)) out$transpose <- crossprod(x, rhs)
        if (gram) out$info <- if (is.matrix(x)) crossprod(x, weights * x) else crossprod(x, weights = weights)
        if (need_diag) out$diagonal <- gram_diagonal(x, weights)
        if (groups$n) out$scores <- xtx_score_sum(x, rhs[, 1L], groups)
    } else {
        if (!is.finite(out$value)) stop("Invalid design rows.")
        out$value <- out$gradient <- NULL
    }
    if (gram && diagonal) out$diagonal <- diag(out$info)
    xtx_label_products(out[outputs], x, groups, rhs)
}

xtx_score_sum <- function(x, g, groups) {
    if (is.matrix(x)) return(rowsum(x * g, groups$code))
    design_statistic(x, by = groups$code, weights = g)
}
