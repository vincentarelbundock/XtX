#' Prepare a design for repeated evaluations and products
#'
#' Validates the design once, promotes integer matrices, records the
#' indicator blocks and prepares arguments for matrix-free products.
#' Pass the result to [design_products()] or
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
#' design_products(plan, y = mtcars$mpg, outputs = c("xtx", "xty"))
#' @export
design_prepare <- function(x, cells = TRUE) {
    if (inherits(x, "xtx_execution")) {
        if (!missing(cells)) stop("Set cells when preparing the original design.")
        return(x)
    }
    checkmate::assert_flag(cells)
    xtx_execution_plan(x, cells) %||% stop("Supply a nonempty finite design.")
}

## The plan of a design, or NULL when it is empty or not finite.
xtx_execution_plan <- function(x, cells = TRUE) {
    if (inherits(x, "xtx_execution")) return(x)
    if (xtx_is_remote(x) || !(inherits(x, "xtx_matrix") || xtx_is_sub(x) ||
                              is.matrix(x) && is.numeric(x))) stop("Supply an in-memory design.")
    if (!nrow(x) || !ncol(x) || !design_finite(x)) return(NULL)
    if (is.matrix(x) && !is.double(x)) storage.mode(x) <- "double"
    blocks <- design_blocks(x)
    args <- if (inherits(x, "xtx_matrix") && jac_kernel_ok(J <- as_jac(x))) jac_args(J)
    structure(list(x = x, blocks = blocks, args = args,
                   cells = new.env(parent = emptyenv()), joint = cells),
              class = "xtx_execution")
}

xtx_vector_arg <- function(v, n, finite = TRUE) {
    checkmate::assert_numeric(v, len = n, finite = finite, any.missing = !finite)
    if (!is.null(dim(v))) stop("Expected a vector.")
    as.double(v)
}

xtx_rhs_arg <- function(v, n, finite = TRUE) {
    if (is.null(dim(v))) return(xtx_vector_arg(v, n, finite))
    checkmate::assert_matrix(v, nrows = n, min.cols = 1L)
    checkmate::assert_numeric(v, finite = finite, any.missing = !finite)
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
    # One pass for the codes of the sorted groups, then their order of
    # appearance, which the first rows usually give.
    if (is.factor(by) || (is.null(attributes(by)) && (is.numeric(by) || is.character(by)))) {
        g <- xtx_fe_code(by)
        first <- unique(g$codes[seq_len(min(n, 32 * g$G))])
        if (length(first) < g$G) first <- unique(g$codes)
        rank <- integer(g$G)
        rank[first] <- seq_len(g$G)
        return(list(code = .Call(C_xtx_fe_recode, g$codes, rank), n = g$G, labels = as.character(g$levels[first])))
    }
    labels <- unique(by)
    list(code = match(by, labels), n = length(labels), labels = as.character(labels))
}

xtx_score_sum <- function(x, g, groups) {
    if (is.matrix(x)) return(rowsum(x * g, groups$code))
    # The kernel of design_statistic() on the codes, without its checks and
    # names: on few rows they took longer than the pass over the rows.
    if (inherits(x, "xtx_matrix") && is.null(xtx_fold_of(x)) && xtx_colsums_struct_ok(x, groups$n))
        return(xtx_gsums_memory(x, g, list(list(G = groups$n, codes = groups$code)))$gs[[1L]]$S)
    design_statistic(x, by = groups$code, weights = g)
}
