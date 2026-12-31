#' Inspect a prepared computation
#'
#' Inspect the bound program without running it, reading its data or sending
#' a database query.
#'
#' @param step A prepared evaluator from [design_prepare()] or a bound
#'   [design_compile()] function.
#' @param outputs A character vector of selected output names, in order.
#'   The default includes every output.
#' @return A list with the backend (`memory` or `duckdb`), a `grouped` flag,
#'   the number of stages (two with `then`), the selected output names and
#'   their final reductions. A `transpose` multiplies a transposed design by
#'   one column. A `crossprod` combines two designs or grouped results.
#' @examples
#' step <- design_prepare(function(X) list(G = crossprod(X)), diag(2), coefficients = NULL)
#' design_explain(step)
#' @export
design_explain <- function(step, outputs = NULL) {
    plan <- attr(step, "xtx_program", exact = TRUE)
    if (!is.function(step) || is.null(plan)) stop("Supply a prepared evaluator.")
    plan$outputs <- xtx_output_names(outputs, plan$outputs)
    plan$reductions <- plan$reductions[plan$outputs]
    plan
}
