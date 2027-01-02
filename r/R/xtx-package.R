## Names after the rename design.matrix -> XtX (Kata design.matrix#c8wd).
## Public functions kept their names (design_matrix(), design_column(),
## col_*(), group_*(), ...). Everything else moved to the XtX prefix:
##
##   classes   design_matrix -> xtx_matrix, dm_remote -> xtx_remote,
##             dm_remote_table -> xtx_remote_table, design_column ->
##             xtx_column, design_groups -> xtx_groups, design_plan ->
##             xtx_plan, design_qr -> xtx_qr, design_formula -> xtx_formula,
##             design_lm, design_glm, design_lm_fe, design_glm_fe -> xtx_lm,
##             xtx_glm, xtx_lm_fe, xtx_glm_fe (and summary.*); every other
##             dm_* class (dm_remote_exclude, dm_fe_op, ...) -> xtx_*
##   internal  dm_ -> xtx_, dmp_ -> xtx_p_ (primitives), dmc_ -> xtx_c_
##             (remote columns), dmfit_ -> xtx_fit_, dmglm_ -> xtx_glm_,
##             dmqr_ -> xtx_qr_; two names that would collide keep an infix:
##             dmglm_working() -> xtx_glm_working_memory() (the C entry
##             dm_glm_working is xtx_glm_working), and the row-dedup
##             dm_groups() -> xtx_dedup_groups() (xtx_groups is the class)
##   C         dm_* entry points -> xtx_*, DM_* macros -> XTX_*, dm.h -> xtx.h
##   options   design.matrix.* -> xtx.*; environment DESIGN_MATRIX_* -> XTX_*
##   DuckDB    temporary names __dm_* -> __xtx_*, dm_* macros/tables -> xtx_*
##
## The fits (design_lm(), design_glm(), their methods, checks and
## na.action) then moved to the package xtx.fit (Kata design.matrix#fvvj):
## lm_xtx(), glm_xtx(), internals xf_* (xtx_fit_* -> xf_*, other xtx_*
## of the fit files -> xf_*); the classes xtx_lm, xtx_glm, xtx_lm_fe and
## xtx_glm_fe are defined there.
##
## The fitting layers followed: weighted least squares, the input stage,
## the GLM families on columns, the absorption of fixed effects and
## their C kernels (the solver of the reduced system, the fused kernels of
## the fits) are in xtx.fit, internals xf_*. XtX keeps the designs, their
## products and decompositions, columns, groupings and remote designs. See
## NAMESPACE for the public API, the only one that xtx.fit calls.

#' XtX: Fast and Memory-Efficient Algebra on Model Matrices
#'
#' XtX computes products and summaries without forming the dense model
#' matrix. For supported formulas in memory, the entries of the dense
#' matrix match [stats::model.matrix()] exactly. See [design_matrix()].
#'
#' [design_matrix()] builds a design from a formula. [design_matrices()]
#' aligns it with the response, weights and offset. [design_blocks()]
#' builds columns from numeric vectors, factor codes or [design_groups()].
#' Both kinds of design support [ordinary matrix operations][design_methods].
#'
#' [design_prepare()] shares work across products, predictions and
#' reductions. Reusing a design with [gram_operator()] reuses its layout
#' when weights change. For streamed data see [design_reduce()].
#'
#' @section Numerical results:
#' With the same inputs and settings, checked local products and sums
#' give repeatable results. A local prepared function gives the same
#' value for an output requested alone or alongside other outputs.
#' Different thread counts or kernels can change rounding while keeping
#' the same accuracy target. See [design_methods] for grouped sums and
#' database arithmetic.
#'
#' @section Options:
#' The options of the package, set with [options()] as in
#' `options(xtx.threads = 4)`:
#'
#' * `xtx.threads` (default: half of the available threads, rounded up,
#'   or fewer in a container with a smaller CPU limit (Linux) unless
#'   `OMP_NUM_THREADS` is set; one thread during `R CMD check`): the number of threads of
#'   the dense fill and of the kernels: an integer, `0` for all available
#'   threads, or a number strictly between 0 and 1 for that fraction of
#'   them (rounded up). Availability follows the processor count reported by
#'   OpenMP. When `OMP_NUM_THREADS` is set, XtX uses the larger of
#'   that setting and the configured team size. `OMP_THREAD_LIMIT`
#'   caps both. Some packages
#'   (`mgcv::gam()`) put OpenMP on one thread for the rest of the session: the
#'   default follows, and a number given here does not. Without OpenMP,
#'   or in a forked process (a worker of `parallel::mclapply()`), one. A
#'   larger number is capped, and an invalid value is an error at the next
#'   operation. Sibling hardware threads can share a core. In a restricted
#'   job, set the BLAS thread limit separately before starting R. While
#'   several threads of XtX split the rows, OpenBLAS and Apple's
#'   Accelerate (since macOS 15) are kept to one thread, then given back
#'   their threads. With one thread of XtX, they still use their own
#'   threads for the numeric columns in products such as `crossprod()` and
#'   in `qr()`, which helps wide designs, but not in the variances of
#'   predictions ([quadratic_diagonal()]). To run everything on one thread, also set the
#'   environment variable `OMP_NUM_THREADS=1` or `OPENBLAS_NUM_THREADS=1`.
#' * `xtx.dedup` controls reuse of identical rows. The default `"auto"`
#'   estimates the benefit for combinations of designs. Use `TRUE` to
#'   request grouping for full predictions and quadratic diagonals on
#'   structured designs, or `FALSE` to bypass it. See the section Repeated
#'   rows of [design_methods].
#' * `xtx.structured` (default `TRUE`): `FALSE` turns off the
#'   column-structured kernels of the products with finite designs; the
#'   kernels that compute row by row are used instead.
#' * `xtx.chunk_size` (default `250000`): the rows per batch when variables
#'   of a remote design are evaluated in R in batches; the default of the
#'   argument `chunk_size` of [design_matrix()].
#' * `xtx.remote_max_rows` (default `1e5`): the most rows of a remote design
#'   that `as.matrix()` and the conversion to a sparse matrix collect in
#'   memory without `force = TRUE`.
#' * `xtx.remote_compress_max` (default `1e6`): the most distinct rows that
#'   `design_reduce(compress = TRUE)` may have.
#'
#' @useDynLib XtX, .registration = TRUE, .fixes = "C_"
#' @import stats
#' @keywords internal
"_PACKAGE"
