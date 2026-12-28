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
## products and decompositions, columns, groupings and remote designs, and
## has an internal function for each operation xtx.fit is written with:
## bare group codes and keys (group_codes.R), rows with their columns
## (rows.R), col_math(), pivoted_chol(), and the remote path of
## design_frame() (remote_resolve.R). See NAMESPACE for the public API.

#' XtX: Fast and Memory-Efficient Algebra on Model Matrices
#'
#' Builds model matrices that are identical, bit for bit, to those of
#' [stats::model.matrix()], faster, and offers algebra on the design
#' without forming the dense matrix.
#'
#' [design_matrix()] builds the design. [design_matrices()] aligns it
#' with the response, weights and offset. [design_products()] requests
#' several products together, including predictions and their variances,
#' or a loss and its derivatives. For repeated calls on the same rows
#' see [design_prepare()]. For streamed data see [design_reduce()].
#'
#' @section Options:
#' The options of the package, set with [options()] as in
#' `options(xtx.threads = 4)`:
#'
#' * `xtx.threads` (default: half of the available threads, rounded up, as
#'   in fixest; one thread during `R CMD check`): the number of threads of
#'   the dense fill and of the kernels: an integer, `0` for all available
#'   threads, or a number strictly between 0 and 1 for that fraction of
#'   them (rounded up). The available threads are those OpenMP reports,
#'   capped by the environment variable `OMP_THREAD_LIMIT`; without OpenMP,
#'   or in a forked process (a worker of `parallel::mclapply()`), one. A
#'   larger number is capped, and an invalid value is an error at the next
#'   operation. This is not the number of threads of the BLAS. While
#'   several threads of XtX split the rows, OpenBLAS and Apple's
#'   Accelerate (since macOS 15) are kept to one thread, then given back
#'   their threads. With one thread of XtX, they still use their own
#'   threads for the numeric columns in products such as `crossprod()` and
#'   in `qr()`, which helps wide designs, but not in the variances of
#'   predictions (`diag_xvxt` in [design_products()]). To run everything on one thread, also set the
#'   environment variable `OMP_NUM_THREADS=1` or `OPENBLAS_NUM_THREADS=1`.
#' * `xtx.dedup` (default `"auto"`): whether the kernels compute once per
#'   group of rows whose inputs are identical: `"auto"` when the work saved
#'   certainly pays for hashing every row, `TRUE` always, `FALSE` never. See
#'   the section Repeated rows of [design_methods].
#' * `xtx.structured` (default `TRUE`): `FALSE` turns off the
#'   column-structured kernels of the products with finite designs; the
#'   kernels that compute row by row are used instead.
#' * `xtx.chunk_size` (default `250000`): the rows per batch when variables
#'   of a remote design are evaluated in R; the default of the argument
#'   `chunk_size` of [design_matrix()].
#' * `xtx.remote_max_rows` (default `1e5`): the most rows of a remote design
#'   that `as.matrix()` and the conversion to a sparse matrix collect in
#'   memory without `force = TRUE`.
#' * `xtx.remote_compress` (default `"auto"`): whether the products of a
#'   remote design are computed from its distinct rows: `"auto"` (by the
#'   rule of each operation), `TRUE` (always) or `FALSE` (never); another
#'   value is an error. See the section Compression of remote designs of
#'   [design_methods].
#' * `xtx.remote_compress_ratio` (unset by default): when set, `"auto"`
#'   compresses only when the distinct rows are also at most that fraction
#'   of the rows.
#' * `xtx.remote_compress_max` (default `1e6`): the most distinct rows that
#'   a compressed product may have.
#'
#' The dense fill and the row-wise kernels (`%*%`, `diag_xvxt` in
#' [design_products()]) compute each row independently, so their results do
#' not depend on the number of threads. One exception: the dense columns of
#' `diag_xvxt` go through the BLAS, and a BLAS that runs on
#' several threads of its own (OpenBLAS built with OpenMP, for example) can
#' change the last digits between one thread and several. Sums over rows
#' (`crossprod()`, `colSums()` and `colMeans()`, with or without groups)
#' split the rows into fixed blocks, one per thread, whose sums are added
#' in a fixed order: results are identical for a given number of threads,
#' and can differ in the last digits between numbers of threads. Small
#' problems run on one thread.
#'
#' @useDynLib XtX, .registration = TRUE, .fixes = "C_"
#' @import stats
#' @keywords internal
"_PACKAGE"
