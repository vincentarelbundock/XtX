# XtX 0.0.1.7

* `design_products()` computes selected products together, including
  predictions and their variances, weighted crossproducts, and a loss
  and its derivatives. It replaces `augmented_gram()` and the development
  interface `design_eval()`. Request `c("xtwx", "xtwy", "ytwy")` for the
  weighted moments. Compute the centered total sum of squares separately.
* `row_kernel()` supplies Gaussian, logit, Poisson and Huber losses.
  `design_prepare()` reuses a design across evaluations and
  `gram_operator()` applies a weighted Gram without forming it.
* `design_reduce()` combines batch results from readers, Arrow, DuckDB
  and Parquet.
* `quadratic_diagonal()` and predictions with their variances are much faster
  with `options(xtx.threads = 1)` when R uses a BLAS with OpenMP threads.
  They now keep that BLAS to one thread, so designs with hundreds of numeric
  columns can be slower. `?XtX` describes the threads of the BLAS.

# XtX 0.0.1.1

* `design_matrices()` returns the design matrix of a formula with the
  response, weights and offset of the same rows.
* In a forked process, such as a worker of `parallel::mclapply()`, XtX uses
  one thread. Before, a worker could hang forever when the parent process had
  already used several threads.
* Faster `crossprod()`, products `X %*% b` and `gram_diagonal()` for designs
  with factors. `gram_diagonal()` and some weighted cross-products can differ
  from those of earlier versions in the last digits.

# XtX 0.0.1

* First release.
* `design_matrix()` builds model matrices identical, bit for bit, to those
  of `stats::model.matrix()`, with a multi-threaded fill and reusable plans
  for new data.
* Products with the design without forming the dense matrix: `%*%`,
  `crossprod()`, `colSums()`, `augmented_gram()`, `gram_diagonal()`,
  `quadratic_diagonal()`, `bilinear_diagonal()`, and QR decompositions with
  their `qr.*()` methods.
* Groupings and grouped statistics: `design_groups()`, `design_statistic()`.
* `design_finite()` finds the rows with non-finite values.
* Remote designs on a 'DuckDB' table or view, or 'Parquet' files.
