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
