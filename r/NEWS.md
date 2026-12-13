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
* Remote designs on a 'DuckDB' table, a SQL query or 'Parquet' files.
