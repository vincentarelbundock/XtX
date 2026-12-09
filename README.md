# xtx

`xtx` builds model matrices from a formula and data, and computes with them without forming the dense matrix. A design keeps the factor codes, the numeric variables and the contrasts; products, sums and quadratic forms are computed from them directly, skipping the zeros of the dummy columns. The dense matrix, when you ask for it, is identical bit for bit to `model.matrix()` in R and to formulaic's `model_matrix()` in Python. Products and sums agree with the dense computation up to floating point rounding.

The R and Python packages share the same C kernels (`c/`). Documentation, benchmarks and recipes: <https://vincentarelbundock.github.io/xtx>

## R

```r
# install.packages("remotes")
remotes::install_github("vincentarelbundock/xtx/r")
```

- `design_matrix()` builds a design from a formula and a data frame, from a fitted model (with the model's own coding, for new data), from a prepared plan, or from a DuckDB table or Parquet files.
- Base R methods work on a design without forming the dense matrix: `%*%`, `crossprod()`, `colSums()` and the other column and row summaries, `qr()`, subsetting with `[`, arithmetic, `with()` and `within()`.
- `quadratic_diagonal()`, `design_statistic()` (sums and means, by group), `design_moments()`, `design_groups()` and `design_finite()` cover the rest.
- `as.matrix()` returns the dense matrix and `as(D, "CsparseMatrix")` a sparse one, built column by column.
- `options(xtx.threads = )` sets the number of threads.

## Python

```bash
pip install "git+https://github.com/vincentarelbundock/xtx#subdirectory=python"
```

- `xtx.design_matrix()` builds a design from a formulaic formula and a pandas or polars data frame; `D.with_data()` applies it to new data.
- `D @ B`, `D.T @ Y`, `D.crossprod()`, `D.sum()` and `D.mean()` work without forming the dense matrix, as do `xtx.quadratic_diagonal()`, `xtx.design_statistic()`, `xtx.design_moments()` and `xtx.design_finite()`.
- `np.asarray(D)` returns the dense matrix, and `D.to_formulaic()` formulaic's `ModelMatrix` (pandas, polars, NumPy or SciPy sparse).
- `xtx.threads()` sets the number of threads.

Subsets, arithmetic on designs, `qr()`, fitted models, columns, groupings and out-of-core data are R only. See [`python/README.md`](python/README.md).
