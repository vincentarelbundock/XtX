# Streaming from DuckDB

For Parquet paths, DuckDB handles projection and filtering. Unweighted
Gaussian moments on eligible remote designs stay in SQL. For an Arrow
Table, RecordBatch or Dataset supplied with a prototype, XtX uses the
existing arrow package's scanner. For DuckDB batch reads with duckdb 1.5.6 or
newer, XtX prefers the optional nanoarrow package. The driver version
includes fixes for chunk sizes and releasing unfinished streams.
Other installations use the arrow record batch interface.

## Reproduce

Install this XtX checkout and xtx.fit, then run from an empty temporary
directory on Linux, adjusting CPU affinity for the machine.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ARROW_NUM_THREADS=1
bench=/path/to/XtX/notes/arrow-streaming
taskset -c 4 Rscript "$bench/fits.R"
taskset -c 4 Rscript "$bench/fetch.R"
for m in dbFetch record_batch nanoarrow; do
  taskset -c 4 Rscript "$bench/fetch.R" "$m"
done
taskset -c 4 Rscript "$bench/peak.R" 1
taskset -c 4 Rscript "$bench/peak.R" 6
# Run in separate R libraries with and without nanoarrow.
taskset -c 4 Rscript "$bench/batches.R" 6
Rscript "$bench/merge.R"
```

The first script creates wide.parquet, one million rows of 30 independent
Gaussian columns with 100,000 rows per group. Timings include one Gaussian
reducer fit after initial design setup, with five randomized repetitions.
One CPU, DBI 1.3.0, duckdb 2.0.0, nanoarrow 0.9.0, arrow 24.0.0, XtX
installed without R byte compilation. Other tests ran during some timings.
Treat small differences as indicative. Compare methods within each script.

## Where to compute the moments

Median milliseconds from fits.csv with one response and an intercept.

See fits.csv for measured times and numerical differences. The Dataset
uses the same projected columns as the manual reader. The latter assumes
a fixed schema and column order. Each run checks coefficients and covariance
against SQL and verifies that the fit takes one pass.

peak.R uses one or six symlinks to the same file. The latter exercises six
million logical rows with identical fragments. It does not simulate six
distinct files exceeding RAM or establish a memory bound. Arrow may read
ahead and DuckDB can buffer a complete result before returning batches.

## Fetching the same query

fetch.R keeps the DuckDB query, columns, batch size, reader interface,
and fitting algorithm identical. It includes query execution and conversion.
Each peak RSS measurement uses one fresh process with 29 predictors.

| DuckDB fetch method | 3 predictors (ms) | 29 predictors (ms) | Peak RSS (MiB) |
|---|---:|---:|---:|
| DBI dbFetch | 165 | 1166 | 775 |
| DuckDB record batch | 122 | 433 | 713 |
| DBI Arrow stream via nanoarrow | 124 | 418 | 587 |

Coefficients and covariance matched exactly. The two Arrow routes were
close in elapsed time. On a separate six-fragment test with the same
Gaussian moments computed in batches, peak RSS reached 560 MiB with
nanoarrow and 2,011 MiB with record batches. The automatic Gaussian SQL
path does not use either fetch method.

## Mergeable states experiment

merge.R uses a closure over the current public reducer to merge counts,
means and centered sums of squares. With observations near 1e9, the
variance agreed with var() within 1.3e-10 over 1, 10 and 100 batches.
Raw sums of squares lost precision. A possible extension is an optional
merge function with the first nonempty batch as its initial state,
preserving additive reduction by default. Finalization belongs with the
caller. This experiment adds no public API.
