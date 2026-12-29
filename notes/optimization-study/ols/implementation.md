# Integrated DuckDB measurements

These results compare the working tree with the pre-change XtX build at a39554c, using R and DuckDB 2.0.0 with eight engine threads. Run the scripts at the repository root, with the desired installed package first on R_LIBS and OPENBLAS_NUM_THREADS=1. The old and new builds ran in separate processes with the same data generation seed. The measured values are medians in milliseconds.

| 10 million rows | Earlier build | Optimized build |
|---|---:|---:|
| OLS from formula through coefficients and covariance | 56 | 42 |
| dbreg moments in the corresponding OLS run | 41 | 42 |
| Six moments, including the row count | 68 | 46 |
| Weighted Gram with two integer predictors | 143 | 49 |
| Within-group Gram with three columns and 2,000 known groups | 89 | 49 |

[OLS](integrated.R) creates a fresh design on every call and includes the fit, rank checks, and covariance calculation used by the dbreg benchmark. It alternates the order at random in nine measured rounds after one warmup, checking both fits against the same reference. Both methods use the existing table. These measurements support parity on this workload. They do not establish a general advantage over dbreg.

[Reductions](reductions.R) uses prebuilt designs and seven measured rounds after a warmup. Provide a path as the first argument to save the reference results from each build, then compare them with all.equal at tolerance 1e-7. The reference results agreed across builds. The within-group test uses an already known group count. Unknown cardinalities keep the grouped join. Timings preceded the final change that returns the row count with the covariance query.

[OLS observations](fits.csv) and [reduction observations](reductions.csv) contain the individual elapsed times. Host and engine caches, floating-point order and other CPU load can affect results. The individual savings overlap.
