# Validation run

[compare.sh](../../compare.sh) completed on 2027-01-01 from a fresh checkout at
`4cba1374`. It compares `ccaad2db` with main at `4f94fb5e`. Host: i9-13900K,
CPUs 0, 2, 4 and 6, [software versions](environment.txt). The CPU governor was
`powersave`, and the BLAS behind R's `libblas.so.3` was not identified. Avoid
conclusions from differences of a few percent.

## Correctness

* R: 33,233 checks in 197 files, no failures. `R CMD check --no-manual`: OK.
* Python: 5,197 passed, 344 skipped. Nearly all skips need PostgreSQL, MySQL,
  MariaDB, Trino or Spark, which were not set up.
* [Rational](oracle-1.tsv) and [quadratic](quadratics-1.tsv) references: both
  languages gave the same maximum errors at one and four threads. The largest
  relative error was 7.8e-16.
* [Reference fits](fit-1.tsv): all 32 converged, in six steps with two
  rejected trials.

## Speed

Ratios divide the candidate's time by main's. Below one is faster.

**Single operations.** [14 calls](products.tsv) in two process orders, 100,000
rows. The candidate was faster in 47 of 134 cases. It lost both orders in 84.

| Operation | Median | Range |
|---|---:|---:|
| Three-column signed Gram | 0.35 | 0.09–1.22 |
| Three-column quadratic diagonal | 0.90 | 0.05–1.27 |
| Negative Gram | 0.93 | 0.07–1.84 |
| Signed Gram | 0.95 | 0.16–1.83 |
| Prediction, one vector | 1.18 | 0.37–2.36 |
| Score | 1.67 | 0.45–3.29 |
| Prediction, eight vectors | 1.85 | 0.76–2.52 |
| Three-column score | 2.04 | 0.64–4.10 |
| Column sums | 2.29 | 0.19–3.84 |
| Quadratic diagonal on a design | 3.30 | 1.08–6.40 |

The correction made `score3` 7 to 15 times faster than `ce3f8e43` on designs
with factors. It remains slower than main in 11 of 12 cases.

**Logistic fits with 128 columns.** See the [ratios](comparison-tables.txt).
With factors, 0.16–0.91 at four threads and 0.45–1.04 at one. Continuous
designs took 1.09–1.29 at one thread. At four, R was faster and Python took
1.05–1.13.

**Weighted fits with factors.** Total time at 200,000 and five million rows,
[one](factor-fits-candidate-t1-nboth-fboth.medians.tsv) and
[four](factor-fits-candidate-t4-nboth-fboth.medians.tsv) threads.

| Candidate | Faster than main | Range |
|---|---:|---:|
| Prepared, R | 6 of 8 | 0.61–1.10 |
| Prepared, Python | 0 of 8 | 1.14–1.63 |
| Ordinary products | 0 of 16 | 1.37–6.6 |

Main runs its fused block in all of these. Its ordinary products were not
timed, so the last row does not show that ordinary code became slower.

**Memory.** Against `694750c2`, peak RSS growth for a Gram matrix of three
columns out of 256 [fell](selection.tsv) from 197,748 to 88 KiB in R and from
200,128 to 2,920 KiB in Python. Ordinary factor fits in R at five million rows
peaked at 2.2 to 2.4 times main's RSS.

## Open questions

1. **Python gains little from four threads.** Prepared solve times with one
   factor, in milliseconds:

   | Rows | Language | 1 thread | 4 threads | Speedup |
   |---|---|---:|---:|---:|
   | 200,000 | R | 48 | 14 | 3.4 |
   | 200,000 | Python | 46 | 46 | 1.0 |
   | 5,000,000 | R | 1,258 | 341 | 3.7 |
   | 5,000,000 | Python | 1,217 | 651 | 1.9 |

   The two agree on one thread. Main's block shows the same pattern. The cause
   is unknown and could lie in the binding or in the harness.
2. **Time main's ordinary products on the factor fits**, to compare ordinary
   code with ordinary code.
3. **Databases** other than DuckDB need a run on this revision.
