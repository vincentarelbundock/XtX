# Checked sparse quadratic products

These benchmarks compare the frozen worktree (`after`) with two isolated copies. The first applies only `3559a188` to `c/src/rows.c`. The second also caps a sparse block at the ceiling of rows per requested worker, with the existing 2,048-row maximum. For n=2,049 and four workers the fixed block uses 2,048 rows plus a one-row tail. The cap gives blocks of 513, 513, 513 and 510.

Run in the comparison directory with the `after` tree already built. `review/build.sh` synchronizes canonical C, compiles a private Python extension with GCC and Meson, and puts it in the copy. `$XTX_ENV` supplies the Python runtime and installed packages.

```sh
bash review/quad-build.sh
source $XTX_ENV
python -BS review/quadratic.py
bash review/quad-balance.sh
```

The measured operation is Python `XtX.quadratic_diagonal(D,V)` on a prebuilt direct design with an intercept and one numeric variable. Mixed and indicator designs add treatment columns. The interaction also includes factor-specific slopes. The contrast cases use a dense table of dyadic values. V is a dense, nonsymmetric matrix of dyadic values. Every output is checked against the explicit dense expression for every row. The worker also compares the full output byte digest across builds.

Paired workers alternate A–B–B–A for each case. Each batch discards a warm call and reports the median of seven calls in microseconds. Summary times average the two batch medians by build. Ratios divide each candidate time by its own baseline, with separate AB and BA ratios to show sensitivity to order. Files ending in `-raw.tsv` retain the individual batch medians. CPU 2 handles the one-thread runs. Four-thread runs use CPUs 0, 1, 2 and 6, with passive OpenMP waiting and single-thread BLAS. These are short, shared-host diagnostics. Large differences between AB and BA limit interpretation.

The fixed block substantially slowed the 2,048 × 97 and 2,049 × 97 contrast cases with four threads (2.61× and 2.56× baseline time). The capped block used 0.93× and 0.99× the respective baseline. The 512 × 97 case was inconclusive under the cap (1.27× in AB order and 0.92× in BA). At 40,000 rows on one thread the cap preserved the gains for the mixed design (0.55×) and interaction (0.66×). Both variants matched all dense references and hashes. The cap specifically addresses too few blocks on short inputs. A partial final block on more than one wave of blocks can still imbalance workers.
