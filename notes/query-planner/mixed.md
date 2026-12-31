# Mixed designs and prediction variances

**Recommendation.** Start with exact dependency checks on the supplied triangular factor. If an active set is closed under substitution, take the corresponding triangular block. Preserve the existing direct solver for other cases while evaluating reuse of orthogonal reductions across calls. Keep exact input partitions available for discrete rows. No new tuning parameter or production dispatch was added.

## Why a small triangular solve works

We want the squared norm of the row z satisfying z R = x. In increasing column order, a nonzero z[j] can affect later entries h with R[j,h] nonzero. Let A contain every column x can use for a particular categorical pattern, including all its numeric slopes. If R[A, outside A] is exactly zero, induction gives zero outside A throughout substitution in finite arithmetic. Solve on R[A,A] directly. The [follow-up probe](mixed-choices.py) checks whether the active submatrix preserves all outgoing nonzeros for each active row. A production version should avoid allocating a stack of dense blocks just to check eligibility, respect the supplied pivot, and validate nonfinite and overflow behavior.

A second option works even with coupling. Permute inactive columns first and active columns last and retriangularize with orthogonal row rotations. If R P = Q T, then (z Q) T = x P. The leading coordinates of z Q vanish and its norm equals that of z. Solve with the trailing block of T. The [C experiment](mixed.c) uses adjacent swaps and Givens rotations, with a private p by p scratch matrix per worker. For treatment coding there may be six active columns but only three distinct right-hand sides. Subtracting duplicate columns and retriangularizing the small system can compact it further. This last step gave inconsistent speed gains.

The exact dependency test uses the supplied factor, not inferred zeros from the formula. In a [separate R check](mixed-closure.csv) on 32 groups, separate group coefficients qualified for all 32 groups with Cholesky, and zero groups with base QR. Standard treatment coding qualified for neither. Tiny nonzero entries are dependencies. Do not round them away or switch a requested QR to Cholesky.

## Performance

The [main measurements](mixed.csv) cover 11 workloads with one and four XtX workers. The [follow-up](mixed-choices.csv) compares two additional strategies on ten workloads. Milliseconds are medians of five rotating-order calls on one machine, including pattern discovery and setup. One BLAS thread. The supplied factor is the upper Cholesky of X'X + I. The covariance comparator includes forming the covariance from this factor. The two scripts have separate direct baselines. The probes use complete finite inputs, scalar numeric components and indicator contrasts with no pivot or scales. They assume compact int dimensions. All timed results agreed with direct solves within relative tolerance 1e-9 and absolute tolerance 1e-14. These are research scripts with unchecked C interfaces, unsuitable for untrusted inputs.

| 100k rows, one worker | Direct ms | Dependency check or rotations ms | Reordered prefix ms |
|---|---:|---:|---:|
| Separate slopes and intercepts, 100 groups | 240.63 | 1.78 | 307.56 |
| Shared slopes and deviations, 100 groups | 244.92 | 17.61 | 314.62 |
| One slope by 64 groups | 53.89 | 5.75 | 43.80 |
| One slope by 64 groups plus 8 other levels | 61.38 | 15.27 | 44.72 |
| Additive x + g + h, 32 levels each | 19.31 | 8.32 | 1.49 |

* **Sparse substitution.** A treatment-coded intercept reached the full system in the tested slope models. Traversing individual edges was much slower than dense BLAS. With separate coefficients only 1% of columns were reachable, and taking the closed block directly beat scanning sparse edges.
* **Sharing partial solves.** Categorical columns have constant right-hand sides within a pattern. Place them first by one orthogonal retriangularization if needed. Solve their prefix once per observed pattern and carry its squared norm and the resulting correction to the varying suffix. This works well for additive designs. A large varying suffix or many observed tuples removes most of the savings. The prototype's prefix and correction arrays together use O(observed patterns times p) memory. Never allocate these unconditionally.
* **Repeated inputs.** For an integer with four values interacting with a 64-level factor plus a Boolean, exact reuse including discovery took 1.64 ms versus 56.89 ms direct and 3.18 ms compact on one worker. A storage type alone does not prove repetition. The [earlier tests](factor-reuse.csv) show the cost of searching continuous data. Use a known complete map where available.
* **Setup costs.** Only observed categorical combinations were used. Rotations need O(patterns times active width times p squared) setup. With 3,734 patterns in 10,000 rows they took 24.02 ms versus 2.16 ms direct. An arithmetic comparison counted six operations per rotated pair plus five per rotation for normalization, and p squared plus 2p per full solve and norm. It skipped rotations in that example but still paid discovery costs. At 2,000 rows by 128 columns it predicted a quarter of the work, yet measured 3.83 ms versus 1.12 ms. Arithmetic counts omit memory traffic and BLAS throughput. This is evidence against adopting that selector.

## Accuracy

The [stress test](mixed-stress.csv) and [additional checks](mixed-check.csv) use R factors from thin QR and compare against squared row norms of Q. In the treatment-coded two-slope test with condition number near 1e13, direct and rotated solves both had maximum absolute error 1.95e-5. The earlier [independent basis approach](factor-scopes-stress.csv) reached 8.7e10. This is encouraging but does not establish universal stability.

A [counterexample](mixed-check.py) uses an upper triangular matrix with two entries of 1.3e308 in one column. Direct substitution stays finite, while the required rotation norm overflows and two outputs become NaN. Retrying direct solves for nonfinite output recovered the reference exactly. That guard alone does not detect all possible finite errors. Production rotations would need safe scaling and checks of intermediate factors.

## Reproduction

Run from the repository root with the development environment installed. The helper in factor-scopes.c interns only observed tuples.

~~~sh
dir=notes/query-planner
export PYTHONPATH=python/tests OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE
gcc -O3 -ffp-contract=off -shared -fPIC -fopenmp "$dir/factor-scopes.c" -o /tmp/scopes.so
gcc -O3 -ffp-contract=off -shared -fPIC -fopenmp "$dir/mixed.c" -o /tmp/mixed.so -lm
probe_mixed() { python/.venv/bin/python "$dir/$1.py" /tmp/scopes.so /tmp/mixed.so "${2:-bench}"; }
probe_mixed mixed
probe_mixed mixed stress
probe_mixed mixed-choices
probe_mixed mixed-check
Rscript "$dir/mixed-closure.R"
~~~

## Production follow-up

The shared [triangular solver](../../c/src/rows.c) now implements exact elimination for in-memory structured designs. It counts strictly upper nonzeros by factor row during validation. Each design row already supplies its possible nonzero columns, including numerical zeros in active terms. After pivoting, the solver substitutes in increasing factor order and accounts for every outgoing nonzero. It accepts the result only when all dependencies stay within the supplied columns and the sum of squares is finite. A subnormal diagonal disables elimination to preserve the host BLAS behavior. The eligibility check uses no fitted cutoff or tolerance.

Unresolved rows go to the existing blocked BLAS solve in a compact panel. Within a mixed panel the kernel records pending row indices, reuses the first solved column for the squared norms and scatters them back. Panels where all rows qualify avoid touching the dense scratch. Scratch remains allocated for fallback. The procedure requires no table of group combinations, graph rewrite, rotations or prefix cache. It also works on the representatives selected by an existing exact row partition.

The [R timing script](closed-bench.R) checks trace against rank. The [Python timing script](closed-bench.py) compares native calls against an extension saved just before this change. The [differential test](closed-differential.py) checks both builds and an independent dense solve on 384 combinations including noncontiguous blocks, pivots, sparse and partially coupled triangles, one and four workers. The largest relative change from the previous build was 7.92e-16 on this machine. Floating-point summation and division order can differ from BLAS. A regression test uses a 1e-100 edge and equally small diagonal to ensure no near-zero dependency is silently ignored.

See the final [native Python calls](closed-python.csv), [R calls](closed-r.csv), and [R repeat runs](closed-r-repeat.csv). The closed 300-column design dropped from 246.7 to 5.3 ms in Python and from 99 to 5 ms in R with one worker. With treatment coding, Python was essentially flat on the same dimensions. R varied substantially between processes. The single-worker treatment runs ranged from 65 to 96 ms before and 86 to 107 ms after, so a fallback slowdown in R remains possible. The [narrow controls](closed-controls.csv) repeat the three-column benchmark six times with new draws after moving each worker's row scratch next to its private panel. All six four-worker comparisons improved.
