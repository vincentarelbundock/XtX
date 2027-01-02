# Runtime dispatch and four-column ablation

Use the isolated snapshots in a scratch directory with $XTX_ENV, in this order.

```sh
bash review/simd-ablate.sh
bash review/simd-run.sh
bash review/simd-fma.sh
```

The setup expects synchronized after and before sources, including the installed extension in after/python/src/XtX. The first script builds noSIMD by restoring the GCC/glibc FMA clones and previous scalar grouped traversal, retaining every unrelated change, including the diagonal argument. The last script rebuilds the scalar grouped traversal with the candidate runtime dispatch. Inspect simd.diff and simd-fma.diff for source changes.

Each pair ran two resident processes on logical CPU 4 on Linux x86-64 (AMD Ryzen AI 7 PRO 450, GCC). XtX, BLAS and OpenMP used one thread. Within each case processes alternated A B B A. Each process warmed once before each timed seven-call median. A ratio below one favors the numerator. Ratios divide the two-median means. Cases use shuffled balanced memberships including singleton groups. Setup, numerical comparisons and digesting were outside timings. Every timed case's initial output was compared byte-for-byte by SHA-256 across processes. Additional tiny checks used a known exact product residual and an infinite weight in a single group.

- simd.tsv compares both changes against noSIMD.
- simd-fma.tsv compares runtime dispatch alone against noSIMD.
- simd-group.tsv isolates grouped batching with the same runtime dispatch.
- The matching -raw.tsv files contain individual process medians and digests.

The grouped variant quadruples temporary accumulation storage from 24G to 96G bytes per worker when four columns fit. In the 131071-group case, that is 3 versus 12 MiB. Singleton group labels are valid inputs. Neither of the scalar variants showed a comparable cliff. The isolated grouping change improved weighted grouped products with 500 groups and 128 columns but was much slower on singleton groups. I would remove it in preference to adding an empirical cache threshold.

Runtime dispatch alone generally improved dense predictions. Mapped prediction regressed in the smaller example and some high-cardinality group timings varied. These probes say nothing about Windows or Intel macOS portability.
