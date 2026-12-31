# Shared triangular reductions and the R fallback

**Decision.** Retain the exact dependency elimination already in the shared core. I could not reproduce a systematic penalty for the R fallback with paired measurements. Keep the additional transforms below experimental. Sharing work across related groups reduces the cost of rotations, but the number of preparations can still dominate the solve. A partition of constant and varying columns can be exact yet unprofitable. Neither result justifies a tuned threshold.

## R matched comparison

The earlier R runs timed separate Rscript processes, with substantial run-to-run variation. The two installed builds use identical R/algebra.R. The [paired script](triangular-followup.R) loads their registered native routines into **one process** and alternates old/new and new/old order. Both receive the same design, triangular factor, BLAS, thread setting and disabled row deduplication. It checks agreement and the trace of the projection before timing. There are 100,000 rows, 100 groups and 20 pairs per configuration. Each narrow-control timing averages 20 calls. This isolates native execution and excludes the identical public wrapper.

| Design | Workers | Before median ms | After median ms | Median paired after/before | After faster |
|---|---:|---:|---:|---:|---:|
| Treatment fallback, 300 columns | 1 | 84.23 | 84.08 | 0.983 | 12/20 |
| Treatment fallback, 300 columns | 4 | 61.85 | 62.58 | 1.007 | 9/20 |
| Separate slopes, 300 columns | 1 | 81.72 | 6.06 | 0.072 | 20/20 |
| Separate slopes, 300 columns | 4 | 64.06 | 2.86 | 0.043 | 20/20 |
| Numeric control, 3 columns | 1 | 2.00 | 1.53 | 0.786 | 19/20 |
| Numeric control, 3 columns | 4 | 3.15 | 1.21 | 0.369 | 20/20 |

[Raw timings](triangular-followup-r.csv) include noisy pairs. This is evidence on one CPU and BLAS, not a guarantee for all fallback designs or deployments.

## Sharing an orthogonal transformation

For z R = x, move active columns of R to the right and restore triangularity with orthogonal row rotations. The leading right-hand side then vanishes. The norm of z is preserved, so only the trailing block is needed. [The previous experiment](mixed.md) repeated the whole preparation for every categorical combination.

The [new C traversal](triangular-followup.c) and [driver](triangular-followup.py) form a tree of column moves. Common active columns are moved first, ties follow column order. All descendant patterns inherit the transformed parent. Only sibling branches require a copy. Different workers process disjoint sorted ranges, so they may duplicate a few shared moves. The algorithm never permutes the input object. It declines a rotation if the pivot norm is outside the finite normal range or a transformed entry becomes nonfinite.

| Design | Rows | Width | Adjacent moves before → shared | Direct ms | Independent ms | Shared ms | Already prepared ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| x*g | 2,000 | 128 | 23,688 → 8,128 | 1.18 | 3.66 | 2.00 | 0.045 |
| x*g | 100,000 | 128 | 23,688 → 8,128 | 57.07 | 5.77 | 4.01 | 1.62 |
| x*g+h | 100,000 | 135 | 227,990 → 66,816 | 62.95 | 15.10 | 9.40 | 2.36 |
| x*g+h+j | 10,000 | 62 | 812,848 → 139,806 | 2.18 | 27.30 | 16.62 | 0.64 |
| (x+y)*g | 100,000 | 300 | 131,868 → 44,850 | 254.12 | 18.52 | 12.30 | 3.24 |

These are single-worker medians. [One- and four-worker results](triangular-followup-timings.csv) include the earlier reordered-prefix alternative. The comparison includes setup except in the last column, which reruns the same evaluation with frozen inputs. An identical graph request should normally reuse its result directly. The last column bounds the potential benefit for *different* numeric values with identical factor, support, coding and row layout. No mutable-input cache was implemented.

The scratch upper bound for this research implementation is (w+1) p² doubles per worker for w active terms and p columns, plus the reduced tables and pattern map. This precludes unbounded use for wide inputs. A production candidate would need bounded scratch, immutable shared-factor identity, safe scaling and support for pivot metadata. The [stress probe](triangular-followup-stress.csv) uses thin QR of the original design, with the squared row norms of Q as reference. In the (x+y)*g+h case at condition 1.21e13, maximum absolute errors were 1.41e-5 direct and 1.38e-5 shared. The earlier 1.3e308 overflow counterexample now declines explicitly. These checks do not prove stability for every finite input.

## Exact partial solves

The [dependency experiment](triangular-followup-partial.py) starts at all columns with varying numeric values. Propagate forward over each nonzero upper-triangular edge. Call the resulting set V and its complement C. By construction R[V,C] is zero. Within each observed categorical pattern solve z_C R[C,C] = x_C once. Each row then needs only z_V R[V,V] = x_V − z_C R[C,V]. Add the two squared norms. No rotations or zero tolerance are needed. Unlike a simple prefix, C may be noncontiguous.

| Design, 100k rows | Constant / total columns | Direct ms | Exact split ms | Blocked split ms | Reordered QR ms |
|---|---:|---:|---:|---:|---:|
| x+g+h | 1/48 | 15.69 | 32.69 | 25.09 | 1.57 |
| g+h+x | 47/48 | 22.41 | 2.21 | 2.91 | 1.47 |
| x*g+h | 1/79 | 29.65 | 60.15 | 45.70 | 21.41 |
| x+g+h with x orthogonal to groups | 47/48 | 15.38 | 1.62 | 1.77 | 1.29 |
| Same factor with a single 1e-100 bridge | 1/48 | 15.89 | 32.30 | 25.63 | 1.80 |

[Timing details](triangular-followup-partial.csv) use one and four workers. The blocked control is single-worker only and uses SciPy for the BLAS tail in bounded panels. It confirms that replacing scalar arithmetic alone did not rescue the unfavorable cases in this prototype. The ordered method is the earlier QR retriangularization. It is fast for additive designs but expensive when many varying slopes survive. The partial solver also needs storage proportional to observed groups times p. In particular, preserving numerical dependencies is mandatory even if one small entry destroys the opportunity to share a solve.

## Reproduction

Run from the repository root with the Python development dependencies. The Python driver reuses existing mixed-design fixtures. All times are medians of five rotating-order evaluations on a shared Linux machine with one BLAS worker. The trial designs use complete data, scalar numeric terms, indicator contrasts and an unpivoted upper factor from X'X + I. Stress checks use unregularized QR. The C entry points trust this harness and must not be exposed as public bindings.

~~~sh
dir=notes/query-planner
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE PYTHONPATH=python/tests
gcc -O3 -ffp-contract=off -fopenmp -shared -fPIC "$dir/factor-scopes.c" -o /tmp/scopes.so
gcc -O3 -ffp-contract=off -fopenmp -shared -fPIC "$dir/triangular-followup.c" -lm -o /tmp/tri-follow.so
probe_triangular() { python/.venv/bin/python "$dir/$1.py" /tmp/scopes.so /tmp/tri-follow.so "${2:-bench}"; }
probe_triangular triangular-followup stress
probe_triangular triangular-followup
probe_triangular triangular-followup-partial
R_LIBS=/tmp/xtx-prod/closed4/lib taskset -c 2,3,4,5 Rscript "$dir/triangular-followup.R" /tmp/xtx-prod/reuse2/lib/XtX/libs/XtX.so
~~~

For the R command substitute equivalent local installed builds with the same five-argument native signature and choose available CPUs. The measured Python extension was the existing build containing exact structural elimination. I loaded a private copy while other planner edits were underway.
