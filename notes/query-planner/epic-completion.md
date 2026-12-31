# In-memory planner completion report

Kata 3ftm. This report completes the [earlier decision inventory](epic-3ftm.md). The baseline for this round is 59d5eb00. Changes concern the shared in-memory core, ordinary R matrices and NumPy arrays, and structured designs. No SQL changes or new public helpers. Python still needs an explicit input inside the block for ordinary NumPy expressions.

## Review of 4c31820d

These decisions supersede the original closeout below. Each of the eight issues has a review comment in Kata.

* **w00s and d5gf.** The public diagonal helpers were removed before their replacements covered combinations or matched the private factor kernel. Ordered sparse projection now shares the prediction pass. On 300,000 rows with two workers and one BLAS thread, paired prediction and variance fell from 135 to 11 ms in R and from 92.6 to 9–11 ms in Python. Private controls took 11 and 9.5 ms. Repeated or reordered subsets can still require the left product. A symmetric coefficient matrix alone cannot justify regrouping the terms. The cancellation tests in both packages give zero in the written order and one after regrouping. Remote variance remains unsupported. XtX.fit migration is tracked in tej2.
* **391a and afws.** Investigation completed. The 128-column and 16× rules were retained. The experiments did not establish that these rules are optimal or justify their removal.
* **gtg5.** Reopened. Ordinary R loop products now run eagerly. A 16-step logistic loop fell from 1,480 to 150 ms against 153 ms eager. Peak growth across 35 bootstrap draws fell from 576 to 38 MiB. Use a fresh block inside each iteration for projections. A small least-squares block still takes about 268 μs versus 9 μs eager. Forcing results during capture may retain computed dependencies through block exit. Python caches explicitly computed results and can reread mutable operands for other requests.
* **a79j.** The review removed the unused factor and pivot implementation and restored access to joint predictions from ordinary expressions. Cleanup did not reduce the total size of the planner relative to main.
* **6m11 and nmrv.** Incomplete centering now preserves the corrective in-memory row passes. Relative error for dose/year fell from 1.33e-9 to 8.58e-14. The separate remote offset issue remains open in bgmg.

A single-worker dense Hessian now limits BLAS only during updates whose result fits in the design panel footprint. Wide updates can use the available BLAS team. The 4,000 × 2,000 case fell from 281 to 155 ms and the 1,030 × 5,900 case from 953 to 525 ms. A narrow control moved from 76 to 78 ms. No callback runs under that temporary limit.

For 7,680 nodes in independent panels, local consumer counting reduced planning from 50.22 to 0.49 ms. At 640 pairs sharing a predictor, planning fell from 479 to 47.7 ms. Searching candidate pairs can still take quadratic time.

## Matched thread budgets

The earlier roughly 2.4× logistic gains compared four XtX workers with **one** BLAS thread for eager execution. Repeating the 20,000 × 128 logistic case after review gave the following median milliseconds for eager and ordinary fused blocks. Each cell shows eager → fused. Both use the same BLAS launch setting. XtX requests four workers.

| BLAS threads | CPU affinity | R | Python C order | Python F order |
|---|---|---:|---:|---:|
| 1 | CPUs 4–7 | 73.6 → 27.6 | 61.2 → 24.5 | 59.1 → 24.2 |
| 4 | CPUs 4–7 | 55.6 → 29.6 | 33.8 → 71.7 | 24.7 → 53.7 |
| 4 | Unrestricted | 53.9 → 28.1 | 27.8 → 24.6 | 25.7 → 25.5 |

Run [fits.R](18xk/r/fits.R) and [fits.py](18xk/python/fits.py) with only the 20,000 × 128 shape, with and without `taskset -c 4-7`. Use `OMP_WAIT_POLICY=PASSIVE`, set `OPENBLAS_NUM_THREADS` as shown and start with `OMP_NUM_THREADS=4` in Python and the BLAS count in R. The scripts randomize method order, discard the first repetition and check convergence and values. These paired measurements are sensitive to CPU placement. The Python regression under restricted affinity is tracked in haws.

## Original decisions

| Issues or experiment | Result and evidence |
|---|---|
| 18xk | [Weighted row fusion](18xk/integration.md) handles projection, rank-preserving views, fitted values, response and weighted information. One compiler serves ordinary and prebuilt operands. Serialize small BLAS updates inside a one-worker dense Hessian batch and restore at the next poll. |
| gtg5 | [Defer R records](speed/deferred/README.md) until an operation has another consumer or a graph request. A 16 × 4 Gram fell from 142 to 75 μs. A 32,768 × 32 Gram still cost 21% over eager with one worker in the first sweep. |
| 5cy2 | Propagate diagonal demand for ordinary NumPy traces and two-argument R self products. [Separate the R full results](canonical-next/README.md) because they can round differently. [Three distinct-input diagonal variants](backward-next/README.md) failed cancellation checks. Keep full actions and other reorderings if preserving arithmetic requires them. |
| 1vaa, zbjp | [Reuse exact computations and compatible solve batches](canonical-next/README.md). Decline implicit LU substitutions and caches spanning host effects. A changed group vector can retain an identical address. Preserve existing solver diagnostics and pivot rules. |
| Iteration replay | [Rebinding a numerical instruction sequence](program-reuse/README.md) helped small repeated fits. Persistent scratch retained about 2 MiB without consistent benefit. No general mechanism yet to validate arbitrary changed graphs and inputs cheaply. Leave this prototype outside production. |
| 51ks, syze, 6n7q | [R](boundaries/r/README.md) and [Python](boundaries/python/README.md) tests cover rebinding, side effects, retries, early evaluation and aliases. Preserve nested Python dependencies, reject deferred writes and avoid stale reuse across an explicit compute. Preserve R function lookup and copy-on-modify. External NumPy aliases remain mutable. Unused deferred work may never warn or fail. |
| 6m11, nmrv | [QR centering](qr-shift/README.md) derives verified changes of basis, eliminating both the random prototype size and the 2,000-column ceiling in memory. Some unusual contrasts decline. Above the former gate peak RSS can increase, for example 348 to 483 MiB at 2,001 columns. |
| afws, 391a | [Structural overlap and sparse quadratic experiments](structured-next/validation/README.md) showed benefits for factor-heavy selections and varying slopes, with counterexamples for grouped dense results, repeated factors and dense contrasts. Retain the 16× and 128 guards for now. |
| g63c, 5c6j, kbft | [Scheduling experiments](scheduling/README.md) isolated the 8,192 floor, 32-unit scan allowance and half-team default. No consistent improvement from removing them. Wide grouped sums remain sensitive to cancellation. Reducing error on the adversarial group more than doubled runtime. |
| n4xq, s4k1 | [Panel and product limits](panels/README.md) bound scratch and the time between interruption opportunities. The proposed replacements changed numerical grouping, increased scratch or regressed weighted updates. Keep 65,536 values and 512-wide tiles. |
| a79j | See the final audit below. |

Retaining a value records a decision about the measured alternatives. It does not establish portability or optimality.

## Full-fit outcomes

All 36 configurations passed the convergence and value checks. The table shows medians in milliseconds with one BLAS thread at startup. The comparison is against eager execution in each run. Raw [R](18xk/r/final.csv) and [Python](18xk/python/final.csv) data include prebuilt designs.

| Fit | Workers | Eager | Ordinary fused |
|---|---:|---:|---:|
| R logistic 20,000 × 128 | 1 | 85.95 | 42.85 |
| R logistic 20,000 × 128 | 4 | 76.05 | 31.07 |
| R Poisson 20,000 × 128 | 4 | 70.55 | 28.92 |
| Python logistic C 20,000 × 128 | 4 | 68.45 | 28.04 |
| Python logistic C 4,000 × 512 | 4 | 196.76 | 73.72 |
| Python logistic F 100,000 × 8 | 1 | 5.01 | 6.08 |

## Final simplification audit

* [C](cleanup/core.md) unifies the two related-sum walks, shares unary view compilation, removes repeated membership checks and detects needed dropped values while assigning stages. The cleanup alone removed 16 net lines, seven conditionals and two loops. Three million differential graphs emitted equivalent plans. No numerical path was removed.
* [R](cleanup/r.md) removes redundant root and label walks and a one-use helper. One visited-node branch prevents exponential work on shared dependencies. Net four additional lines. Twelve shared additions on an ordinary panel fell from 25.8 to 0.95 ms. Repeated graph references keep their original names.
* [Python](cleanup/python.md) removes two repeated scans of validated prediction operands and one net line. An attempted layout simplification suppressed a NumPy underflow error and was rejected.
* The three cleanup patches together remove 13 net production lines. Across this entire round, including the new capabilities, docs in source and semantic safeguards, the primary C, R and Python sources **grew by 260 lines** (421 insertions and 161 deletions, excluding tests and generated copies). The earlier API removals remain in place. No numerical kernel was replaced with a universal coordinate loop.

## Performance controls and verification

[Paired checks](cleanup/paired.csv) cover 25 workloads, three sizes, one and four worker requests and both hosts. They include unwrapped operations, unsupported calls, partial graphs, multiple designs, integer and factor inputs, grouping, quadratic forms, live intermediates, long graphs and retry cases. The two rounds used opposite execution order. Round one covered the integrated feature build and round two included final cleanup and Hessian thread control. Identical summary checks in each pair supplement the value tests. For the 98 larger cases per host, median changes were +2.1% R and −1.7% Python. At 503 × 8 the median absolute-time changes were −3.2 and +2.8 μs respectively. Median incremental RSS differences were zero at sampling resolution.

[Two focused repetitions](cleanup/recheck.csv) compared the final build against the same baseline on 12 workloads. The 48 larger cases per language gave median changes of −0.1% R and −1.3% Python. Median planning differences were +2.98 and +0.008 μs. The 30,003 × 64 R four-worker matrix response outlier (130 to 184 ms) reversed on repetition (3.61 to 2.79 ms). Do not use that observation to forecast a gain. A Python four-worker integer case at 100,003 × 16 still rose from 0.67 to 0.84 ms. The machine was shared. These measurements do not rule out regressions under other BLAS libraries and CPU allocations.

Both synchronized copies passed make sync-check and git diff --check. The default R suite produced 27,691 results in 170 files with no failures. Python passed 3,346 tests with 462 skips and 16 warnings. The memory-only language comparison found zero differences over 1,900 results (seeds 0–49). ASan and UBSan completed five million planner graphs. No remote backend or cross-platform validation is claimed.

### Replay

Use the repository root and the Python virtual environment. The individual reports link to their scripts. The original speed baseline patch predates this round and should be replayed from 59d5eb00. For a fresh paired comparison of the final sources, use the following commands with CPUs 0–7 available. Output naming follows the [guard scripts](guard/README.md).

```sh
set -eu
root=$(mktemp -d)
d=notes/query-planner
cc -shared -fPIC -O2 -pthread "$d/guard/rss.c" -o "$root/rss.so"
sed 's/bcdb4323/59d5eb00/;s/ --no-byte-compile --no-docs --no-help//' "$d/guard/build.sh" >"$root/build.sh"
for build in base new; do bash "$root/build.sh" "$root" "$build"; done
for host in py r; do
  for round in 1 2; do bash "$d/speed/paired.sh" "$root" "$host" "$round"; done
done
python3 "$d/guard/compare.py" "$root" paired "$root/all.csv"
export ONLY=outside,integer,coefficients,panel,quadratic,matrix_rhs,partial,gram_pair,groups,nan_tail,extreme_tail,row_program
for host in py r; do
  for round in 3 4; do bash "$d/speed/paired.sh" "$root" "$host" "$round"; done
done
mkdir "$root/repeat"
cp "$root"/paired-*-*-{3,4}-*.csv "$root/repeat/"
python3 "$d/guard/compare.py" "$root/repeat" paired "$root/recheck.csv"
export R_LIBS="$root/new/lib" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
Rscript tools/test-r.R 6
python/.venv/bin/python -m pytest -n 4 -q python/tests
sed 's/^    kinds = \["memory"\].*/    kinds = ["memory"]/' tools/compare-languages.py >"$root/memory.py"
python/.venv/bin/python "$root/memory.py" 0:50
make fuzz-plan
make sync-check
git diff --check
```
