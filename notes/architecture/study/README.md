# Local execution study

Start with [the comparison against main](branch-comparison.md) for complete fits,
ordinary operations, memory, ownership costs and accuracy. See the
[earlier adoption decisions, gains and losses](DECISIONS.md) for context.

This updates the [core audit](../../optimization-audit/core.csv) for the reusable row program. Measure ordinary calls, a bound function and the old block on main where it still exists. Split call time into construction, binding and execution. Separate the cost of doing more arithmetic from the cost of moving the same data twice. Changes to data ownership must respect mutable inputs and output selection. Keep the accuracy rules and the default worker policy fixed.

## Baseline before implementation

The clean branch at `63eaacdfc117ef11ffe7bec7c053a6590b129bf9` is **base**. The comparison block comes from **main** at `4f94fb5e668f7cc51340744b0f04467160524bee`. Only the fits below compare to main. The [inventory](opportunities.md) maps hypotheses to current source paths. The old preview, replanning, augmented response products and their copy cutoffs are gone.

Warm medians in milliseconds on one million rows, 128 columns, four XtX workers and one requested BLAS thread. Groups are coded in advance. Joint means a prepared weighted Gram and one score. Separate requests exactly the same outputs through ordinary algebra.

| Host and design | Gram | 8 responses | Group sum | Joint | Separate |
|---|---:|---:|---:|---:|---:|
| Python dense | 175.9 | 292.1 | 1019.4 | 227.4 | 230.2 |
| R dense | 172.7 | 239.9 | 47.4 | 261.6 | 268.1 |
| Python mixed | 3.5 | 18.0 | 2.4 | 4.6 | 4.7 |
| R mixed | 6.2 | 20.1 | 11.1 | 5.9 | 11.9 |
| Python interaction | 3.7 | 16.9 | 2.0 | 4.9 | 5.0 |
| R interaction | 4.5 | 17.7 | 2.6 | 5.3 | 6.4 |

### Decisions to test, in order

1. Dense grouped sums cost Python 1002 ms even with one worker. [Sampling](results/base-group.txt) on 131071 × 64 shows NumPy indexed addition and iteration dominate. Route contiguous unscaled designs through the existing group reducer. Assign whole columns to workers. R already uses that reducer but asks for one worker to protect row order. Preserve single-column order and each host's existing rounding boundaries. Check means, empty levels, skew, nonfinite inputs and cancellation across flush boundaries. Sliced inputs must avoid full copies.
2. In the prepared [joint sample](results/base-joint.txt) range scans take 15.4% of cycles. Reuse the private snapshot's range check for each certified dense operand, saving a read of 8np bytes. Keep every weight check, normalization, exceptional path and cancellation repair. With 32771 rows the [diagnostic](results/diag-base-4.txt) shows 262168 bytes copied even though the weight input is already a real vector. Borrow it for the call, saving 8n bytes. Keep computed weights and conversions distinct. Test mixed outputs, retries, mutations and serialization.
3. Defer new planning indexes. A 128-instruction chain takes under 8 microseconds to lower in the four-worker Python run. Repeated outputs already share one reduction. The [compiler sweep](trace.md) separates parsing and binding, checks call counts and includes two expected size rejections per worker setting. The [additional R workloads](extended.md) include selections, diagonals, keys, solves and Gram operators. For 100 fixed-weight actions at four workers the compact loop takes 1.69 ms versus 14.99 ms by rows. Setup alone takes 0.12 ms. No timing-derived threshold change follows from this one design.
4. Keep the compensated score pending a comparably accurate alternative. A joint call need not perform one physical pass. The extra work in [factor reductions](../audit/MARGINS.md) has separate numerical motivation. Defer worker heuristics, new contrast indexes and packed general accumulators until profiles show a recurring loss there.

### Complete Python fits

Milliseconds including design, setup, line searches and convergence. Entries show main block / prepared. Each matched process block has order ABBA, three measured fits per process at five million rows and five at 200k, plus a cold fit. Medians pool the warm fits for description. Two processes per arm give limited precision.

| Rows and factors | 1 XtX, 1 BLAS | 4 XtX, 4 BLAS | 4 XtX, 1 BLAS |
|---|---:|---:|---:|
| 200k, one | 47.5 / 58.1 | 35.8 / 68.1 | 16.8 / 19.5 |
| 200k, two | 59.9 / 80.9 | 73.9 / 91.5 | 21.2 / 26.7 |
| 5M, one | 1123 / 1436 | 793 / 796 | 335 / 396 |
| 5M, two | 1416 / 1955 | 1093 / 1107 | 433 / 569 |

The near tie with four BLAS threads at 5M is misleading. With one BLAS thread both arms finish much sooner and the prepared fit loses by 18% and 31%. Thread counts here describe requests on four pinned CPUs. A single comparison cannot identify all causes. The prepared setup for the second case costs about 27 ms against 15 ms, accounting for only part of the 136 ms difference. Every fit agreed on accepted and rejected steps. The largest absolute trial coefficient difference was below 7e-12. See [checks](fit.md), [fits](results/fits-base-full.tsv) and [one-BLAS control](results/blas-base-4.tsv).

## Coverage and limits

| File in [results](results) | Coverage | Exclusions |
|---|---|---|
| pilot.tsv | 18 shapes and layouts × 2 hosts × 2 worker settings × 4 operations plus 72 separate controls | 0 |
| scale.tsv | 3 layouts × 2 hosts × 9 combinations × 5 operations, including package default with OMP limit 8 | 0 |
| shape.tsv | 7 neighboring or irregular cases × 2 hosts × 2 worker settings × 5 operations | 0 |
| extra-base-*.tsv | R, 57 batches of cases per thread setting including two widths for repeated rows | 0 |
| trace-base-*.tsv | Python chains, diamonds, aliases, output selection, mutable and owned inputs, 1/5/25 calls | expected rejections labeled |

One Linux x86-64 host, Ryzen AI 7 PRO 450, 8 cores with SMT and one NUMA node. Pin to cores 0,2,4,6 or 0–7 on the scaling panel. R 4.5.3 with libblas.so.3, GCC 15.3 -O2, Python 3.15.3 with NumPy 2.6.0 and SciPy OpenBLAS, Meson release GCC 15.2. Both builds enable OpenMP. The [binary register](results/binaries.txt) hashes extensions and sorted source manifests. Build logs and full paths stay private. Thread requests can exceed actual parallelism. The R diagnostics count actual row teams, scratch payloads in the instrumented scope and BLAS calls. They reproduced uninstrumented output byte for byte. CPU time in short R batches is coarse. Peak RSS is cumulative within a fresh process per host and case. It includes input and reference data. Counters omit host allocations, BLAS scratch and hardware bandwidth. No second machine or independent quota test.

The [manifest](manifest.tsv) records the pilot and reserved inputs chosen before measurement. We appended four focused inputs and two fresh confirmation seeds after the initial profiling. Rows 2048, 100k and 1M cross widths 16 and 128 with continuous, numeric plus indicator plus factor, and factor by slope. The same bytes and checksums feed both hosts. Each process runs five operations in randomized order. Repetition zero is first use of each operation. Later medians include returned results and exclude separate design, binding and grouping times. Reference checks run outside timing. All columns are checked through 100k rows and 12 evenly spaced columns above it. The pilot's largest checked error divided by one plus the absolute reference was 1.47e-12 or less. Maximum process peak was 2302960 KiB. The preflight allowance is 8 GiB per case. Hold out all nine odd, skewed or signed cases until implementations are chosen. Early overlapping profiler and shape runs were discarded and repeated serially.

## Replay

Run at repository root with the project Python environment and R dependencies installed. Use a fresh ignored .arch/study directory. The runner waits on other busy compute processes. Keep profiling, compilation and test suites separate from timings. Use one command at a time.

```sh
ulimit -c 0
set -eu
s=notes/architecture/study
py=python/.venv/bin/python
export OPENBLAS_NUM_THREADS=1
bash "$s/build.sh" 4f94fb5e main
bash "$s/build.sh" 63eaacdf base
"$py" "$s/run.py" manifest | diff - "$s/manifest.tsv"
"$py" "$s/run.py" pilot pilot base 3
bash "$s/diagnose.sh" base
"$py" "$s/fits.py" base full
"$py" "$s/supplement.py" base trace extra blas
"$py" "$s/run.py" scale scale base 2
bash "$s/sample.sh" base
"$py" "$s/run.py" shape shape base 2
```

A build is a Git archive of the named revision, with synced C copies checked before installation. The scripts require Linux CPU affinity. Sample percentages include startup. See [diagnostics](diagnostics.md) for the separate instrumented build.
