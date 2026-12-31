# Local row diagnostics

Use this only for differential checks. Counter updates and printing perturb timings. Use the clean build for performance measurements.

From the root of the architecture worktree on `experiment/architecture`, start with a fresh private copy of the synced R package. The generator refuses a target outside the ignored `.arch/` tree, symlinked or hard-linked source files, stale or modified copies, and ambiguous insertion points. It validates both inputs before writing either one. Run it again only on fresh copies.

```sh
ulimit -c 0
work=$(mktemp -d .arch/trace.XXXXXX)
mkdir "$work/lib"
cp -R r "$work/r"
python3 notes/architecture/study/diagnostics.py "$work/r/src/core"
R CMD INSTALL --preclean -l "$work/lib" "$work/r"
R_LIBS="$PWD/$work/lib" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  Rscript --vanilla -e 'library(XtX); options(xtx.threads=1L); source(commandArgs(TRUE)[1L])' \
  "$case_script" 2>"$work/events.log"
grep '^XTX_DIAG ' "$work/events.log"
```

Set `case_script` to a deterministic workload before running. Run the same case in a fresh process with an unmodified build from the same commit, same seed, selected outputs, host and worker settings. Compare returned values, shapes, errors and warnings. Check expected routes against the workload and existing branch conditions. A discrepancy invalidates the diagnostic run. Save each trace beside its case identifier and repetition, keeping startup events separate from the workload. The instrumented files print only counts, indices and route names. Keep full stderr private because it can include unrelated messages from the host.

## Reading the trace

Each line begins with `XTX_DIAG`, an event and whitespace-separated `key=value` fields. Keep line order. Run one host thread per process. OpenMP workers update counters atomically and the host prints summaries after the parallel region.

- `compile` counts actual calls to `xtx_plan`, including initial primitive registration. A successful call produces `compiled` with the number of emitted instructions, reductions and candidate instruction comparisons in `emit`. A further compile does not by itself identify a replan.
- `call` through `end` bounds one public `xtx_reduce_rows` call. `selected` counts requested reduction records. `pass` marks entry to routing after validation, including any recursive wide fallback. `result` gives the selected node, design slots and instruction root. For each live design, `design` counts its projection or quadratic instructions and consuming reductions. An identical left and right operand counts once per reduction.
- `route` names the executor choice per result. `copy` with `weights=1` retains a vector for a later dense product. `projection`, `validation`, `blas` and `weighted` cover shortcuts that can bypass the row loop. `tiles` describes the dense tile phase. A failed dense contraction emits `weighted retry=1`. The `repairs` counter counts individual cells redone in wide arithmetic.
- Count `scan` events for actual shared row traversals. `replay=1` means a wide retry. `retry` identifies each affected result. `team` is the observed OpenMP team size. `workers` elsewhere is the selected partition count. Dense projection validation and dense BLAS or tiled products are separate work, even when there are no `scan` events.
- In `end`, `rows` and `chunks` count visits to the row loop including retries. `gathers` counts row visits per gathered design, `mapped` counts non-omitted mapped entries, and `entries` counts entries in unpacked panels. A mixed route can use both representations. `projections` counts row visits to projection and quadratic instructions. `attempted` counts rows dispatched to selected reductions, including work that can fail mid-tile. `tile_rows` counts visits to the separate tiled collector. `gemm`, `gemv` and `syrk` count direct BLAS calls in this translation unit. `flushes` counts threshold crossings in the collector's partial sums.
- Byte counts are estimates from lengths, **not** resident memory or hardware traffic. `packed` covers numeric panels, scaled strips, mapped indices and unpacked counts, indices and values. `copies` covers output or weight vectors. `allocated` and `peak` track direct scratch allocation requests in `tiles.c` and the high-water mark after accounting for dense workspace release. They omit allocator overhead, other translation units, inline header helpers, borrowed storage and thread stacks. `workspace` reports accumulator bytes across replicas and the nominal fixed expression-array stack footprint across partitions. `tiles` gives panel bytes and extra accumulator replicas allocated through a header helper. Do not sum overlapping fields.

Only interpret counters between `call` and `end` as a call total. Other tile users can emit isolated `tiles` events. No counters cover SQL, other ordinary kernels, the inside of BLAS, CPU cache behavior or host allocations.
