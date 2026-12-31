# In-memory Gram scheduler integration trials

**Keep demand-based pruning of structured term pairs.** For factor-heavy designs the largest improvement came from requesting neighboring entries that touch very few terms. The same mechanism also avoided the separate pass for a diagonal. No fitted crossover is warranted by these trials.

## First integrated build

This compares two local working snapshots. Both already contain independent response squares. The candidate adds projected term-pair scheduling and shared diagonals. These are the **first** integrated results, before subsequent changes to shared offsets, empty moment maps, interrupt handling and Python selection retries. They do not measure the entire PR against main.

All 160 [Python](python.csv) and 160 [R](r.csv) configurations returned matching shapes and values or the expected error. Each host independently compared against a dense reference with absolute tolerance 2 × 10⁻⁹ and relative tolerance 10⁻¹⁰. R also checked names and dimnames. Results cover one and four requested workers. The columns below count a win when the candidate median is strictly smaller. The ratio is the sum of candidate per-case medians divided by the sum for the baseline in the same group.

| Workload | Cases per host | Python wins | Python ratio | R wins | R ratio |
|---|---:|---:|---:|---:|---:|
| Factor designs, selected pairs alone | 16 | 16 | 0.484 | 14 | 0.694 |
| Factor designs, diagonal with selected pairs or overlapping axes | 24 | 24 | 0.543 | 22 | 0.690 |
| Other designs, same selections | 30 | 11 | 1.032 | 23 | 0.868 |
| Full, diagonal, explicit full intermediate or weighted controls | 56 | 31 | 1.052 | 31 | 0.987 |
| Out-of-bounds selection with diagonal | 14 | 9 | 1.031 | 7 | 1.038 |
| Small design, all requests | 20 | 14 | 0.971 | 10 | 0.974 |

The table groups the slope, crossed, hybrid and factors designs together. The numeric formula combines integer, Boolean and continuous inputs and stays in the other group for both hosts. Its logical inputs are treated differently by the frontends. The R plan combines its diagonal with selection while Python retains a separate step. Plan columns show initial scheduled steps before retries. One selection step can still invoke separate low-level paths if the moment kernel declines.

For eight factors at one worker, eight neighboring pairs fell from 0.718 to 0.058 ms in Python and 1.525 to 0.364 ms in R. With a requested diagonal the same query fell from 1.064 to 0.160 ms and 1.846 to 0.674 ms respectively. For random or overlapping requests the union of term pairs can approach a full Gram. Do not extrapolate the nearby-pair improvement to every selection.

### Controls and regressions

The [Python repeat](repeat-python.csv) and [R repeat](repeat-r.csv) targeted dense, wide, hybrid and eight-factor designs with 11 alternating batches of three calls. For full, diagonal and weighted controls taken together the ratios were 0.995 in Python and 1.014 in R. The Python weighted hybrid slowdown from 2.77 to 4.82 ms was absent on repetition (the largest absolute increase across all repeated Python controls was 0.068 ms). The largest repeated increase on a Python diagonal was 0.036 ms. One R weighted control still increased by 0.673 ms. The R invalid-index cases rose by 11.9% in aggregate on repetition. The two dense cases rose by 0.69 and 0.54 ms despite unchanged initial step sequences. The hybrid invalid-index cases were slightly faster. Each invalid-index call includes the cost of raising and catching the expected exception. These tests do not rule out fallback regressions. Avoid introducing a size cutoff to respond to these timings.

### Peak memory

A separate [Python](rss-python.csv) and [R](rss-r.csv) run sampled 64 cases per host. Peak and rise are MiB. The [Linux sampler](../../guard/rss.c) trims the heap, samples process RSS at each boundary and polls every 250 microseconds. A garbage collection precedes each measurement. Peak includes resident host data and dense reference results. Rise is relative to the initial sample. Short allocations can escape the sampler.

At four workers the eight-factor near-only request fell from a 1.047 MiB rise to 0.070 MiB in Python and from 1.086 to 0.070 MiB in R. Median change in rise across all cases was −0.004 MiB for both hosts. The largest increase in R was 0.156 MiB. A Python wide invalid-index rise increased by 2 MiB in one sample. In [five repeats at each worker count](invalid-rss.csv), both builds rose by roughly 3.5–4 MiB with unchanged routing. A single missed peak could explain the discrepancy.

## Mixed designs and packing

For a 30,003 × 64 hybrid design, the projected scheduler still packs the intercept and all 32 numeric variables at every block in sgram_rows. This writes 7.55 MiB of dense panels across the request, even for eight adjacent numeric pairs using just nine columns. At 2,048 rows per block the dense buffer occupies 0.516 MiB per worker. This is a calculated volume of writes, not measured DRAM traffic. The four-worker sampled near-only rise remained about 2.1 MiB in Python after term pruning.

An [isolated Python C experiment](direct.patch) adds column pointers for unweighted projections. It bypasses copies for simple, contiguous numeric sources while preserving packed intercepts, generated dummies and numeric interactions. It leaves the original scratch reservations intact. The [40 comparisons](direct.csv) use the first integrated build as their baseline. All passed the dense reference checks. The hybrid near-only request fell from 0.439 to 0.128 ms at one worker and 0.161 to 0.097 ms at four. Yet the one-worker hybrid diagonal with random pairs went from 1.251 to 1.390 ms. Summed ratios were 0.825 for selected pairs alone and 1.020 with diagonals. Some timings also changed on designs with no numeric variables.

The next test should omit unused dense inputs **before** computing buffer offsets, or use direct operands for projections entirely supplied by raw numeric dot products. When a diagonal or factor interaction already requires most columns, reusing a contiguous panel can help. The prototype does not establish a benefit from adding pointer indirection to every projected calculation. Preserve operand order and verify interrupt boundaries and term-column permutations before adopting a change.

## Remaining decisions

- The structured request is a set of term pairs plus direct dots. Estimate worker scratch using the requested accumulators. A diagonal alone already has a dedicated route. Flattening it to generic pairs would lose that structure.
- The existing 16-fold selection rule in rows.c governs some rectangular eager requests. The scattered-pair results do not measure its crossover. Keep it separate from scheduling. The 2,048-row block, temporary coordinate budget and worker reduction cap govern storage, interruptibility and reduction order. No new width or density threshold was needed here.
- A full-demand control must preserve the whole Gram. Unsupported weighted selections keep their ordinary route. Rejecting invalid indices still requires host-compatible errors.

## Method and replay

The [driver](run.py) alternates independent runtimes pinned to CPUs 0–3, with one BLAS worker and passive OpenMP waiting. The main sweep uses seven paired batches of two warm calls. Timings cover capture, scheduling and collection. Data generation and correctness checks are excluded. Warmed plans run on the same design within a process. Background activity, garbage collection and scheduling can affect medians. The two languages use independent seeds with their own generators.

- [Python](graph.py) and [R](graph.R) cover a 128 × 8 small interaction, 4,097 × 128 and 129 × 512 dense arrays, 20,003 × 16 mixed numeric formula, 70,003 × 64 continuous-by-factor slope, 16,003 × 128 crossed interaction, 30,003 × 64 hybrid and 30,003 × 249 eight-factor design.
- Near selects up to eight adjacent off-diagonal positions. Random selects 4p positions with deliberate duplicates, reversed coordinates and diagonal entries. Overlap also requests transposed pairs and repeated whole axes. Full-live returns the Gram itself along with the projected values. Weighted requests include signed weights. Invalid requests include a position one beyond the last column.
- Supply standalone Python trees with compiled extensions under src/XtX and tests/_frames.py, and installed R library directories. The exact local snapshots are required to reproduce historical results. The same scripts accept later builds. Run from the repository root.

~~~bash
trial=notes/query-planner/full/scheduler
work=$(mktemp -d)
args=("$BASE_PY" "$NEW_PY" "$BASE_R" "$NEW_R")
export PATH="$PWD/python/.venv/bin:$PATH"
PAIRS=7 taskset -c 0-3 python "$trial/run.py" "${args[@]}" "$work/main"
DESIGNS="dense wide factors hybrid" MODES="full diag near random weighted invalid" \
    PAIRS=11 BATCH=3 taskset -c 0-3 python "$trial/run.py" "${args[@]}" "$work/repeat"
cc -shared -fPIC -pthread -O2 notes/query-planner/guard/rss.c -o "$work/rss.so"
RSS="$work/rss.so" DESIGNS="wide slope hybrid factors" \
    MODES="full diag near random diag_near diag_random overlap invalid" \
    taskset -c 0-3 python "$trial/run.py" "${args[@]}" "$work/memory"
python "$trial/stats.py" "$work"/*/*.csv
~~~

For the direct-source probe, apply direct.patch with git apply --unidiff-zero inside a temporary copy of the first candidate Python tree and rebuild the extension there. Compare that tree against the unpatched candidate using HOSTS=python, PAIRS=11, BATCH=3, DESIGNS="hybrid crossed slope factors" and MODES="near random diag_near diag_random overlap". The [summary script](stats.py) prints counts, wins, median time ratios for one and four workers, a ratio of summed times and the largest increase in milliseconds.
