# Eliminate redundant packing and assembly buffers

Kata d24b. The baseline includes the [shared scheduler](../README.md). The changes in [structured.c](../../../../c/src/structured.c) apply to in-memory structured requests. Plain matrix capture in [issue #38](../../ordinary-arrays.md) remains separate.

## What is reused

* While mapping selected coordinates to terms, assign a dense offset at first use. Omit untouched terms from packing and product keys. A requested diagonal still reads every term. This works at term granularity. A multi-column numeric interaction can still generate unused columns within a touched term.
* Use the original read-only numeric matrix when a single component supplies the dense panel. This also works when factor terms need its columns. Synthetic dummies and products still require construction. Never infer contiguity between different allocations. Split designs retain packing. Worker scratch columns hold at most the number of rows in the input and weighted panels remain private.
* Accumulate directly into a full square when packed and output layouts match exactly. Normalize signed zeros as before and mirror the upper triangle after reducing workers. The remaining workers still need their accumulators. For mixed, response and split results, read numeric blocks by stride from the worker accumulator. Reuse contiguous, correctly ordered moment sequences in place. One-level factor contrasts and reordered moments retain their ordinary contraction paths.

No new size cutoff was added. The existing BLAS integer limit, memory guards and worker policy remain in effect. The order of reductions within a fixed partition is unchanged. Projection work estimates reflect the narrower layout, which can change worker selection. Different BLAS implementations can choose different kernels when leading dimensions change.

## Memory and correctness

The [initial allocation study](allocations.md) used a preliminary candidate. The final version combines selection lookup and compaction and reuses the numeric block assembler. In the [final sweep](verified.csv) and [repeat](verified-repeat.csv), all 56 results matched the old bytes and independent dense references. Peak live C scratch fell in 46 cases and remained equal in ten. These counters exclude inputs, final outputs, host objects, allocator metadata and BLAS internals.

| Weighted structured Gram | Workers | Before | After |
|---|---:|---:|---:|
| 16 × 1,024 numeric matrix | 1 | 48.000 MiB | 0.125 MiB |
| 16 × 1,024 separate numeric terms | 1 | 40.004 MiB | 0.254 MiB |
| 16 × 1,040 including indicators | 1 | 48.562 MiB | 8.684 MiB |
| 8,199 × 256 numeric matrix | 4 | 34.501 MiB | 17.501 MiB |
| 8,199 × 256 separate terms | 4 | 34.002 MiB | 33.502 MiB |
| 8,199 × 272 including indicators | 4 | 34.818 MiB | 18.320 MiB |

The [selection probe](project.py) compared 16 requests on a 30,003 × 64 mixed design. All output digests matched ([before](project-base.csv), [after](project-test.csv)). With four requested workers, eight adjacent numeric pairs needed 591,292 bytes instead of 2,098,620 for separate numeric terms. When one existing matrix supplied those columns, scratch fell from 2,098,436 bytes to 1,284. Adding a diagonal to independent columns still needed the full panel.

## Timing

With passive OpenMP waiting the median full kernel time ratio across cases was 0.941 then 0.896 for one requested worker and 0.910 then 0.902 for four. The 16 × 1,024 weighted matrix term fell from 11.67 to 3.58 ms and from 13.45 to 3.94 ms. The 8,199 × 256 weighted separate terms case rose from 9.00 to 12.29 ms with four workers on the first run. The largest four-worker increase in the repeat was 0.046 ms. Individual timings on a shared machine are noisy.

### End-to-end checks

The [graph driver](../scheduler/run.py) verified all 320 configurations in [Python](final/python.csv) and [R](final/r.csv) against eager references or expected errors. We used nine alternating pairs of three calls per case with one and four requested workers. The top-level [Python](python.csv) and [R](r.csv) files record the preliminary build only. For the repeat we used 13 paired batches of four calls on hybrid, factors, slope and crossed designs with full, near, random, diag_near, diag_random and overlap requests. The table gives summed new medians divided by summed old medians. The complete sweep rows exclude the tiny design and use the [scheduler groups](../scheduler/stats.py).

| Graph group | Python | R | [Python repeat](repeat/python.csv) | [R repeat](repeat/r.csv) |
|---|---:|---:|---:|---:|
| Factor selections | 0.980 | 0.951 | 0.951 | 0.943 |
| Factor selections with diagonal or overlap | 1.013 | 1.051 | 0.921 | 1.045 |
| Full Gram, all measured designs except tiny | 0.984 | 1.041 | 1.004 | 0.993 |

The strongest repeatable benefit is lower scratch. Full graph performance varies. R combined selections took about 5% longer in both sweeps, with a largest repeat increase of 0.621 ms. A diagonal requires every term and usually leaves little opportunity to reduce packing. Nearby selections alone on the 30,003 × 64 hybrid design fell from 0.249 to 0.141 ms in the one-worker Python repeat and from 1.220 to 0.549 ms in R. These estimates concern the incremental change after shared scheduling.

## Reproduce

In a disposable copy of the current source tree, apply [baseline.patch](baseline.patch) with `git apply --unidiff-zero` and run `make sync` to obtain the pre-packing baseline. For earlier scheduler work apply the parent directory's patch only after this one. Follow the [allocation instructions](allocations.md#replay) using passive OpenMP waiting. To check projections with those same instrumented builds, set work to the printed temporary path and run from the repository root.

```sh
py=python/.venv/bin/python
site=$("$py" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
for tree in base test; do
    PYTHONPATH="$work/$tree/python/src:$site" OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE \
        "$py" -S notes/query-planner/full/packing/project.py > "$work/project-$tree.csv"
done
```
