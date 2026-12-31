# C planner scaling (Kata s8qy)

These timings isolate [xtx_plan](../../../c/src/plan.c) on existing flat records. Both implementations are linked into the [same program](planner.c). One invocation includes C scratch allocation and release, graph validation, scheduling, writing and freeing the returned instructions. There are no numerical arrays. Metadata describes 100,000 × 50 designs. Numerical work, host graph conversion, BLAS and worker startup are excluded. Each row reports the median microseconds per call from seven alternating batches on one CPU. The [CSV](planner.csv) includes the full sweep of 4, 16, 64, 256, 1,024 and 4,096 nodes. These are scaling stress cases. Their gains cannot be applied to small host graphs or to end-to-end execution.

| Graph | Before at 1,024 | After at 1,024 | Before at 4,096 | After at 4,096 |
|---|---:|---:|---:|---:|
| Unsupported chain | 25.7 | 23.3 | 101.7 | 91.2 |
| Dependent reductions | 3,737.8 | 31.8 | 57,298.5 | 131.5 |
| Identical full Grams | 35.8 | 48.5 | 142.0 | 184.4 |
| Independent designs and Grams | 4,676.1 | 93.3 | 66,970.6 | 337.5 |
| One design with distinct weights | 20,095.2 | 82.7 | 320,434.2 | 335.4 |
| Independent dense scores | 12,451.0 | 129.7 | 197,792.5 | 516.5 |
| Adjacent solves | 29.9 | 26.9 | 114.0 | 107.6 |
| Predictions and quadratic forms | 279.4 | 28.6 | 3,865.5 | 111.7 |
| Independent selected entries | 933.5 | 40.1 | 14,588.2 | 158.6 |
| Pairs of panel reductions | 3,895.8 | 55.6 | 61,245.3 | 245.5 |
| Independent Gram and score pairs | 3,187.3 | 86.4 | 49,253.2 | 341.0 |
| Independent row expressions | 1,402.2 | 51.5 | 21,696.6 | 236.2 |

The largest four-node increase was under 0.03 µs. Repeated exact copies regress in this synthetic case. The old code immediately found the first matrix, whereas building an index has a cost per operation. At 4,096 copies that added 42 µs. Hosts may already coalesce identical operations.

## Changes and limits

* The consumer index uses one head per internal and external operand. Links reuse workspace between passes. Inserting in reverse graph order preserves first-match semantics. The extra scratch is one integer per node and outside operand. Every call builds its own index and releases it with the original arena. Nothing refers to arrays across calls.
* Gram candidates are bucketed by the two operand IDs. Bucket membership alone never implies equality. The existing stage, weight validation, fresh values, decline state and copy checks still apply. A collision can lengthen a scan. Response and panel indexes limit searches to the same design. Adjacent solves already take a linear pass and preserve evaluation order, so a separate factorization index would duplicate work.
* An external-only panel without a projection and an external-only Gram pair consume no internal edges. They can skip recounting every operation. A panel that returns a requested projection can still have related sums even if the projection itself reads only external data. An earlier prototype failed this case in the differential fuzzer, so projected panels retain full relationship checks.
* Compiled row programs track the interval of marked operations. A sum cannot read a marked value before the first marked operation or after the final sum. A program whose entire dependency set consists of private registers and external operands can retire those registers without recounting the whole graph. Independent short row programs previously showed quadratic growth even with design indexing.
* Once the row compiler finishes, its two temporary arrays hold algebra and reduction lists per stage. The earlier temporary holds array links their nodes. This removes whole-graph walks per stage. Prediction pairing uses a list per left operand and removes an eligible product after matching. When the second operation has only external inputs there is no dependency search to perform.

All twelve shapes in the experiment scaled close to linearly at the larger sizes. This is not a worst-case guarantee. Long transparent alias chains, many candidates for one design with incompatible weights, collisions, overlapping sums or deeply interleaved programs can still require repeated work. No machine-specific threshold was introduced.

## Reproduction and checks

Retrieve the pre-change planner in a temporary copy of this revision using [baseline.patch](baseline.patch). Run from the repository root, passing the old C source path. The script uses the current public planner ABI, checks every instruction and stage against the baseline before timing, then replays the [random graph harness](../../../tools/fuzz-plan.c) through a [comparison wrapper](compare-plans.c). Replace CPU 14 with an available CPU.

```sh
taskset -c 14 sh notes/query-planner/speed/planner.sh /path/to/old/c/src/plan.c > /tmp/planner.csv
make fuzz-plan
```

The scored benchmark used GCC -O3. The isolated differential run matched three million randomized graphs, including retries. A separate address and undefined behavior sanitizer run completed five million graphs, including damaged graph inputs. Timing on a shared machine varies with competing jobs. A [second run](planner-repeat.csv) records that variability.
