# Intermediate lifetimes after projection

At c882c760, the clearest opportunity is to share equivalent projected results **before** deciding which products have a single reader. Merging the two counts alone saves no traversal.

## Observed plans

I inspected the step lists from both R (`xtx_plan_request`) and Python (`f._plan(f._state(outputs))`) on a dense 10 × 3 design D containing 1 through 30, with V the 3 × 3 identity. Define M = D V, Z = M Dᵀ and a = diag(Z). Both hosts produced these plans.

| Outputs | Steps in order |
|---|---|
| a | stream, collect |
| a and another diag(Z) | stream, collect |
| a and sum(a) | stream, together, collect |
| a and sum(M) | call, contraction, together, drop, collect |
| a and diag(t(Z)) | call, contraction, contraction, drop, collect |

The last row has two readers of the same arithmetic after projection. The planner removes Z and its transpose but keeps M and repeats the row dots. For 100,000 rows and 64 columns the stored M alone would take 51.2 MB in doubles. That is a storage calculation, not a measured speedup.

A minimal reproduction in Python follows.

```python
import numpy as np
import XtX

d = XtX.from_array(np.arange(1., 31.).reshape(10, 3))
with XtX.design_fuse() as f:
    m = d @ np.eye(3)
    z = m @ d.T
    a = np.diag(z)
    outputs = [a, np.diag(z.T)]
    print(f._plan(f._state(outputs)))
    x, y = f.compute(outputs)
    np.testing.assert_array_equal(x, y)
```

## What the counts measure

[The C planner](../../c/src/plan.c) propagates a union of requirements in `schedule`. A union loses multiplicity. When two diagonals refer to one covariance, its original edge to M counts once even though two contractions can read M after projection. Counting those edges too early could duplicate a product.

After projection, `stream_products` checks the live incoming references to M before rewriting a private diagonal to consume D and V directly. This changes the dependencies again. During execution planning, `count_uses` handles copy sources, deferred inputs held for the next plan, and operations already covered by fused steps. The last reader can release a temporary in `finish`. Previously returned results may have been mutated and remain owned by the caller.

I tested a temporary C variant replacing the initial zeroing and reader loop of `stream_products` with this initialization and call.

```c
for (int i = 0; i < P->n; i++) {
    P->over[i] = has(P, i, XTX_OP_DONE);
    P->hold[i] = 0;
    P->copy[i] = -1;
}
count_uses(P);
```

I compiled the variant with renamed symbols alongside the original planner at `-O2`. In the normal planning loop of [the fuzz harness](../../tools/fuzz-plan.c) I compared the stage array, plan size and every plan word on every iteration before following the baseline plan. All five million generated graphs matched at seed 1. The separate malformed-input probes ran only against baseline. Only 57 stream steps occurred, so the targeted cases above matter. This experiment checks plan equivalence, not throughput. The variant initializes three arrays and still needs a second count after rewriting. Keep the separate phases.

## Implemented sharing

In the topological projection pass, remember the first diagonal for each projected right-transpose product. A repeated diagonal reads that vector through a single dependency edge, including during a plain retry. Consequently reader counting sees one use of M. The last row of the table now gives stream, copy, collect. A requested M or a second independent use of M still requires storage. If a stream declines, its producer can use a stored contraction. A declined contraction prevents projection through that product on the next plan. Python copies the vector and restores a read-only view, and R retains its usual copy-on-modification behavior.

The isolated change to plan.c passed 27 [Python tests](../../python/tests/test_graph_prediction_diagonal.py) and 51 [R assertions](../../r/inst/tinytest/test_graph_contraction.R), including asymmetric V, transpose, ownership, live products, declined execution and a previously computed M modified by the caller. The sanitizer harness passed five million graphs. A separate one-million-graph variant seeded each graph with M, Z, diag(Z), t(Z) and diag(t(Z)), with random additional readers, already computed results and declined steps. This exercised 489,509 stream steps.

### Isolated performance check

Compared two Python release builds of c882c760, changing only plan.c. The design was 100,000 × 64, with independent standard normal dense inputs and an asymmetric 64 × 64 coefficient matrix from NumPy default_rng(49). Each call recorded and computed a fresh graph, requesting diag(Z) or both diag(Z) and diag(t(Z)). BLAS used one worker. Each cell gives two medians in milliseconds, 15 warm calls each, running baseline, candidate, candidate, baseline. Other work ran concurrently.

| Requested workers | Outputs | Baseline | Candidate |
|---|---|---|---|
| 1 | One | 19.38, 20.12 | 25.25, 18.73 |
| 1 | Both | 39.48, 44.28 | 18.84, 19.47 |
| 4 | One | 6.33, 7.81 | 9.25, 7.00 |
| 4 | Both | 39.31, 44.50 | 8.38, 7.62 |

Python tracemalloc peaks for both outputs fell from 56.83 to 1.53 MiB. The one-output peak stayed at 0.80 MiB. Native scratch is excluded. The first candidate run was slower for one output, a difference that did not repeat. An unrelated product followed by 100 additions took 27.55 and 29.06 µs to plan on baseline versus 28.62 and 29.17 µs on candidate, medians of 20 batches of 200 plans with the graph already recorded. These controls do not establish a systematic timing change.
