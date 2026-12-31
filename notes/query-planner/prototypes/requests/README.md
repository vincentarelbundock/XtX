# Shared Gram requests with specialized execution

**Adopt a small shared description of output regions. Keep specialized algorithms for computing them.** This experiment tests whether we can preserve the structure of each request while identifying already covered work. It proposes an internal C representation. Neither language needs a new function.

## What the prototype demonstrates

[request.c](request.c) uses an ordered pair of operand identities, a weighting identity and one of three shapes. A rectangle describes a full matrix, a selected axis, a block of columns or a response cross-product. A diagonal stays symbolic. A cell describes one paired position. A consumer retains its original order, orientation and result shape while the planner removes fully covered work. Repeated cells collapse after sorting. A full output dominates its diagonal even when requested last. Distinct weights remain distinct. Reversing a cell or a whole rectangle is valid only within a self-product already proven symmetric.

[test.c](test.c) compares the normalized coverage to an independent exhaustive grid on 10,000 small request sets. It checks every cell, every two-by-two block, both orientations and two weighting identities. Both the optimized and sanitizer builds passed. Three examples illustrate the storage and computation consequences.

| Request | Observed planning result |
|---|---|
| Width INT_MAX, diagonal, two adjacent whole columns and a covered cell | Two records. No array indexed by the design width. |
| Width 32, response widths 1 and 31, both cross-products and only the first response square plus the design Gram | Four rectangles, 2,049 destination doubles versus 4,096 for the augmented square. A repeated cross-product and projected design diagonal added no work. |
| Intercept and eight 32-level treatment-coded factors, diagonal and two distinct entries in the same cross-factor block | The term intersection test marked 10 of 45 upper-triangle term pairs, including the nine self pairs. |

These counts concern requested values and potential work. They exclude host copies and scratch. The test calls no numerical kernels and makes no timing claim. The cell oracle deliberately checks tiny widths. The INT_MAX example uses metadata only.

## Where to put it

1. Retain the cheap backward demand flags in [plan.c](../../../../c/src/plan.c) for graph scheduling, retries and full readers. Construct actual regions only when compatible products are ready. The host still resolves names, masks, broadcasting, indexing errors and any mutable selectors at execution.
2. Start with [independent response blocks](../../augmentation.md). Describe each requested rectangle or square by its operands and destination. Use the existing layout for the common case with no response squares. The batch is a collection of requests, never an instruction to compute every pair of operands.
3. For structured selections, supply the same term-pair iterator to both loops in gram_plan and the loop in gram_sum_assemble in [structured.c](../../../../c/src/structured.c). The first loop sizes storage, the second records moment IDs, and assembly consumes them in order. Skipping a pair in only one of these loops can read the wrong moment. Map actual design columns to terms, including permutations, before selecting pairs. Dense accumulators have their own layout and need a separate cost and workspace check. Output coverage alone cannot shrink a packed BLAS update.
4. Retain the diagonal, dense block, moment and sparse row kernels. The prototype's route function only labels candidates from capabilities supplied by the caller. A failed range check, unsupported host operation or scratch allocation limit must allow a safe retry. Keep downstream consumers unmodified until the whole candidate has succeeded.

## Why a single numerical kernel is the wrong target

In [the six current-build comparisons](../../regions.md), forcing every diagonal through generic coordinate pairs cost about 1.5–4.4 times the specialized route. Combining a diagonal and scattered cells helped the two mixed designs but the dense result changed direction with the worker count. A logical union therefore need not execute in one pass. It can still feed [squared contrasts](../../../../c/src/contract.c) and direct row dots separately. A shared request also leaves room for a single structured moment pass when an existing table can supply both outputs.

## Limits and next checks

- This implementation handles containment and duplicate removal. Partially intersecting rectangles stay intact. The term test unions their coverage so a pair need only be scheduled once. A production executor must map each reader back to the chosen source, including duplicate indices and output ownership. Existing R and Python [axis precedence](../../coordinates.md) can differ when two computed columns cover one entry.
- Each invocation assumes one compatible stage, row population, scale, grouping and arithmetic contract. A real caller must enforce these restrictions and distinguish weighting order, pending values, already materialized outputs and declined attempts. A structural zero needs a proof that discarding it preserves nonfinite behavior. This experiment makes no such inference.
- For b rectangles and diagonals and k cells, containment can require O(b² + bk) comparisons plus sorting k cells. The simple test scans requests for each term pair. Avoid using that scan for large scattered selections. Reuse the native sorted pair arrays, index by term pair and keep the existing cheap whole-column map. Never generate one record per entry of a full requested block.
- Before integrating a new route, compare it to the existing path on both hosts with dense, mixed, sparse and unsafe inputs. Verify shape, names, duplicate order, cancellation, fallback and full-result lifetimes. Measure planning time, native peak workspace and end-to-end execution separately. No fitted crossover follows from these checks.

## Replay

Run from this directory.

~~~sh
d=$(mktemp -d)
cc -std=c11 -Wall -Wextra -Werror -pedantic -O2 test.c -o "$d/test"
"$d/test"
cc -std=c11 -Wall -Wextra -Werror -pedantic -O1 -g -fsanitize=address,undefined test.c -o "$d/test-san"
"$d/test-san"
~~~
