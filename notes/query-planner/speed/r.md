# R capture and planning costs

Kata s8qy, items 1–3. [The measurements](r-steps.csv) isolate the changes in [graph.R](../../../r/R/graph.R), [graph_plan.R](../../../r/R/graph_plan.R) and the [R planner binding](../../../r/src/remote.c). Both builds use the same C planner from the immediate pre-#38 working tree, before the ordinary-matrix adapters and new C scheduling changes. The estimates exclude parsing, evaluation and numerical kernels.

## Decisions

1. Assign negative operand IDs using R's graph-local address hash table. The table and outside list keep objects alive for the block and are cleared at exit. Aliases keep one ID. A copy gets a separate ID even if every entry is equal. Copy-on-modify now protects the original reference without a fresh payload comparison. This trades sharing of distinct equal arrays for predictable registration time. The three-argument weighted cross-product check also compares operand IDs. A distinct but equal pair takes the ordinary host route.
2. Preserve scalar equality. An address-only prototype failed one repeated-power assertion and three plan goldens. R can allocate different objects for repeated literals. Bare numeric, integer and logical constants therefore use value keys, with a separate negative-zero key since R's default value hash equates both signs. This table cannot contain string operands. Matrices with one cell and other attributed values still use the reference table. The corrected version passed all four original assertions without changing a golden plan.
3. Infer shape and dimnames on first request. Cache the axes in the node, including an unknown shape. The size and type required by the planner are still established when an operand is registered. This does not change R's rules for evaluating the arguments of a captured call.
4. Flatten operation records and outside metadata once per append-only graph length. A retry reuses them. Recording more operations after an intermediate request invalidates the cache. Current request flags, done values and their metadata are refreshed for each call because fallback, collection and dropping can change them. A graph with no completed operations no longer needs an R matrix of zeros. The R binding writes named step argument vectors directly, avoiding separate R passes for extracting identifiers and stripping them. There is no cross-block cache.

## Isolated measurements

The [driver](r-steps.py) alternates two independent R processes on one pinned CPU. Each [R worker](r-steps.R) builds a graph of response products over the same 8-column design. It either repeats the same vector, uses separate but equal vectors, or uses distinct values. Capture includes graph and node creation. Warm replanning includes host-to-core conversion, C planning and decoding the returned steps, with no completed values. The CSV also times flattening on its own for both graph representations. This explicitly forces flattening in both builds, even though the new warm path skips it. Columns are medians of 11 samples in microseconds.

| Rows | Products | Response inputs | Capture before | Capture after | Replan before | Replan after |
|---:|---:|---|---:|---:|---:|---:|
| 503 | 1 | One | 62 | 61 | 14.5 | 5.1 |
| 503 | 80 | Separate equal | 3,400 | 2,924 | 32.9 | 22.0 |
| 100,003 | 1 | One | 58 | 55 | 13.8 | 5.1 |
| 100,003 | 8 | Separate equal | 2,965 | 245 | 16.0 | 6.9 |
| 100,003 | 80 | Repeated alias | 2,995 | 2,099 | 31.2 | 19.1 |
| 100,003 | 80 | Separate equal | 33,160 | 2,391 | 30.0 | 20.3 |
| 100,003 | 80 | Distinct | 3,840 | 2,492 | 38.7 | 21.6 |

The separate-equal case is the clearest evidence for avoiding value comparison. The earlier implementation had to read through the last element of each equal input. A real program that assigns new names to the same response would see the more modest alias gain. Wall times vary with system load. R still constructs lists and environments per node, so these results do not establish asymptotic linearity.

Run from the repository root with two R library directories. The [registry checks](../../../r/inst/tinytest/test_graph_registry.R) exercise aliasing, distinct equal matrices, mutation, scalar types, signed zero, deferred axes and extension after a plan request.

```sh
taskset -c 8 python3 notes/query-planner/speed/r-steps.py "$BASE_LIB" "$CANDIDATE_LIB"
```
