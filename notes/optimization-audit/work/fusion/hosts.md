# In-memory Gram and response products in R and Python

The planner tells both hosts which outputs are requested. Neither host selects a kernel by matrix shape. Without a response square in the step, both pass independent column-major output buffers for XᵀWX and XᵀWY to `xtx_core_struct_pair`. A zero return discards both buffers and the executor evaluates the original expressions. This preserves the ordering of weighted operations outside the shared kernel's range.

## Copies and lifetimes

Here n is the number of observations, p the design width and r the number of distinct response columns concatenated by the host.

| Stage | R | Python |
|---|---|---|
| Input, one response | Reuses ordinary double matrices and plain double vectors. Converts integer inputs and removes attributes on named vectors. | Reuses aligned float64 Fortran matrices and contiguous vectors. Conversion to column-major float64 otherwise needs an n × r copy. |
| Input, several responses | Deduplicates graph IDs and uses one cbind. Integer results of cbind also require conversion to double. | Deduplicates graph IDs and writes directly into a single n × r Fortran allocation. This removes the old column_stack temporary. |
| Output, no requested response square | Attaches dimnames in C while the two outputs are still private. Returns both directly for a single response, or extracts named columns for each distinct operand. | Returns the design Gram and a view of the response buffer for a single operand. Vector results stay one-dimensional. Multiple products get independent copies so mutations cannot affect a repeated result or retain the full buffer. |
| Explicit response square in the step | Extracts the three blocks from the augmented Gram. For multiple operands it also slices the response blocks to restore each operand's labels. | Copies requested blocks from the augmented Gram. Integer indexing preserves scalar results for vector response squares. |

The ordinary pair needs p² + pr output doubles. The augmented route also holds a (p + r)² temporary. Explicit squares outside the planner's augmentation bounds run separately. The shared planner caps multi-input concatenation with the reduction memory budget. The kernel separately bounds response workspace across workers. Neither bound is a ceiling on process memory. In particular, conversion of one large input and allocation of the two return buffers can precede a kernel decline.

The [R allocation probes](memory.csv) count cumulative allocations, including output and scratch. The 4096 × 64 design with four responses fell from 200,368 to 148,824 bytes. For 4096 × 8 with 512 responses the baseline evaluated products separately and used 8,585,080 bytes. Pairing used 8,784,568 bytes. Avoiding an augmented Gram does not guarantee lower allocation than two separate products.

## Checks

- [R graph moments](../../../../r/inst/tinytest/test_graph_moments.R) cover reused operands, integer and multiple named responses, signed weights, nonfinite and extreme inputs, explicit response squares, and fallback with 20,000 columns.
- [Python products](../../../../python/tests/test_products.py) check vector, matrix and scalar shapes, independent results, shared memory on a Fortran input, signed weights, explicit squares on both sides of the augmentation limits, and oversized workspace fallback.
- In a one-off Python interruption test, a 131,072 × 256 numeric design with 256 responses received two timer callbacks during a one-worker pair. The second raised an exception, and a subsequent pair on the same design returned correct results. A shorter case produced only one callback, consistent with the existing 50 ms Python polling interval. A separate [R time-limit test](interrupt.R) interrupted a live pair and verified both outputs on the next call.
- Isolated builds passed 4,131 R assertions across graph moments, graph reuse, structured, golden and plan tests. Python passed 98 product, golden and plan tests with one remote test deselected and one pre-existing pytest generator deprecation warning.
