# Multiplication consumers

## Decision

Consolidate preparation of coefficient tables. Keep the two existing destinations for the structured multiplication loop. Defer a callback interface until another consumer has a tested numerical contract.

At c882c760 the structured paths for storing a product and streaming its prediction diagonal already share [mult_blocks](../../c/src/structured.c). They differ in where the product goes. A stored block writes to the final matrix using a leading dimension of n. A streamed block writes to worker scratch with a leading dimension equal to the actual row count, checks the product range, then contracts against the design rows. The last block may be shorter. The streaming path also checks V before computing anything.

## Tested simplification
The [isolated patch](consumers.patch) is relative to c882c760. Check it with `git apply --check --unidiff-zero notes/query-planner/consumers.patch` on that revision. It affects the canonical C sources only.

An isolated prototype moved xtx_core_mult next to mult_blocks. Its only ordinary caller of xtx_core_struct_mult can then call mult_blocks directly, eliminating the forwarding function and its header declaration. The prototype made the one-term builder private to [contract.c](../../c/src/contract.c) and exposed one internal helper, xtx_mult_tables(S, B, K). Four paths can now share the same preparation code.

- Ordinary structured multiplication after the single-column fast path.
- Streamed prediction diagonals with K equal to the design width.
- The optional prediction in xtx_core_predict.
- The single-column coefficient tables in xtx_row_pass_new. This still needs a loop for lengths and in-place flags.

Each caller retains its allocation lifetime. No tables are cached between calls. This removes duplicate source code. Each path already prepared tables once per invocation, so there is no expected reduction in arithmetic. Keep the one-column xtx_tiles_product path because it preserves design order under cancellation. Keep host-specific row ordering for contractions.

For the isolated Meson release build, 453 Python tests passed across test_graph_prediction_diagonal, test_tile_plan, test_tiled, test_products, test_design, test_panel_plan and test_algebra_fast. The isolated R installation passed all 46 assertions in test_graph_contraction.R. These are focused checks, not full suites.

For a direct comparison with the existing Python build, use the mixed formula and execute function from [the streaming benchmark](stream-python.py), seed 111, generating x directly as a length-n normal vector, then the integer and Boolean columns and asymmetric normal V. For each of (4096, 16), (70003, 96) and (4000, 512), compare D times the first vector, first three columns and all columns of V, then both streamed and stored prediction diagonals at one and four workers with single-threaded BLAS. All 30 result arrays matched byte for byte on this host.

## Next consumer

A private row sum or squared norm could read the finished product block before reuse. For 70,003 rows and 96 result columns the materialized product requires 53,762,304 bytes. Under the current streaming block policy the product scratch is 2,048 × 96 × 8 bytes per worker, or 6 MiB total for four workers. A row sum also needs 560,024 bytes of output. These counts exclude coefficient tables, design storage and other scratch. The exact consumer needs no sparse row reconstruction if it only reads product values.

Preserve rounding at the product boundary. In both R and NumPy, taking X = [1, 1] and B with rows [1e16, −1e16] and [1, 1] produces a row sum of zero for X B. Multiplying X by the row sums of B gives two. This rules out replacing the block reduction with a smaller matrix action by default.

Before adding a consumer, check the host reduction order, NA and NaN handling, overflow warnings, requested dimensions, names, and explicit or shared products. A reduction over multiple row blocks also needs a defined merge order. The existing tile interpreter already handles some vector residuals, so avoid a second expression evaluator in the matrix path.
