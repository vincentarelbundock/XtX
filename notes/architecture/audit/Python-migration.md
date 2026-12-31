# Python test migration

## What changed

The old shared fixture in `r/inst/golden/plans.txt` described 33 captured
blocks. The Python suite now checks generated instructions for symbolic
reductions directly, then checks values and resource use at execution.
There is no blanket assertion that R and Python produce identical packets
for all 33 examples. The new Python instruction tests use named opcodes so
a change to the integer assigned to an opcode cannot change their meaning.

The table follows the original fixture order. Numbers denote the examples,
not old operation IDs.

| Examples | Coverage after migration |
| --- | --- |
| 1–4, Gram matrices and responses | `test_plans.py` fixes the compiled unit Gram, response, slots and result axes. `test_products.py` checks one column, several columns, and a response too wide to square. |
| 5–9, weighted forms and diagonals | `test_products.py` checks numerical equivalence, independent returned arrays, and weights of different magnitudes. `test_plans.py` checks signed rectangular product orientation at the instruction level. `test_accuracy.py` checks cancellation under output selection and grouping. |
| 10–14, logistic updates and requested outputs | `test_tile_plan.py` compares prepared normal equations and their solve with ordinary algebra on dense and structured data. `test_tiled.py` checks all seven nonempty output masks. A 4096-column gradient test intercepts the executor and checks that it never requests a Gram. Returning row predictions is ordinary algebra. |
| 15–19, other losses, counts, integers, comparisons and unsupported calls | `test_products.py`, `test_tile_plan.py`, `test_random_blocks.py` and `test_prepared.py` cover ordinary NumPy dtypes, broadcasting, errors, and the compiler's narrower grammar. The compiler does not automatically fall back to Python for an arbitrary function. |
| 20–25, two coefficients, prediction, variance, sandwich and constructed responses | `test_plans.py` fixes the separate projection slots for two coefficients. `test_graph.py` checks a fit against a pseudoinverse sandwich. `test_quad_dispatch.py` and `test_products.py` check prediction, quadratic forms and response products. Solves and inverses are ordinary host operations. |
| 26–29, repeated expressions, centering, computed weights and shared prediction | `test_plans.py` fixes one shared exponential projection for three roots and one reduction for duplicate names. `test_prepared.py` compares repeated and named expressions. `test_design_sweep.py` and `test_group_transform.py` check centering and scaling. |
| 30–33, scalar weights, sweeps and unrelated products | `test_products.py` checks rejection in either order, signed zero, and distinct sweep operations. `test_fuse.py` checks independent queries and rejection of mixed DuckDB connections at binding. |

## Execution and transfer checks

- `test_explain.py` checks bound metadata, output ordering, invalid selections,
  grouping and two stages. DuckDB query logs must stay unchanged until
  evaluation. The SQLite solve and scaled product still run directly.
- `test_fuse.py` checks the normal equations and residual diagnostics in
  two prepared statements after row count and schema resolution. It
  retains interruption, conversion, volatility, null and empty-input cases.
  `test_remote_transfer.py` counts transferred rows from actual DuckDB logs
  for ordinary, prepared and clustered products.
- `test_cte.py`, `test_graph.py`, `test_remote_groups.py` and the within-group
  tests request SQL relations with `lazy=True`. They check query counts
  for the numerical result separately from reading metadata. They also
  check repeated lookups, SQL size growth, missing keys and cleanup.
- Randomized algebra tests compare structured, scaled and difference
  designs with dense storage. They retain seed controls, shape checks,
  integer overflow cases and the timeout. The reference here uses the
  same package on a different storage layout. Independent dense numerical
  references remain in the product and differential tests.
- `test_fuse_expressions.py` exercises NumPy, pandas and SciPy consumers of
  prepared matrices and vectors, including mutation and aliasing checks.
  Capture-specific proxy lifetimes, nested scope errors, callback argument
  injection and suppressed execution of arbitrary unused Python code are
  retired with the old interface.

## Gaps and costs

- An explanation no longer previews SQL or reports elapsed time, host
  bytes or runtime cache state. Numerical equivalence alone cannot show
  identical scan counts. The transfer tests use executed queries.
- Reading group metadata after a joined lookup can require a separate
  query. Centering and standardizing can use two joins and two grouped
  subqueries in one statement. The former shared mean and deviation
  optimization and automatic blocked local centering are no longer tested
  as execution guarantees.
- Sparse crosstab tests retain direct division of stored cells, including
  tiny divisors and rejection of invalid group totals, in caller code in
  `test_sparse_products.py`. Ordinary SciPy division alone does not provide that
  guarantee. Applications that need this behavior need an explicit route.
- Prepared reductions use row vectors and plain designs. Matrix-valued
  responses, scaled views and arbitrary host control flow use ordinary
  algebra or explicit materialization. DuckDB provides the prepared SQL
  backend. Other dialects retain ordinary algebra tests.
