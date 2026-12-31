# R tests after retiring capture

The old shared plan fixture contained 33 examples. It compared schedules and
instruction numbers from the two block recorders. There is no residual host
schedule to compare after removing capture. The R suite no longer reads
`r/inst/golden/plans.txt`. Both languages have moved off that file, so its generator and the
fixture have been removed. The numerical golden tests are independent.

| Former plan examples | Current checks in r/inst/tinytest |
| --- | --- |
| Gram, response, multiple responses, diagonal, signed weights, differently scaled inputs | test_graph_moments.R, test_design_products.R, test_graph_reuse.R |
| Logistic and other losses, comparison counts, integers, unsupported calls | test_graph_tile_compiler.R, test_tile_dispatch.R, test_prepared.R, test_loss_routes.R |
| Subsets of reductions, repeated expressions, shared projections, two predictors | test_graph_tile_eval.R, test_public_rows.R, test_prepared.R |
| Caller retains predictions, estimates, diagonals, weights, or unrelated results | test_design_eval.R, test_design_products.R, test_quadratic_eval.R, test_panel.R |
| Sandwich, sweeps, standardization, scalar versus vector weights | test_graph.R, test_fuse.R, test_group_transform.R, test_design_sweep.R, test_graph_reuse.R |

## What changed

- Ordinary R handles indexing, solves, row intermediates, warnings and host control flow.
  The tests for the old syntax, evaluation frames, unused promises and block-only
  errors were removed. Random products now compare formula and matrix-backed
  designs. The route tests still compare fresh and reused designs to base R.
- Prepared functions check the arithmetic of selected reductions, including all
  seven nonempty combinations of score, scalar and Gram. The low-level tests
  still exercise malformed records, cancellation, subnormals and thread counts.
- `test_explain_details.R` checks the bound evaluator description without sending
  SQL. DBI tracing measures statements, rows and selected columns at execution.
  The grouped score product uses `by` and `then` and must fetch one row.
  `test_fuse.R` checks that ordinary and prepared calls send a failed query
  once, including cancellations.
- Remote means and sums use explicit lazy groups for SQL joins and products.
  Read group counts after the reduction so the query can supply them.
  For sparse two-way tables the caller validates denominators and uses
  Matrix diagonal scaling. This covers the arithmetic and invalid inputs.
  It no longer tests an automatic sparse expression rewrite.
- Column order, collation and integer-factor compression use `design_cells()`.
  The separate normalized cell Gram tests have their own migration.

## Verification and follow-up

Static parsing and whitespace checks passed during migration. No suite was run
as part of this edit. Verify the R suites, especially the SQL transfer checks,
SQLite and other dialects, and the randomized routes. For future cross-language
golden coverage, compare output names, reduction types, shapes and values of
equivalent prepared functions. A test that requires identical internal IDs
would also constrain harmless compiler changes.
