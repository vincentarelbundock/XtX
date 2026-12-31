# R host consolidation

Keep the named sequential form of `design_fuse()` small. For braced expressions, share the row program with prepared functions and keep a host evaluator for everything that needs R values. A direct replacement by the prepared interface would lose working cases.

## Changes

Compared with 831b667e, ten R source files gained 176 lines and lost 368, a net reduction of 192 lines. No public functions or registrations were removed.

* In `algebra.R`, one method factory now handles 16 summary registrations across local, remote, subset and column classes. Column summaries use the existing ungrouped statistic implementation. Keep the order of division for row means on each backend to avoid changing rounding. Subsets still select the relevant columns.
* Six cross-product dispatchers now share argument recovery and graph deferral. R's primitive can lose argument names, including names passed through dots. The factory recovers the call in the method frame. Group statistics and sparse matrix methods have different contracts and stay separate.
* Full, selected and grouped Gram products share the entry calculation and dense dispatch. Preserve the unweighted symmetric primitive, paired column indexing and the selected-entry cost decision. Matching cache environments alone cannot prove that two designs are identical.
* Plan records store references once for execution and preview. The executor uses the result records to place row outputs. Indexing and residual execution share a single call helper that preserves missing arguments. Shape metadata is now cached as requested, avoiding a full graph walk for unrelated nodes.
* `design_finite()` retains the cheap bound for ordinary safe inputs. The fallback now uses `finite_rows()` and bounded row blocks where needed. A sum of two finite entries of 1e308 overflows. The previous check rejected both dense and structured designs in that case. Eight new assertions in `test_design_finite.R` distinguish the original entries and cancellation from genuinely overflowing doubling and addition. Exceptional values can require more entry visits. A single wide row can exceed the target block size.

## What can still go

I checked internal names against callers, tests and NAMESPACE. Low reference counts alone are unreliable. Remote min/max helpers have direct NA tests, the chunk threshold is used in tests and contributor guidance, and selected Gram paths have numeric and differential coverage. The previous separate row-summary, deferred cross-product and bound-computation helpers have no remaining callers. I left prepared entry points to the public API work.

The reviewed inventory in lines is graph 432, graph_plan 282, graph_compress 292, fuse 221, fuse_block 128, explain 91 and row_sql 92. The 1,538 total includes documentation and shared functionality. It is an upper bound on the review surface, not an estimate of removable lines.

1. Start with straight-line braced expressions. Both paths already consume row instructions and output records. Have a single lowering path for eligible operations and keep references to host values only for residual calls. Compare actual plans and preview with all 33 golden cases. Keep the host fallback for declined tiles and unsupported SQL. Require identical results, matrix rank, labels, failure boundaries and database transfers before deleting either lowering path.
2. Replace host shape inference only once common metadata supports unknown dimensions without a database query. Check deep chains on first metadata access because lazy inference can recurse. Preserve cached `design_compute()` results and the ability to ask for a width without forcing a row count.
3. Removing dynamic graph capture would require a replacement for methods called inside supported helpers. Exercise masked names, unforced promises, subsetting and grouped operations first. The named sequential form also needs earlier bindings, dollar expressions and forwarded dots. It does not need a row planner.
4. The explicit compression path handles polynomial moments and grouping. Keep it until a replacement can perform the same grouped computations and refuse unsafe cases. Use `test_graph_compress.R` and `test_fuse_refusals.R` as checks. A row-only compiler cannot absorb host solves and downstream dependent operations in one pass.

## Verification scope

Single-thread in-process checks loaded modified definitions over the installed library without a rebuild. Dense, structured, scaled, subset and combined summaries and products agreed with dense references, including forwarded weights and a grouped product. All 33 R plan texts matched. The attached installed export initially gave two stale failures in the new tests. With the modified function bound explicitly, all 83 dense comparisons and 11 further finite assertions passed using direct assertions. A clean installation and both full suites remain the integration checks. Regenerate the updated finiteness help and verify S3 registrations after documentation generation. No timing claims.

## Integration follow-up

The final C change routes single responses, implicit ones and factor response matrices through the same reduction. The earlier vector-only change broke exact agreement with column sums and with a column extracted from a matrix. The exact tests were retained. See the [combined audit](README.md) for final suite results and the [retirement proposal](FUSION.md) for the longer-term API decision.
