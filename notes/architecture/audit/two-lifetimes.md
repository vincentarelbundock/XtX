# Two lifetimes for local data

**Borrow for one call. Own what later calls must see unchanged.** Keep the same arithmetic in both. This proposal follows a static review of `1086f9fa`. Costs here are payload estimates. See the [measured binding costs and QR example](NEXT.md#5-give-each-buffer-one-lifetime).

| Contract | Caller | XtX |
|---|---|---|
| Borrow | Keep data stable during a call. Changes between calls affect shared values. Conversion or filtering may have copied them. | Retain layout and references. Recheck mutable values on every call. |
| Own | Bound steps and local QR use captured values. Share one `design_own(X, fixed)` across fits. | Cache checks only on private buffers. Check changing weights, coefficients and row inputs every call. |

Track ownership per buffer. Borrowed matrices avoid an initial copy but may require a full range scan per product. Owning 100,000 by 128 doubles costs 102.4 MB plus validation. One slope and its integer codes cost 1.2 MB before maps. Each fixed double vector adds 0.8 MB. DuckDB bindings require a stable source and cannot promise local ownership.

## Consolidation

1. Replace Python's separate component-copy rules in `_qr._snapshot` and `_storage._snapshot` with one operation that freezes numeric columns, factor codes, maps and scales. Copy each exposed buffer once. Deduplicate identical views only, accounting for offset, strides, shape and type. Explicit ownership must detach even from source design internals, as `test_explicit_snapshot_detaches_the_source_design` requires.
2. In R freeze borrowed inputs before `xtx_qr_factor` and centering. Today `xtx_new_qr` retains the supplied design. Later products could read different values from those factored. Likewise keep row-backed Gram operators consistent with their saved diagonal and preconditioner. Compact operators can release rows after computing sufficient moments.
3. Cache a result only when all its inputs are owned, including scales and both parents of combinations. Unify Python's `_verdict`, `design_finite`, `_bounded` and `_shared_storage` checks. Extend R's `xtx_struct_ok` guard to `xtx_sub_bad`, `xtx_sub_bounded`, grouped rows and QR centering. Neither pointer equality nor `identical` detects writes through aliases. Once validated layouts live on private payloads, remove the source comparison and secondary environment in `r/R/storage.R` and Python's separate `row_snapshot` cache.
4. Keep training transforms, contrasts, levels and column order in the model plan or Formulaic spec. Predict on fresh rows. Numerical snapshots need no source frame. Column selections inherit the parent lifetime. Mark gathered buffers owned in R's `xtx_rows` to avoid copying again at bind. Replacements can reuse checks on unchanged owned columns.

## Acceptance tests

| Exercise | Required result |
|---|---|
| R `data.table::set`, row-wise `:=`, ALTREP, replacement | `xtx_unwrap_vars` already detaches model-frame vectors and ALTREP. Correct the no-copy claim in `design_matrix.R`. Whole matrices may remain borrowed. A locked binding alone cannot prevent by-reference writes. |
| NumPy C/F layouts, unaligned and masked inputs, read-only sibling, `setflags`, reshape and GC | Preserve borrowed dense `copy=False`. For owned arrays, test the entire base chain for writable aliases. Use immutable backing or refuse the view. Normal conversions copy. |
| Finite → NaN → large finite → ordinary slope, omitted levels, repeated columns and rows, combinations and scales | Live scores, Gram, finite checks and subset repairs match freshly constructed designs. Saved QR coefficients and fitted values stay fixed. |
| Two programs, reordered named designs, grouped and plain binds, added fixed inputs | Count one copy per distinct borrowed buffer, no repeat copies or range scans on reuse. Reject fixed overrides. |
| Round-trip owner, step and model with training levels | Serialize values, maps, dimensions, names and program records. Rebuild descriptors and revalidate on restore. R retains the protected matrix after losing its pointer address. Python's structured descriptor pickles by terms. Dense capsules and step closures require explicit reconstruction or a clear refusal. |
