# In-memory QR centering and scratch storage

## Decision

Derive the transform from design terms whenever each shifted scalar can be dropped from its term to give an earlier term with matching columns. Each substitution x → x − 1 subtracts the matching block of columns. Since earlier substitutions apply to both blocks, shifting z next turns x:z − z into x:z − z − x + 1. The resulting unit-shift matrix K and variable membership go through the existing long-double product calculation in `xtx_center_closed`. This also preserves R's cache for later shifts. Python expands K in place.

Matching requires the same surviving variable IDs, widths and strides and identical contrasts (including index maps). Missing terms, repeated shifted components and mismatched contrasts fall back to the existing prototype routine. In R, the formula `~ f + f:x` uses full dummy columns for the interaction. The fallback recovers their shifts as combinations of the intercept and treatment contrasts. R keeps its intercept check. No SQL centering code changed.

## Evidence

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript replay.R` here with the updated package installed. The replay uses the same uncached helper with and without the design argument, tests the transform against its known entries, and times each route including seed setup and verification. The figures are median milliseconds per attempt across three batches on CPU 3, with other work running on the machine. These measure centering alone. Successful centering can cause QR to do additional work forming a shifted Gram.

| Formula | Columns | Prototype successes | Direct successes | Prototype ms | Direct ms |
|---|---:|---:|---:|---:|---:|
| g + x | 64 | 4/8 | 8/8 | 2.12 | 0.094 |
| g × x | 128 | 6/8 | 8/8 | 9.50 | 0.219 |
| g + x | 256 | 0/8 | 8/8 | 18.38 | 0.367 |
| g × x | 256 | 6/8 | 8/8 | 46.88 | 0.383 |
| g + x | 2,002 | 0/1 | 1/1 | 2 (declined) | 33 |
| g × x | 2,002 | 0/1 | 1/1 | 1 (declined) | 32 |

See [results.csv](results.csv) for all sizes. Each level has four observations with x centered around 4096. Random prototypes can miss levels or leave an interaction underidentified. Above 2,000 columns, the prototype refuses to allocate its synthetic rows. Direct expansion still needs quadratic storage for K and T and can consume significantly more memory than declining to center. For a design with p columns and v shifts, membership adds 4pv bytes. The tests above 2,000 verify the transform only.

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 Rscript workers.R` for 500 and 100,003 rows, integer, continuous, logical and factor terms. On CPUs 3 and 11, all eight cases satisfied X T = X shifted to within 1e-8 and had identical transforms, rank and pivot at one and two requested workers. The transform itself is serial. R's QR and centering test files passed 889 and 160 checks, and Python's QR file passed 82 tests.

## Other avoidable work in c/src/chol.c

| Function | Decision and remaining risk |
|---|---|
| shift | Allocate the shifted Gram only after the host supplies a transform. A declined shift saves 8(p²+1) bytes of allocation. The transform buffer remains necessary under the current callback contract. |
| xtx_qr_factor | Copy the selected Gram only for a Cholesky attempt. If unshifted, use the reordered factor directly. Saves two k²-double copies for an unshifted pass over k retained columns. |
| split, pass | The basis occupies A until reordering, and products can overwrite S after split. Removes two allocations totaling 16(k²+1) bytes. Release temporary storage after split and each pass so successive k × h work arrays for h hard columns do not accumulate. The order vector and factors live outside that scratch scope. |
| products, residuals | Keep the bounded batches of 32. They trade host callbacks against memory for scattered coefficients. A future selected-column host product could eliminate the full-width zero fill and gather. Test memory, interrupt latency and arithmetic order first. |
| gram_factor, split, xtx_qr_solve | Retain rank checks, condition estimates, pass limits and refinement criteria. These guard numerical error or bound iteration. Eliminating prototype work supplies no evidence for changing them. |
| xtx_center_shift and host sampling | The 100,000-row sample still chooses which variables to shift. It can miss periodic data. The prototype minimum 200, factor 4 and cap 2,000 remain only on the fallback path in memory. Removing that path requires a proof of representability for more general contrasts. |
