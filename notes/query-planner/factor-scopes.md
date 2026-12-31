# Reusing triangular solves across rows

Decision: keep direct solves as the default for a supplied triangular factor. Reuse an existing partition of identical design inputs when available. Do not introduce a condition-number cutoff or estimate a profitable duplicate rate.

## Methods

The [harness](factor-scopes.py) uses a [C tuple map and vector evaluator](factor-scopes.c) with NumPy and SciPy for setup. All tests use in-memory Formulaic designs with complete data, unscaled scalar numeric components, double precision, unpivoted upper factors and dimensions fitting C int. The timing cases use a unit ridge to isolate execution from conditioning. Timings include constructing tables, inverse where requested, and the final evaluation. Building the design and initial triangular factor is common and excluded. Medians of five calls with rotating order, one BLAS worker and one or four XtX workers. These are exploratory comparisons on a shared machine. The setup and NumPy QR are serial and machine load varied across runs.

[Scope results](factor-scopes.csv) compare five methods.

* Covariance forms the inverse from the supplied factor and uses the existing covariance kernel.
* Solve is the current blocked triangular solve.
* Local collects terms by their categorical variables and numeric product. It solves their basis vectors together, then forms the transformed row as a sum before taking its squared norm. An interaction uses its own observed tuples. Unrelated factors never form joint keys.
* Joint QR additionally reduces the transformed coefficients of each observed combination to a small triangular factor. The temporary stack is blocked by the existing 65,536-double panel budget. This only controls scratch space. Storage for the final factors scales with observed combinations times squared numeric width.
* Structural uses QR if just one nonempty set of factor variables remains, local for multiple sets, and the ordinary solve for numeric designs.

With four 32-level factors, 100,000 rows and formula x*g+h+j+k, the Cartesian product has 1,048,576 combinations. Joint QR compressed 95,361 tuples. Local solved only 160 vectors. Incremental peak RSS in MiB in separate Linux processes after resetting the high-water mark was 0.68 covariance, 0.38 direct, 0.70 local, 8.00 joint and 0.70 structural. RSS reflects allocator reuse, not total allocations. The original Cartesian basis alone would occupy 2.45 GiB. Neither prototype requires that allocation. Local can still need large dense basis tables when a single term has many levels.

## Why the promising basis methods fail

[Stress results](factor-scopes-stress.csv) give maximum absolute errors against the squared row norms of Q from a direct thin QR of X. Each method receives the same R, without ridge or a Gram computation. With y = x + 1e-12 times independent noise and formula (x+y)*g, the direct error was 1.95e-5. Both basis methods reached 8.7e10 on a quantity bounded by one. Solving independent components can create very large intermediate values that must cancel when combined. Compressing already inaccurate vectors cannot recover lost information. An ill-conditioning cutoff would introduce another decision without a general error guarantee.

## Exact reuse

[Reuse results](factor-reuse.csv) include finding representatives, selecting their inputs, solving them with the existing kernel, and scattering the result. The map compares full keys after hash matches. Timing cases agreed exactly, and the stress cases with ten repetitions matched direct solves within the tested tolerance. Different BLAS panel shapes need not give bitwise equality generally. Discovery cost matters on continuous designs even with no duplicates.

For production, consume a known row map only if it proves equality of all inputs to the solve under the same factor, pivot, scales, selections and design transformations. Group labels alone are insufficient for varying slopes. R's xtx_dedup_groups already caches some maps. Read a compatible existing map without invoking its fitted cost heuristic. Python could reuse partitions supplied by an upstream grouping operation with the same guarantees. Keep the direct path when no proof is available. Do not introduce a search on every call. No production changes in this experiment.

## Reproduction from repository root

Use a Linux environment with the Python development dependencies and GCC with OpenMP.

~~~sh
dir=notes/query-planner
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE PYTHONPATH=python/tests
gcc -O3 -ffp-contract=off -shared -fPIC -fopenmp "$dir/factor-scopes.c" -o /tmp/scopes.so
probe_scopes() { python/.venv/bin/python "$dir/factor-scopes.py" /tmp/scopes.so "$@"; }
probe_scopes
probe_scopes stress
probe_scopes reuse
for method in cov solve local joint structural; do probe_scopes "$method"; done
~~~

## Production follow-up

The [shared helper](../../c/src/groups.c) now finds exact partitions for structured, purely categorical designs in R and Python. Multiplying the distinct input factors' level counts gives an upper bound on the number of different rows. If this bound is strictly less than n, repetition is guaranteed and the code can index a table smaller than n without hashing. The bound is checked by division before multiplication. Missing or unsupported codes fall back to direct evaluation. A product at least n leaves the question unresolved, so the helper skips discovery. This replaces the previous Python prediction helper's half-n memory rule with a proof of repetition. Its two temporary tables can now each approach n integers.

The [blocked solve](../../c/src/rows.c) processes the first representative of each pattern and expands results backwards in place. R also accepts exact cached partitions of plain structured designs, including those with numeric predictors. Its existing xtx.dedup option can disable reuse or explicitly request a search. NumPy codes can change, so the shared helper reads them anew for each eligible call. Neither host infers equality from group membership when there is an unaccounted slope or scale. This is kernel-level reuse. There is no persistent graph-wide cache of NumPy inputs.

The [R benchmark](factor-partition.R) compares the public operation with reuse disabled, a cold map and a known map. The [Python benchmark](factor-partition.py) compares two builds of the native extension, omitting just the grouping call in the control. Use the same compiler and BLAS settings in both builds. Timings from different hosts and runs are not directly comparable. The experiments use 100,000 rows, 64 levels of g, and 8 levels of h. A repeated integer in R takes four values. The optional mixed-design map was built before timing its cached calls. Continuous x is unique in these runs.

Column pivoting applies to every representative. BLAS panel sizes can change the rounding of a triangular solve, especially with almost dependent predictors. The R test compares the expanded output to solving just the representatives, and both panel layouts to the diagonal of the projection from a direct QR.
