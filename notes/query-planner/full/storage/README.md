# Full Gram storage and worker reduction

Two isolated C prototypes reduced peak scratch without changing worker partitions or the order of sums. In each of 56 structured full-Gram comparisons per prototype, output bytes matched the baseline and the matrix agreed numerically with NumPy. Results apply to the shared structured core invoked from Python. Plain NumPy arrays and the separate dense frontend are outside this experiment.

## Where the storage goes

For q dense columns and T workers, a full Gram holds T square dense accumulators of q² doubles, plus a panel of 2,048 × q doubles per worker and a second panel if weighted. Factor moments, keys and term maps add storage. The final p × p result is separate. Worker zero keeps the dense product until assembly ends, and assembly copies one term pair at a time through scratch. A single matrix-valued numeric term can therefore require another q² doubles. Worker buffers are reduced by contiguous slices in increasing worker order, including the unused lower triangle of the symmetric block.

The [layout prototype](layout.patch) shortens the panel leading dimension to the actual row count for designs shorter than one block. Workers share immutable term offsets. Fully packed numeric designs skip factor moment maps. When physical offsets, widths and ordering coincide with the requested full square, worker zero accumulates directly into the result and mirrors the upper triangle after reduction. The signed-zero normalization follows the original assembly, which skipped zero additions to the cleared result.

The [borrow prototype](borrow.patch) additionally uses an existing numeric matrix as the BLAS input if its single numeric component supplies every packed column. Its leading dimension must fit the BLAS integer type. This also works alongside categorical terms. Weights still require a second panel. Different numeric arrays cannot be treated as a contiguous matrix. The fallback packs them as before.

## Peak live core allocations

The [instrumentation](instrument.py) tracks requested payload bytes between allocations and arena releases on the calling thread. These are MiB of live core scratch. Output arrays, source arrays, Python metadata, allocator overhead and BLAS internals are excluded. This is distinct from peak RSS.

| Input | Workers | Weights | Baseline | Layout | Layout + borrow |
|---|---:|---|---:|---:|---:|
| 16 × 1,024 numeric matrix term | 1 | Yes | 48.326 | 0.250 | 0.125 |
| 16 × 1,024 separate columns | 1 | Yes | 40.338 | 0.254 | 0.254 |
| 16 × 1,024 matrix + 16 indicators | 1 | Yes | 48.562 | 16.805 | 16.680 |
| 8,199 × 256 numeric matrix term | 4 | Yes | 34.624 | 33.532 | 17.532 |
| 8,199 × 256 separate columns | 4 | Yes | 34.130 | 33.533 | 33.533 |
| 8,199 × 256 matrix + 16 indicators | 4 | Yes | 34.818 | 34.818 | 18.818 |

The separate-column control shows why borrowing alone does little for many ordinary formulas. The most portable first changes are sharing immutable offsets, omitting unused factor maps, and using the result as the accumulator when layouts agree. Verify the direct mirror on a quiet machine because strided writes can cost more than contiguous block copies. Test panel stride and borrowing separately under both host BLAS implementations before adoption. Different leading dimensions can alter kernel choice and rounding. Also check split products, row programs, response ranges, contrasts, partial last blocks, interrupts and zero rows before applying the patch beyond the tested full-Gram path.

Keep the current worker reduction order. Lower-triangle values need no combine for a full symmetric accumulator. Skipping them could save roughly half the combine bandwidth, but changing only the combine does not reduce allocation. A packed triangle would lose the ordinary BLAS leading dimension. Avoiding those worker squares via output tiles would require reusing or reconstructing numeric panels across tiles. Measure that tradeoff separately. The mixed design still needs an assembly buffer for its large dense term. A strided read from the worker accumulator directly into the appropriate term block could eliminate that copy without redesigning the worker reduction.

## Reproduction

Run `bash notes/query-planner/full/storage/run.sh /tmp/xtx-gram-base` from the repository root on Linux with CPUs 4–7 available. The source snapshot used structured.c with SHA-256 `0b3d66dfc5c124e2f8228001ff1b240321ffda7e07baf9ef49926959340869cd`. The zero-context patches apply to that snapshot in order. Use the same source revision for the instrumentation. The harness copies the snapshot to temporary directories. Results are [baseline](base.csv), [layout](first.csv) and [layout plus borrowing](test.csv). In each file p is the numeric input width for matrix and columns, the numeric width before adding 16 indicators for mixed, and a sweep label for the factor-only control which always has 16 output columns.

Timing samples are seven warm calls per case, sequential builds, one BLAS worker and multiple other builds and tests active. Even unchanged factor controls differed greatly in wall time. No speedup or regression conclusion follows from these timings.
