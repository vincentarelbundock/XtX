# Can one structural Gram scheduler handle rectangles?

See the [R and Python follow-up](validation/README.md) for the overlap prototype, phase and scratch probes, grouped controls and the separate sparse quadratic experiment.

**Keep experimenting with the split view. Leave the 16× guard in place for now.** The guard in `xtx_gram_select` bounds temporary allocation in the current eager path. For these structured designs it also sends some expensive work through a much slower row kernel. A rectangle can instead be represented by two lists of columns and two views of the same terms. The existing cross-product scheduler can accumulate just the corresponding term pairs, reusing BLAS, factor counts and interaction tables. Neither prototype expands a rectangle into a list of coordinates.

This is an isolated feasibility experiment for Kata afws on 59d5eb00, separate from graph capture and the grouped selection path. The patches only target the Python build's copy of C. They deliberately bypass production safety checks and must stay out of shipping builds.

## What changed

- [Masked](masked.patch) uses the full Gram scheduler. Each term gets two bits recording whether it contributes to either axis. The symmetric cursor skips pairs that cannot contribute. The destination maps each parent column to all its positions on either axis, including repeats. Symmetric off-diagonal blocks feed both orientations. A touched raw numeric term still packs its entire width, so selecting one column of a wide term can still allocate a full square of moments.
- [Split](split.patch) builds a view for each axis, reusing the existing two-design scheduler. A raw numeric term becomes contiguous runs of **unique** requested columns in physical order. Factor terms and numeric products are retained whole when touched. Original offsets survive, and the final contraction scatters into the requested order. The views reference the original inputs. The scheduler may still pack selected data, and factor moment tables and per-worker accumulators still consume space. The two views duplicate overlapping columns.
- [Harness](harness.patch) adds a temporary private call so both prototypes can be compared with existing paths in the same build. Each run uses one of the two patches.

## Evidence

Each cell below divides the sum of prototype medians by the sum of medians for the inferred existing choice on matched inputs. For a 128-column structured design with finite weights, the control uses `_gram_sel` through 1,024 requested entries inclusive and `_core.gram` plus gather above that. A value under 1 favors the prototype. The rows give inference about the kernel choice, **not** end-to-end speedups. The full path gets precomputed gather indices, the selected path pays for Python row specifications, and the prototype receives a prepared native design. No method pays for public selection construction here.

| Design | Masked 4,096 rows | Split 4,096 | Masked 65,536 | Split 65,536 | Split wins at 65,536 |
|---|---:|---:|---:|---:|---:|
| 128 continuous columns | 1.656 | 0.435 | 1.725 | 0.478 | 26/32 |
| One 128-level factor | 0.137 | 0.150 | 0.033 | 0.052 | 32/32 |
| 16 continuous and one 112-level factor | 0.289 | 0.231 | 0.282 | 0.159 | 32/32 |
| Numeric × two eight-level factors with main effects | 0.145 | 0.167 | 0.109 | 0.100 | 31/32 |

The [masked](masked.csv) and [split](split.csv) sweeps used eight shapes, signed normal weights or none, and one or four requested workers. Shapes include a single cell, random 7/8/9 × 128 strips, 128 × 9, 32 × 32, 64 × 64, and 73 × 59 with repeats. At 65,536 rows on the mixed design, one worker, no weights, 8 × 128 took 1.86 ms split versus 18.80 ms selected and 2.98 ms full. Moving to 9 × 128 changed split to 1.76 ms and switched the current choice to full at 2.99 ms. On the continuous design at the same height, split took **1.029×** the total time of always using the selected kernel. Much of its apparent gain there comes from avoiding full computation.

The [additional split sweep](broad.csv) used 16,384 rows. It included contiguous 7/8/9 strips in both orientations and three large shapes. The latter expose a systematic problem.

| Design | Split / current for strips | Split / full for 112 × 128, random 120 × 120 and 128 × 128 | Large wins |
|---|---:|---:|---:|
| Continuous | 0.561 | 1.422 | 0/12 |
| Factor | 0.083 | 0.483 | 11/12 |
| Mixed | 0.194 | 0.791 | 7/12 |
| Interaction | 0.224 | 0.910 | 8/12 |

All 656 prototype measurements passed NumPy reference checks (relative tolerance 1e-10, absolute 1e-9). Timings are microseconds, medians of five calls per method in shuffled order, after correctness checks. Runs shared a machine with other workers. Some medians vary substantially. Compare methods within each run. The two versions used different CPU sets, so their absolute times are unsuitable for a direct comparison.

## What would remove the decision?

Partition unique columns into left only, shared and right only. The shared square can use the symmetric kernel and both orientations can read one result. Two remaining products cover left only × all right and shared × right only. This partition requires no crossover parameter. Keep contiguous source strides when legal and benchmark the extra launches and packing for scattered columns. At the term level, share factor tables across the three products. When axes are identical, check for exact symmetry even with signed weights.

Before adopting anything, bound moment storage independently of the requested output, including very wide interactions and overflow checks. Retain safe fallback for nonfinite inputs, extreme values and unsupported layouts. Test the public R and Python paths, integer and Boolean inputs, grouped requests, scales, zero extents, names, error behavior, multiple BLAS implementations and peak scratch. This experiment does not settle the separate grouped dispatch or worker policy.

## Reproduce

The run used Linux, Ryzen AI 7 PRO 450, Python 3.14, NumPy 2.5.5, SciPy 1.18.1 and Meson release builds with OpenMP. From the repository root with the Python development environment available, run the following for each variant in a fresh temporary directory.

```sh
export PATH="$PWD/python/.venv/bin:$PATH" OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
notes="$PWD/notes/query-planner/structured-next"
lib=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
for variant in masked split; do
    d=$(mktemp -d)
    git archive 59d5eb00 python | tar -xf - -C "$d"
    patch -d "$d" -p1 < "$notes/harness.patch"
    patch -d "$d" -p1 < "$notes/$variant.patch"
    meson setup "$d/obj" "$d/python" --buildtype=release
    meson compile -C "$d/obj"
    cp "$d"/obj/_core*.so "$d/python/src/XtX/"
    export PYTHONPATH="$d/python/src:$d/python/tests:$lib"
    cpus=8-11
    if test "$variant" = split; then cpus=0-3; fi
    taskset -c "$cpus" python -S "$notes/bench.py" 4096 65536 > "$d/$variant.csv"
    if test "$variant" = split; then
        taskset -c 8-11 python -S "$notes/bench.py" broad 16384 > "$d/broad.csv"
    fi
    echo "$d"
done
```
