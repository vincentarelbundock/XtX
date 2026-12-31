# In-memory C kernels and repeated rows

These measurements compare the builds immediately before and after this pass on one Ryzen AI 7 PRO 450. They measure elapsed time through R or Python and include call overhead. They establish no portable crossover.

## Shared C changes

[Selected Gram accumulation](../../../c/src/rows.c) resolves numeric column pointers for rectangular selections and updates contiguous output entries. Symmetric selections retain the triangular loop. Exceptional inputs retain generic handling to preserve missing-value propagation.

With automatic duplicate detection disabled in both builds, all [20 paired medians](kernel.csv) improved. For 65,536 rows and 128 parent columns, one worker took 71.04 → 44.27 ms for 8 × 128 and 71.08 → 28.46 ms for 128 × 8. Weighted 32 × 32 took 28.96 → 13.16 ms. The two orientations do equal arithmetic but have different contiguous loop lengths. These runs force the selected route. Comparing against full computation and gathering is still necessary to reassess the 16-fold allocation rule.

[Grouping](../../../c/src/groups.c) shares the planner's mixed-radix lookup across callers. Small Cartesian grids provide exact integer indices. Larger grids retain hashing. The build rows of [patterns.csv](patterns.csv) call the C grouping entry point directly. With 400,000 rows and two 128-level factors, medians fell from 3.84–4.03 to 0.58–0.62 ms. At 1,024 levels per factor the hash path showed no clear gain (12.29–13.18 versus 12.55–14.25 ms). Randomized sanitizer checks covered 25,000 grouping cases.

## Binding effects

* R skips the automatic duplicate search for direct numeric rectangles. [Default timings](rectangular.csv) include this change. R also uses C to merge cached group IDs and renumber subsets. Combining two cached 128-level partitions took 11.52–11.61 → 0.60–0.61 ms. Grouped Xᵀy took 22.36–23.81 → 11.52–11.69 ms.
* The [Python C extension](quadratic.md) groups eligible factor rows before calling the existing prediction kernel. Its gains come from evaluating fewer rows. The sparse width gate remains unchanged.

## Reproduction

Run from this directory with old and new R library paths in OLD and NEW. Use fresh output directories. Adjust CPU affinity for the host.

```sh
echo 'options(xtx.dedup=FALSE)' > no-dedup.R
R_PROFILE_USER="$PWD/no-dedup.R" sh rectangular.sh "$OLD" "$NEW" 0,1 kernel
sh rectangular.sh "$OLD" "$NEW" 0,1 default
mkdir refs
for v in oldA newA newB oldB; do
    case "$v" in old*) lib=$OLD ;; *) lib=$NEW ;; esac
    R_LIBS="$lib" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 6 Rscript patterns.R refs > "$v.csv"
done
```

The rectangle script pools five timings per pass across two passes per build and compares serialized results, including 250 stress cases. The 28 grouping cases check exact equality against first-pass references. The published grouping columns are each pass's median of five calls.
