# Reproducing the review

Use a fresh scratch directory on Linux. The shell scripts assume GCC, Meson, Ninja, taskset, R with microbenchmark and the project dependencies. The run used Python 3.15 and R 4.5. Set REPO to the absolute path of the reviewed tree. Set XTX_ENV to a shell file exporting PATH and PYTHONPATH, including dependency site-packages for python -S. Use single-thread BLAS. Scripts pin CPUs 0 through 7 across separate experiments. Adjust CPU identifiers for the host. Work on copies because rerunning scripts replaces result files.

```sh
source "$XTX_ENV"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir main before
git -C "$REPO" archive 4f94fb5e | tar -x -C main
git -C "$REPO" archive 65af0524 | tar -x -C before
rsync -a --exclude=.git --exclude=.venv --exclude='*.so' --exclude='*.o' "$REPO/" final/
cp -a final/notes/architecture/opportunities/review review
cp -a final after
(cd after && git apply ../review/candidate.patch)
for v in main before after final; do bash review/build.sh "$v"; done
python3 review/inventory.py --repo "$REPO" --after after --trimmed final >review/inventory.tsv
bash review/paired.sh >review/paired.tsv
for v in main before after final; do
    R_LIBS="$PWD/R-$v" taskset -c 5 Rscript --vanilla review/workloads.R "$v" 7 20000
done >review/r.tsv
```

For memory, repeat the R loop with RSS_LOG set to a new absolute file path and one measured call. Python and R tables are headerless. Python fields are revision, process round, workload, starting RSS, peak RSS, growth, output norm and seven elapsed times in ms. R timing fields are revision, workload, mode, n, p, repetition, ms, maximum absolute error and checksum. R memory fields are revision, workload, mode, start, peak and growth. Sizes are KiB. The remote script takes the revision name with the matching python/src first on PYTHONPATH. It creates isolated local DuckDB data. Earlier revisions record unsupported formulas explicitly.

## Isolated comparisons

The [QR](qr.md), [SIMD](simd-notes.md) and [quadratic](quad.md) notes give their protocols. The disabled-diagonal variant prevents mapped decoding. The retry variant discards the completed count. The crossed variant restores the previous classifier. The untiled variant restores the former dense product. All other changes remain in place for these switches.

```sh
export QR_ENV="$XTX_ENV" PY_ONLY=1
bash review/qr.sh
bash review/qr_fit.sh
bash review/quad-build.sh
python -BS review/quadratic.py
bash review/quad-balance.sh
bash review/retry-diag-build.sh
bash review/retry-diag-run.sh
bash review/simd-ablate.sh
bash review/simd-run.sh
bash review/simd-fma.sh
python3 review/ablate.py
for v in noTiles noCross; do bash review/build.sh "$v"; done
(
    ROUND=1 bash review/run.sh main before after noTiles noCross
    ROUND=2 bash review/run.sh noCross noTiles after before main
    ROUND=3 bash review/run.sh before noTiles main after noCross
    for i in 1 2; do
        ROUND=$i bash review/run.sh noSIMD fmaOnly
        ROUND=$((i+2)) bash review/run.sh fmaOnly noSIMD
    done
    for i in 1 2 3; do ROUND=$i bash review/run.sh final; done
) >review/python.tsv
python3 review/summary.py >review/summary.tsv
PYTHONPATH="$PWD/final/python/src:$PYTHONPATH" python -S review/stress.py
PYTHONPATH="$PWD/final/python/src:$PYTHONPATH" python -S review/saturated.py
R_LIBS="$PWD/R-final" Rscript --vanilla review/layout.R
```

The first block of summary.tsv describes the exploratory python.tsv runs. Use the following Python_ms block for the interleaved comparison of main, before and final. The summary script does not pool those two experiments.
