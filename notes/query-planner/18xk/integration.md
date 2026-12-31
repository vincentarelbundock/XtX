# Ordinary weighted expressions in the integrated planner

The same row compiler handles ordinary arrays and designs. R can drop a one-column result. Python can request a column view. The rank belongs to the use of the register, so returning a matrix elsewhere still works. R accepts row weights as a double vector and NumPy as a double column. A plain NumPy vector multiplies columns. The planner must preserve the caller's multiplication if the result is itself requested, alignment is uncertain or evaluation declines. The host retains the original data for that purpose. No estimator-specific operation was added.

[NumPy execution](python/production.csv) checked 20 configurations. All 20 ordinary blocks used one accepted native row invocation. No host weighted product was materialized. There may still be validation scans and a private writable numeric panel. The 20,000 × 128 C-order case with one worker took 10.79 ms versus 17.52 eager. Traced peak fell from 20,443 to 292 KiB. At 100,000 × 8 F-order it took 2.42 ms versus 1.92 eager. The latter is a real cost of preparing and processing a narrow design. See [R comparisons](r/README.md) for the allocation profile and the 272 successful eager checks, including decline, warnings and rank. See the [Python checks](python/README.md) for broadcast, reshape and alias tests.

[Structured R](mixed-r.csv) and [structured Python](mixed-py.csv) compare the ordinary expanded double array, structured expression and explicit weight control at 503 and 40,000 rows with one and four workers. Data include continuous, integer, Boolean and factor interaction terms. All three matched the eager reference within tolerance. At 40,000 × 40 with four workers the mixed representation took 1.73 ms against 9.92 ms ordinary in R and 0.40 ms against 2.13 ms in Python. This is why preserving existing arithmetic matters.

## Full Newton fits and thread control

[Final R](r/final.csv) and [final Python](python/final.csv) include capture, solve, update, convergence and final response calculation. Each script shuffles the three implementations within a repetition and checks iteration counts and numerical results. There are 16 logistic or Poisson configurations in R and 20 logistic configurations in Python. Construction is excluded. The early before/after runs [R base](rfit-old.csv), [R trial](rfit-new.csv), [Python base](pyfit-old.csv) and [Python trial](pyfit-new.csv) ran sequentially on a busy machine. Eager times also changed substantially. Compare simultaneous controls within each file.

The initial R trial exposed a serious failure mode. With OpenMP BLAS launched with four threads and one XtX worker, repeatedly parallelizing small Hessian updates took 1480 ms per 20,000 × 128 logistic fit. An [isolated experiment](serial.patch) limited BLAS for each batch and restored its settings before interrupt polling. [Four](serial-4.csv) and [one](serial-1.csv) launch threads took 65 and 43 ms respectively. The final implementation applies this only to one-worker dense Hessian batches. Parallel workers and structured moment passes already manage BLAS. Applying the trial unchanged could nest the host's thread hooks. [Final four-thread launch](verified.csv) measured 49 ms at one worker and 27 ms at four workers. These are host-specific observations. The [OpenMP probe](omp.R) read four threads before and after both requests. The separate package test for pthreads OpenBLAS or Accelerate skips on this OpenMP build.

## Replay

Use installed packages built from the same sources. Set R_LIBS to the isolated library. The final timing scripts request one or four XtX workers, subject to runtime availability. The R fit driver sets OMP_NUM_THREADS after loading for the requested worker cap. Launch settings control the local BLAS.

```sh
d=notes/query-planner/18xk
export OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4
bash "$d/check.sh"
python/.venv/bin/python "$d/mixed.py"
Rscript "$d/mixed.R"
Rscript "$d/r/test.R"
taskset -c 4-7 python/.venv/bin/python "$d/python/fits.py"
OMP_NUM_THREADS=1 taskset -c 0-3 Rscript "$d/r/fits.R"
export OPENBLAS_NUM_THREADS=4
taskset -c 4-7 Rscript "$d/r/fits.R"
so=$(mktemp --suffix=.so)
cc -shared -fPIC -fopenmp "$d/omp.c" -o "$so"
taskset -c 4-7 Rscript "$d/omp.R" "$so"
```
