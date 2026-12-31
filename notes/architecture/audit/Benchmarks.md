# Running the current architecture benchmarks

Run one build at a time from the repository root on Linux. Installations
default to `.arch/lib` and `python/.venv/bin/python`. Set `R_LIBS` and
`PYTHON` to select other installations. `REVISION` only labels the output.
Check the package paths printed by the workers.

```sh
ulimit -c 0
bash notes/architecture/bench.sh --smoke
R_LIBS="$MAIN_LIB" PYTHON="$MAIN_PYTHON" REVISION=main METHODS="dispatch block" \
    bash notes/architecture/bench.sh --smoke
```

Use `METHODS="dispatch block prepared native"` to include the R tile
callback. The Python workers run the first three methods. Use one method
and one output per process to isolate peak memory. `SKIP_SLOW=1` skips full
ordinary dense steps in Python on either build.

For the main installation, use `PREPARED=0` with `weighted.sh` and
`--reference` with `dense-fit.py` or `fit.R`. Only the R reference run needs
the original XtX.fit objective file. For the R trace and `--time` comparisons,
run the reference first and pass the same fresh `XTX_TRACE` path to both
processes for each case. The standalone `--dense` comparison needs no trace.
The separate preparation and output selection diagnostics require a build
with `design_compile` and `design_prepare`.

## Historical results

The original [results](../RESULTS.md) and tables retain their original
definitions. Use the scripts and builds from the corresponding experiments
when investigating those numbers.

- At `e008f943`, Python's native arm timed a private bound tile call and
  `profile.py` substituted an instruction directly. That tile interface
  is gone. Today's Python profile times complete prepared calls using
  reciprocal and expit formulas on moderate predictors.
- The R preparation breakdown for `d927ddf4` used private closure
  instrumentation recorded in `9c89233d`. Today's `preparation.R` measures
  total public preparation time and its garbage collection component.
- The binding experiment at `1ec333f5` separated input ownership from
  function binding. Current binding and selection scripts compile the
  function first, then bind data. Their `compile_ms` column measures
  different work from the old ownership or snapshot column.
