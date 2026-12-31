# Python graph evaluation boundaries

Kata 51ks, syze and 6n7q, plus the ordinary-array trace in 5cy2. [Regression tests](../../../../python/tests/test_graph_boundaries.py) exercise both the [graph](../../../../python/src/XtX/_graph.py) and the shared planner. [Public notes](../../../../python/src/XtX/_fuse.py) describe safe usage.

## Findings and changes

* Rebinding a Python name leaves earlier node references intact. The tests rebind a Gram, update its replacement in a loop, and compare both projected and explicitly retained results against NumPy. A forced tile decline preserves the original dependencies. Unrequested deferred expressions can be skipped even if eager evaluation would warn or raise.
* Recording a stack from a list and later replacing an item originally left the plan using one node and the executor reading another. A private missing-value marker leaked into the output. Capture now preserves nested container structure when it holds graph dependencies. Matrix buffers remain borrowed. Ordinary integer selector lists and array indices are still read when the selector executes.
* Python helpers and control flow run immediately. A deferred callback belongs to its graph, and dead work can disappear. The forced retry test observed one callback invocation and one warning across two or more planning calls. This is not a guarantee of global callback order or of retaining all dependencies across separate evaluations. Compute the specific node at an explicit boundary and call any stateful helper on the returned concrete data.
* A fresh expression like x + 1 could retrieve a previously returned and edited result of x + 1. Each compute now clears the expression lookup while retaining cached node values. Referencing the original node still reads its cached value. Returning one array more than once in the same request preserves separate outputs. Values in separate requests can alias. Use an explicit copy for independent edits. Input mutation while operations are pending can mix old cached and current data.
* A computed transpose view can change shape independently of its base. Later diagonal projections previously bypassed that view even when the corresponding product was no longer a matrix. Exposing the view now disables optimized reads of that input for the rest of the block. Other inputs remain eligible. This avoids tracking writes or copying inputs.
* Mutating NumPy dispatch such as put, copyto, ufunc.at, positional output arrays and explicit overwrite flags could previously execute late, or silently disappear as unused work. Refuse such calls on deferred values. Ordinary writes through aliases external to the graph are outside this protection.
* Default traces on ordinary Grams and prediction covariance products now use the existing projected diagonal. On higher-rank fallback reduce only the diagonal axis. Preserve NumPy's vector construction behavior for diag. Unsupported options keep their host path.

The focused graph, fuse, plan and cell Gram run passed 430 tests with one skip. No changes to SQL or C scheduling were needed for these Python fixes.

## Paired costs

[Measurements](paired.csv) used two processes running the same Python and C builds except for the graph changes. One XtX and one BLAS worker. [Alternating batches](pair.py) comprise 24 repetitions of each [workload](timing.py) per build, with 24 samples per case and median microseconds. The timing run preceded final defensive checks on an unresolved operand and setflags. Tracemalloc measured Python-visible peak memory separately. The machine was shared.

| Case | Before µs | After µs |
|---|---:|---:|
| 128 × 8, explicit compute then reuse | 39.4 | 36.8 |
| 128 × 8, stack from list of nodes | 15.9 | 18.0 |
| 128 × 8, trace | 33.5 | 42.4 |
| 32,768 × 32, trace | 2,576 | 1,231 |
| 32,768 × 32, existing panel | 2,540 | 2,600 |
| 32,768 × 32, capture 120 operations | 425 | 433 |

For the larger response product, borrowing the array took 180 µs and 4 KiB peak traced allocations. An explicit copy took 1,046 µs and 8,196 KiB. The copy timing is a counterfactual. Both production builds borrow the array. These results favor keeping array references and invalidating only the graph bookkeeping that would otherwise become stale.

## Replay

Run from the repository root after rebuilding the editable extension. The [reverse patch](baseline.patch) restores the earlier graph in a temporary package copy. Adapt the Python build directory and affinity as needed.

```sh
d=notes/query-planner/boundaries/python
root=$(mktemp -d)
for tag in before after; do
    mkdir "$root/$tag"
    cp -R python/src/XtX "$root/$tag/"
    cp python/build/cp314/_core*.so "$root/$tag/XtX/"
done
patch -s -d "$root/before" -p1 < "$d/baseline.patch"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
taskset -c 8 python/.venv/bin/python "$d/pair.py" "$root"
python/.venv/bin/python -m pytest -q python/tests/test_graph*.py python/tests/test_fuse*.py python/tests/test_plans.py python/tests/test_cell_gram.py
```
