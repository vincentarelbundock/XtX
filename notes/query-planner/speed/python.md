# Python capture and planning · s8qy

## Adopted

* Record the numbers of each operation once in a flat list. Nodes remember their starting offset for plan inspection. Closing the scope releases the list. Visiting references in nested tuple, list and dict arguments no longer constructs a second copy of the containers. Argument validation still precedes operation sharing.
* Pass an exact ndarray as its own descriptor. The C adapter reads ndim, dtype and shape from the header each time a plan is needed. This avoids constructing shape tuples and handles changes after recording without reading values. Mutable zero-dimensional arrays are excluded from scalar expression sharing.
* Within one execution keep the metadata list through retries. Mark dropped entries immediately so the descriptor cannot prolong an array's lifetime. On a retry update newly computed entries and retain the descriptions of still-live results. A subsequent compute starts with new request flags and descriptions. A scope whose results were collected explicitly can close without calling the planner on empty outputs.

The [tests](../../../python/tests/test_graph_records.py) cover changed dimensions, an actual panel decline and retry, graph growth after a retry, nested references and mutable zero-dimensional operands. Golden operation comparisons now read the opcode at each recorded offset.

## Measurements

I compared isolated builds using the same pre-issue-38 C planner and numerical kernels. These numbers exclude the concurrent ordinary-array work and changes to C planning. The [paired driver](python_capture.py) alternates two warmed Python processes over 14 batches, one worker and one BLAS thread. [Medians](python_capture.csv) are in microseconds. Capture measures the expression between scope entry and exit. Plan starts with already prepared request flags and includes the binding and decoding. The retry row measures the initial plan alone in this column. End-to-end includes scope entry, execution, all retries and collection. Independently timed columns need not add up.

| Workload | Rows | Nodes | Capture before → after | Plan before → after | End-to-end before → after |
|---|---:|---:|---:|---:|---:|
| Score, sums, diagonal | 128 | 4 | 13.65 → 9.35 | 1.58 → 1.36 | 39.33 → 31.84 |
| Same graph | 16,384 | 4 | 13.52 → 9.27 | 1.58 → 1.35 | 181.45 → 173.03 |
| NaN forces retry | 16,384 | 4 | 13.45 → 9.13 | 1.54 → 1.33 | 158.65 → 149.69 |
| Same response repeated | 16,384 | 48 | 132.04 → 92.43 | 11.08 → 8.51 | 1,066.91 → 1,012.47 |
| Unsupported reductions | 128 | 240 | 689.05 → 477.90 | 64.30 → 51.62 | 1,575.15 → 1,330.37 |
| Unsupported reductions | 16,384 | 240 | 689.89 → 484.08 | 63.29 → 51.78 | 3,366.82 → 3,139.23 |

The separate [guard replay](python_guard.csv) includes 150 cases from [guard.sh](guard.sh) at one and four workers, including structured, mixed and failed panels. The checks on sums, NaN counts and output sizes matched throughout. This sweep preceded skipping empty-output planning on scope exit and was run sequentially while other jobs shared the machine. Even the outside controls moved. Use the paired measurements for attribution. The guard recording timer instruments Scope.add only, which differs from the paired recording timer.

## Native builder experiment

The isolated [C operation builder and CPython adapter](builder.c) append integer operation kinds, scan flags and operand IDs to a growing C buffer. Operand registration and callback references remain with the host. The [microbenchmark](time_builder.py) uses resolved binary operands and verifies identical words. Both Python variants include one bulk conversion to C. This gives the native route favorable conditions because it never converts back or inspects Python operation semantics.

[At 256 nodes](builder.csv), nested lists with flattening and transfer took 74 ns/node, direct flat extension and transfer took 44 ns/node, and the native append call took 28 ns/node. Even the 16 ns saved against the flat list is below 1% of the roughly 2 µs per node for actual recording in the long graph. Keep the flat list and existing shared planner. A second interface for native buffer ownership, growth, retry lifetimes and diagnostics would need stronger end-to-end evidence. These numbers only measure the CPython boundary.

## Replay

Use two isolated, compiled Python source trees with their extension modules in src/XtX. The paired harness checks the loaded paths. Running it on fully integrated trees will include other changes. For the native probe CPython headers and a C compiler are sufficient.

```sh
d=notes/query-planner/speed
py=python/.venv/bin/python
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 12 "$py" "$d/python_capture.py" "$BASE/python/src" "$NEW/python/src"
tmp=$(mktemp -d)
cc -O3 -fPIC -shared -I"$("$py" -c 'import sysconfig; print(sysconfig.get_path("include"))')" "$d/builder.c" -o "$tmp/builder.so"
PYTHONPATH="$tmp" taskset -c 12 "$py" -S "$d/time_builder.py"
```
