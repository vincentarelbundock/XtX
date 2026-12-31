# Paired Gram selections in NumPy · rh9a

The recorder accepts integer arrays and lists, 1-D Boolean masks, slices, signed positions and NumPy index tuples. NumPy applies each key to two broadcast coordinate views. This preserves broadcasting, shape, order and repeated entries without allocating either coordinate grid. The execution helper sorts distinct symmetric pairs, calls the shared kernel once and gathers the results. A full Gram requested by another reader still supplies its selections.

Dense arrays pass signed element strides to C. Structured products use the existing moment computation with a sparse output destination. The first mixed prototype used generic row enumeration, which took about 18 ms on a 500,000-row treatment interaction where a full Gram took 1.6 ms. Sharing moment assembly removed most of this penalty. Single full axes retain the design vector kernels. Multiple structured axes join pair gathering when the expanded coordinates fit the existing block budget. Larger axis requests keep the rectangular kernel. Pair lists and gathered results require memory proportional to the number of selected entries, including repeats. Very large advanced indexing outputs can have appreciable scratch costs.

## Smoke benchmark

Run `OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE python/.venv/bin/python notes/query-planner/paired-python.py`. The [results](paired-python.csv) give five-run medians on one and four XtX workers. Recording covers selection after the Gram node exists. Planning is a separate dry run. Compute includes planning, execution and collection. Traced memory excludes native scratch and the input. The control explicitly collects the full Gram and then indexes it, so its Python peak includes the graph output copy.

| Input | Workers | Paired vs full, ms | Traced peak vs full, MiB |
|---|---:|---:|---:|
| Dense 128 × 2048 | 1 | 0.48 vs 38.06 | 0.20 vs 64.00 |
| Dense 128 × 2048 | 4 | 0.45 vs 29.56 | 0.20 vs 64.00 |
| Mixed 12003 × 256 | 1 | 0.11 vs 0.07 | 0.03 vs 0.51 |
| Mixed 100003 × 1024 | 1 | 0.48 vs 0.47 | 0.10 vs 8.01 |
| Mixed 100003 × 1024 | 4 | 0.33 vs 0.33 | 0.10 vs 8.01 |

For the wide mixed case, three full columns cost 0.57 vs 0.48 ms on one worker and 0.32 vs 0.28 ms on four. A 40 × 40 Cartesian broadcast was close to parity. Long Python lists incur extra recording and conversion work. In the dense case two 2048-element lists took 476 µs to record against 15 µs for arrays. The dry plan took about 8 µs in both. No machine-specific cutoff is used.

[Focused tests](../../python/tests/test_graph_indexing.py) cover paired and Cartesian indexing, masks, mutable input indices, repeated and overlapping requests, full output ownership, invalid selectors, layout and native bounds.
