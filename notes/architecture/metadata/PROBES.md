# Grouping diagnostics

Use a fresh archive under `.arch/study` and run [probe.py](probe.py) **before**
`make sync` and both package builds there. The script instruments the disposable
core only. Use this build for counts, never for timings. From the repository root,
set `build` to the archive and `py` to the Python interpreter with its new XtX
extension and dependencies. The R example assumes installation in `$build/lib`.

```sh
ulimit -c 0
set -eu
here=notes/architecture/metadata
python3 "$here/probe.py" "$build"
make -C "$build" sync
# Build and install both packages from the instrumented archive.
out=$(mktemp -d "$build/layout.XXXXXX")
for t in 1 4; do
    export XTX_THREADS=$t OMP_NUM_THREADS=$t OPENBLAS_NUM_THREADS=$t MKL_NUM_THREADS=$t
    XTX_PROBE_LAYOUT="$out/r$t" R_LIBS="$build/lib" \
        Rscript --vanilla "$here/support.R" 2>"$out/r$t.routes"
    XTX_PROBE_LAYOUT="$out/py$t" "$py" "$here/support.py" 2>"$out/py$t.routes"
done
```

Each successful [R](support.R) or [Python](support.py) check prints its dense
comparison on stdout. Match stderr labels to the records in call order.
Each `route:cells` pair gives the strategy and the per-worker cell count
for one result. Route 3 is mapped, 4 general and 5 striped. The last
three fields count repair candidates, exact cells and exact terms.
`XTX_PROBE_TEAMS` can independently name a file for worker observations.

## Reading the layout file

A nonempty `XTX_PROBE_LAYOUT` appends one line per `xtx_reduce_rows` call.
Run one check at a time. Counts apply to this reducer only. Formula
construction, key coding and operations routed elsewhere are outside it.

- `n` and `G` give rows and groups. `ordinary=0` identifies a prepared call.
  `status=1` means success. `workers` counts allocated worker slots and
  `block` gives tile capacity in rows.
- `partitions` counts distinct mapped memberships and `maps` counts their
  distinct decoding tables. `shared` counts memberships identical to `by`.
  `rows` counts rows entering tile loads, including replays. `decoded`
  counts rows decoded per active partition. `checked` counts additional
  grouping range checks when the partition decoder cannot supply them.
- `setup` counts live scratch bytes after routing, including the first
  worker's column descriptors. `panels` counts additional worker storage
  and decoding buffers across the team. The largest simultaneous worker
  accumulator allocation is `workers * dots * dot_bytes` bytes.
- `strip` counts the largest extra strip allocation including gathered
  rows, index and retry buffers. `exact` counts the largest single strip
  of exact cells. `peak` measures simultaneous scratch bytes using arena
  requests and releases plus temporary layout-key storage. These fields
  overlap. Excluded are output arrays, stack, allocator overhead, BLAS
  workspace and retained cache entries. `cache` gives the retained layout
  bytes separately and `hits` counts reused layouts.

For `~ x * f` the indicator and interaction share a partition. Without
replay expect `decoded=rows=n`, even with distinct contrast maps. With
`by=g`, look for `shared=1` and `checked=0`. The shuffled `by=h` has the same
group sizes but requires independent checking. Compare the accumulator
counts and peak bytes while keeping the dense result dimensions fixed.
