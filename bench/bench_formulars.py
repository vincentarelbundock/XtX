"""Time conversion of an already fitted formulars model. Requires the optional XtX backend."""

from statistics import median
from time import perf_counter_ns

import formulars
import numpy as np
import polars as pl


def measure(source, data):
    model = formulars.parse(source).fit(data)[0]
    elapsed = []
    for _ in range(18):
        start = perf_counter_ns()
        design = model.design(backend="xtx")
        elapsed.append((perf_counter_ns() - start) / 1e6)
        del design

    # Distinct code and numeric buffers, including borrowed data. Excludes
    # the row index, mappings, metadata, and temporary allocations.
    design = model.design(backend="xtx")
    buffers = {}
    for term in design._structure.terms:
        for component in term.components:
            a = component.codes if component.kind == "f" else component.values
            buffers[a.ctypes.data] = a.nbytes
    print(f"{len(data):>8} {source:<16} {design.n:>8} {median(elapsed[3:]):>10.3f} {sum(buffers.values())/1e6:>10.3f}")


if __name__ == "__main__":
    print("    rows formula              kept  median_ms  buffer_MB")
    for n in (10_000, 1_000_000):
        rng = np.random.default_rng(12)
        df = pl.DataFrame({k: rng.normal(size=n) for k in "xyz"} | {"g": rng.integers(0, 100, n)})
        for formula in ("x+y+z", "x*C(g)", "(x+y+z)*C(g)"):
            measure(formula, df)
        measure("(x+y+z)*C(g)", df.with_columns(x=pl.when(pl.int_range(pl.len()) % 10 != 0).then(pl.col("x"))))
