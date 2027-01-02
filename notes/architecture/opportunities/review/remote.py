"""Small same-machine DuckDB comparisons. Run each revision from its checkout.
Use taskset -c 6 python -S review/remote.py REVISION with that build on PYTHONPATH.
One fresh process per case. VmHWM reset before the first invocation of each
phase, followed by five timed calls without a reset. RSS includes resident pages
from setup and earlier phases. Zero delta can mean that memory was reused.
"""
import gc
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'XTX_THREADS'):
    os.environ[k] = '1'
cases = {
    'mapped': '~ x * f * g',
    'wide': '~ 0 + h:j',
    'sum_case': '~ x * (e0 + e1 + e2) * g',
    'sum_native': '~ x * C(f, contr.sum) * g',
    'dense_native': '~ x * C(f, contr.sum) * C(g, contr.helmert)',
}
header = ('build case phase n p first_ms median_ms min_ms max_ms rss_kib peak_kib rise_kib '
          'max_abs_error max_scaled_error status').split()


def rss():
    fields = dict((s.split()[0], int(s.split()[1])) for s in Path('/proc/self/status').read_text().splitlines()
                  if s.startswith(('VmRSS:', 'VmHWM:')))
    return fields['VmRSS:'], fields['VmHWM:']


def measure(fun):
    gc.collect()
    Path('/proc/self/clear_refs').write_text('5\n')
    start, _ = rss()
    t = time.perf_counter_ns()
    first = fun(0)
    cold_ms = (time.perf_counter_ns() - t)/1e6
    _, peak = rss()
    times = []
    for i in range(1, 6):
        t = time.perf_counter_ns()
        out = fun(i)
        times.append((time.perf_counter_ns() - t)/1e6)
        if i != 5:
            del out
    return first, out, (*[round(v, 4) for v in (cold_ms, statistics.median(times), min(times), max(times))],
                        start, peak, max(0, peak-start))


def run(rev, case):
    import duckdb
    import numpy as np
    import XtX
    from formulaic import model_matrix
    assert Path(XtX._core.__file__).resolve().is_relative_to(Path(__file__).resolve().parent.parent / rev)
    XtX.options(threads=1)
    formula = cases[case]
    n = 1024 if case == 'wide' else 960
    con = duckdb.connect(config={'threads': 1})
    con.execute(f"""CREATE TABLE obs AS SELECT i id, ((i*11)%31-15)/8.0 AS x,
                ((i*7)%13-6)/8.0 AS w, i%7 AS cluster,
                ['a','b','c','d'][i%4+1] f, 'G'||((i//4)%6) g,
                'H'||(i%16) h, 'J'||((i//16)%16) j,
                CASE i%4 WHEN 0 THEN 1. WHEN 3 THEN -1. ELSE 0. END AS e0,
                CASE i%4 WHEN 1 THEN 1. WHEN 3 THEN -1. ELSE 0. END AS e1,
                CASE i%4 WHEN 2 THEN 1. WHEN 3 THEN -1. ELSE 0. END AS e2
                FROM range({n}) t(i)""")
    source = con.table('obs')
    materializer = XtX.FormulaicMaterializer
    _ = model_matrix('~ x', source, materializer=materializer).p

    def build(i):
        D = model_matrix(formula, source, materializer=materializer)
        _ = D.columns
        return D

    try:
        first, D, info = measure(build)
    except NotImplementedError:
        if not case.endswith('_native') or rev == 'after':
            raise
        print(rev, case, 'build', n, *(['NA']*11), 'unsupported', sep='\t')
        return
    p = D.p
    # Formulaic, used independently of XtX, supplies the reference values.
    # All inputs, coefficients, contrasts, products and sums are dyadic with
    # ample headroom for exact double precision on these fixtures.
    frame = con.execute("SELECT * FROM obs ORDER BY id").df()
    expected = model_matrix(formula, frame)
    X = np.asarray(expected, dtype=float)
    assert D.columns == first.columns == list(expected.columns)
    if case == 'sum_case':
        target = model_matrix(cases['sum_native'], frame)
        labels = list(target.columns)
        for j, c in enumerate('abc'):
            labels = [s.replace(f'C(f, contr.sum)[S.{c}]', f'e{j}') for s in labels]
        perm = [labels.index(c) for c in D.columns]
        np.testing.assert_array_equal(X, np.asarray(target)[:, perm])
    else:
        perm = list(range(p))
    w = frame.w.to_numpy()
    scores = np.eye(7)[frame.cluster.to_numpy()].T @ (w[:, None]*X)
    B = [((np.arange(3*p).reshape(p, 3)[perm] * 5 + r*3) % 17 - 8)/16 for r in range(6)]

    def fetch(col):
        return col.to_frame(keep='id', nm=[f'c{i}' for i in range(col.k)])

    def compare(frame):
        assert np.array_equal(np.sort(frame.id.to_numpy()), np.arange(n))
        return frame.set_index('id').sort_index().to_numpy()

    def emit(name, stats, pairs):
        ae = se = 0.
        for got, ref in pairs:
            assert got.shape == ref.shape
            diff = np.abs(got-ref)
            ae = max(ae, diff.max())
            se = max(se, np.max(diff/(1+np.abs(ref))))
            np.testing.assert_array_equal(got, ref)
        print(rev, case, name, n, p, *stats, ae, se, 'ok', sep='\t', flush=True)

    emit('build', info, [])
    del first
    # Time SQL generation and full retrieval separately, also end-to-end.
    for name, fn, convert, ref in [
        ('predict_sql', lambda i:D @ B[i], lambda col:compare(fetch(col)), lambda i:X @ B[i]),
        ('predict_fetch', lambda i:fetch(D @ B[i]), compare, lambda i:X @ B[i]),
        ('group_scores', lambda i:XtX.design_statistic(D, 'sum', by='cluster', weights='w'),
         np.asarray, lambda i:scores),
        ('weighted_gram', lambda i:D.crossprod(weights='w'), np.asarray, lambda i:X.T @ (w[:, None]*X)),
        ('materialize', lambda i:fetch(XtX.column_stack([D])), compare, lambda i:X),
    ]:
        first, last, info = measure(fn)
        emit(name, info, [(convert(first), ref(0)), (convert(last), ref(5))])
        del first, last
    con.close()


if __name__ == '__main__':
    if len(sys.argv) == 3:
        run(*sys.argv[1:])
    else:
        print(*header, sep='\t', flush=True)
        for name in cases:
            subprocess.run([sys.executable, '-S', __file__, sys.argv[1], name], check=True)
