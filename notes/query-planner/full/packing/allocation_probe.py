"""One native extension per child process, alternating the measured calls."""
import csv
import ctypes
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter_ns


def worker(build):
    import numpy as np
    import XtX
    from XtX import _core

    assert Path(_core.__file__).resolve().is_relative_to(Path(build).resolve())
    peak = ctypes.c_size_t.in_dll(ctypes.CDLL(_core.__file__), "xtx_probe_peak")
    rng = np.random.default_rng(54)
    for n, p in [(16, 1024), (257, 256), (2048, 128), (8199, 256), (32003, 64)]:
        x = np.asfortranarray(rng.standard_normal((n, p)))
        f = dict(names=[f'f{i}' for i in range(16)], codes=np.arange(n) % 16, positions=list(range(16)))
        a = dict(names=[f'x{i}' for i in range(p)], values=list(x.T))
        columns = [dict(names=[name], values=[v]) for name, v in zip(a['names'], a['values'])]
        for kind, blocks in [('matrix', [a]), ('columns', columns), ('mixed', [a, f]), ('factor', [f])]:
            d = XtX.from_blocks(blocks, n=n)
            assert d.structured
            ds = d._core_design()
            X = np.asarray(d)
            for t in ((1, 4) if n > 2048 else (1,)):
                for weighted in (0, 1):
                    w = rng.standard_normal(n) if weighted else None
                    peak.value = 0
                    out = _core.gram(ds, w, None, t, ())
                    size = peak.value
                    digest = hashlib.sha256(out.tobytes()).hexdigest()
                    np.testing.assert_allclose(out, X.T @ (w[:, None] * X if weighted else X), atol=1e-9, rtol=1e-10)
                    np.testing.assert_array_equal(out, out.T)
                    print(json.dumps([kind, n, X.shape[1], t, weighted, p, size, digest]), flush=True)
                    repeats = 32 if kind == 'factor' and t == 1 else 1
                    while input() == 'run':
                        start = perf_counter_ns()
                        for _ in range(repeats):
                            _core.gram(ds, w, None, t, ())
                        print((perf_counter_ns() - start) / repeats / 1e6, flush=True)


def start(build):
    paths = os.pathsep.join([str(Path(build, 'python/src').resolve()), os.environ["PURELIB"]])
    return subprocess.Popen([sys.executable, '-S', __file__, build], text=True,
                            env=dict(os.environ, PYTHONPATH=paths), stdin=subprocess.PIPE, stdout=subprocess.PIPE)


def compare():
    jobs = [start(build) for build in ('base', 'test')]
    def send(i, line):
        print(line, file=jobs[i].stdin, flush=True)

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(['kind', 'n', 'width', 'threads', 'weighted', 'sweep_p', 'base_bytes',
                     'candidate_bytes', 'base_ms', 'candidate_ms', 'same_bits', 'base_digest', 'candidate_digest'])
    for case in range(56):
        a, b = [json.loads(p.stdout.readline()) for p in jobs]
        assert a[:-2] == b[:-2]
        times = [[], []]
        for r in range(14):
            first = (case + r) % 2
            for i in (first, 1 - first):
                send(i, 'run')
                t = float(jobs[i].stdout.readline())
                if r >= 2:
                    times[i].append(t)
        writer.writerow([*a[:-2], a[-2], b[-2], *[round(median(ts), 7) for ts in times],
                         int(a[-1] == b[-1]), a[-1], b[-1]])
        sys.stdout.flush()
        for i in range(2):
            send(i, 'next')
    assert [p.wait() for p in jobs] == [0, 0]


if __name__ == "__main__":
    worker(sys.argv[1]) if len(sys.argv) > 1 else compare()
