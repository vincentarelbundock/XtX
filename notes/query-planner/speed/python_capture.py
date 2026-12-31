"""Compare recording and scheduling in two isolated XtX package trees."""
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import csv
import os
import subprocess
import sys
import sysconfig


def worker(src):
    import numpy as np
    from XtX import _core, design_fuse, from_array
    assert Path(_core.__file__).resolve().is_relative_to(src)
    for line in sys.stdin:
        mode, n, m = line.split()
        n, m = int(n), int(m)
        x = np.arange(n * 8, dtype=np.float64).reshape((n, 8), order='F')
        d = from_array(x)
        b = np.arange(8.)
        y = np.arange(n, dtype=np.float64)
        def nodes():
            if mode == 'response':
                return [d.T @ y, d.sum(), np.diag(d.T @ d)]
            if mode == 'repeated':
                return [d.T @ y for _ in range(m)]
            if mode == 'unsupported':
                return [np.max(d @ b + i) for i in range(m)]
            if mode == 'retry':
                return [d.T @ y, d.sum(), np.diag(d.T @ d)]
            raise ValueError(mode)
        if mode == 'retry':
            y[-1] = np.nan
        with design_fuse() as block:
            results = nodes()
            state = block._state(results)
            count = len(block.nodes)
            def plan():
                block._plan(state)
            plan()
            def batch(fn):
                reps = max(4, 512 // count)
                t = perf_counter_ns()
                for _ in range(reps):
                    fn()
                return (perf_counter_ns() - t) / reps / 1000
            planning = batch(plan)
        def capture():
            samples = []
            for _ in range(max(4, 512 // count)):
                with design_fuse():
                    t = perf_counter_ns()
                    nodes()
                    samples.append((perf_counter_ns() - t) / 1000)
            return median(samples)
        def run():
            with design_fuse() as f:
                f.output(results=nodes())
        capture()
        run()
        print(count, capture(), planning, batch(run), flush=True)


if __name__ == '__main__':
    if len(sys.argv) == 2:
        worker(sys.argv[1])
    else:
        builds = [str(Path(x).resolve()) for x in sys.argv[1:]]
        assert len(builds) == 2
        jobs = [subprocess.Popen([sys.executable, '-S', __file__, src], text=True, stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, env=dict(os.environ,
                                 PYTHONPATH=src + os.pathsep + sysconfig.get_path('purelib')))
                for src in builds]
        out = csv.writer(sys.stdout, lineterminator='\n')
        out.writerow(['mode','n','nodes','record_base','record_new','plan_base','plan_new','run_base','run_new'])
        for name, m in [('response',1), ('retry',1), ('repeated',8), ('repeated',48),
                        ('unsupported',8), ('unsupported',80)]:
            for n in (128, 16384):
                runs = [[], []]
                for j in range(14):
                    for i in (j % 2, 1 - j % 2):
                        print(name, n, m, file=jobs[i].stdin, flush=True)
                        count, *vals = jobs[i].stdout.readline().split()
                        runs[i].append(tuple(map(float, vals)))
                out.writerow([name, n, count, *(round(median(v[k] for v in samples), 3)
                                               for k in range(3) for samples in runs)])
        for job in jobs:
            job.stdin.close()
            assert job.wait() == 0
