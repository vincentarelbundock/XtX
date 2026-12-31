"""Run in the repo with GCC, GNU OpenMP and Python 3."""
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

here = Path(__file__).resolve().parent
src = here.parents[3] / 'c'
files = [src/'include/xtx_core.h'] + [src/'src'/f for f in ['rows.c','gsum.c','structured.c']]
for p in files:
    print(p.name, hashlib.sha256(p.read_bytes()).hexdigest(),flush=True)

with tempfile.TemporaryDirectory(prefix='xtx-merge-') as tmp:
    d = Path(tmp)
    rows = files[1].read_text()
    start = 'double every = ceil(fmax(1.0, XTX_SUM_INTERVAL * cells / fmax(1.0, work) / BLOCK)) * BLOCK;'
    assert rows.count(start) == 1
    rows = rows.replace(start, start + '''
    extern double choose(double, double, double, double);
    every = choose(every, rows, cells, work);''')
    (d/'rows.c').write_text(rows)
    subprocess.run(['gcc','-O3','-std=gnu11','-ffp-contract=off','-fopenmp','-ffunction-sections',
                    '-Wl,--gc-sections','-I',src/'include',here/'study.c',d/'rows.c',*files[2:],
                    '-lm','-o',d/'study'],check=True)
    env = dict(os.environ, OMP_DYNAMIC='FALSE', OMP_NUM_THREADS='2', OMP_PROC_BIND='TRUE')
    with (d/'results.csv').open('w') as f:
        subprocess.run([d/'study'],check=True,env=env,stdout=f)
    (here/'results.csv').write_bytes((d/'results.csv').read_bytes())
