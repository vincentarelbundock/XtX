"""Run from repository root on a host with GCC and OpenMP."""
from pathlib import Path
import subprocess, os, tempfile, sys
here = Path(__file__).resolve().parent
core = here.parents[3] / 'c'
# Extract the grouped-sum kernel without unrelated grouping and hashing code.
g = (core/'src/groups.c').read_text()
def extract(s, a, b): return s[s.index(a):s.index(b,s.index(a))]
g = g[:g.index('/* --------',g.index('void xtx_group_sum('))]
a = '    int T = xtx_reduce_threads(nt, k == 1 ? n : k'
b = '    double **acc = rows'
c = '    int cap = xtx_reduce_threads(nt, n, (double) n * k, len);'
d = '    int cols = xtx_reduce_threads(nt, k, (double) n * k, 0);'
axis = c+'\n'+d+'''
    int rows = cap > cols ? cap : 1;
    if (rows > 1) cols = 1;
    int T = rows * cols;
'''
policies=[g, g.replace(extract(g,a,b), c+'\n    int rows = cap, cols = 1, T = rows;\n'), g.replace(extract(g,a,b), axis)]
grid=g.replace(extract(g,a,b),d+'''
    int rows = xtx_reduce_threads(nt / cols, n, (double) n * k / cols, len);
    int T = rows * cols;
''')
grid=grid.replace('int r = rows == 1 ? 0 : t, c = cols == 1 ? 0 : t;', 'int r = t / cols, c = t % cols;')
grid=grid.replace('    xtx_sums sums;', '    xtx_len start, nr;\n    xtx_sums sums;')
grid=grid.replace('row_major ? k : 0, cols, {0}', 'row_major ? k : 0, T, xtx_chunk_start(n, rows, r, 1), nr, {0}')
grid=grid.replace('xtx_reduce_batches(n, rows,', 'xtx_reduce_batches(xtx_block_count(n, rows), 1,')
grid=grid.replace('    if (first && t > 0) xtx_zero(jobs[t].out, jobs[t].G);','')
grid=grid.replace('for (xtx_len i = start, m; i < end; i += m) {','''if (first) xtx_zero(p->out, (xtx_len)p->G * p->k);
        xtx_len stop = end < p->nr ? end : p->nr;
        for (xtx_len i = start, m; i < stop; i += m) {''')
grid=grid.replace('xtx_sums_room(&p->sums, end - i)','xtx_sums_room(&p->sums, stop - i)').replace('p->stride, i, i + m','p->stride, p->start + i, p->start + i + m')
grid=grid.replace('    memset(o, 0, sizeof(double) * (size_t) len);\n    if (!n || !k) return;', '    if (!n || !k) { xtx_zero(o,len); return; }')
policies.append(grid)
policies.append(g.replace(a,'    extern int observed[2];\n'+(here/'ordered.c').read_text()+a))
with tempfile.TemporaryDirectory(prefix='xtx-gsum-') as tmp:
    tmp=Path(tmp)
    files=[]
    for i,g in enumerate(policies):
        # All partial row accumulators must cover the full result.
        g=g.replace('xtx_zero(jobs[t].out, jobs[t].G);','xtx_zero(jobs[t].out, (xtx_len) jobs[t].k * jobs[t].G);')
        g=g.replace(b,'    extern int observed[2]; observed[0] = rows; observed[1] = cols;\n'+b)
        for name in ['xtx_codes_in_range','xtx_codes_check','xtx_group_sum']:
            g=g.replace(name,name+str(i))
        fn=tmp/f'groups{i}.c'
        fn.write_text(g)
        files.append(fn)
    subprocess.run(['gcc','-O3','-std=gnu11','-ffp-contract=off','-fopenmp','-ffunction-sections','-Wl,--gc-sections','-I',core/'include',here/'study.c',core/'src/rows.c',*files,'-lm','-o',tmp/'study'],check=True)
    env=dict(os.environ,OMP_DYNAMIC='FALSE', OMP_NUM_THREADS='4', OMP_PROC_BIND='TRUE')
    payload = None
    if sys.argv[1:] == ['fixture']:
        import numpy as np
        rng = np.random.default_rng(42)
        codes = rng.integers(1,18,40003,dtype=np.int32)
        W = rng.normal(size=(40003,2))
        payload = codes.tobytes()+W.tobytes(order='F')+W.tobytes(order='C')
    subprocess.run([tmp/'study',*sys.argv[1:]],env=env,input=payload,check=True)
