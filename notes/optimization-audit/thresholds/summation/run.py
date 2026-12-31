"""Run from the repository root with Python 3, GCC and a pinned CPU."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile

here = Path(__file__).resolve().parent
root = here.parents[3]
src = root / 'c'
targets = ['off', 'block', '16', '64', '128', '512', 'sqrt', 'counter']
with tempfile.TemporaryDirectory(prefix='qsum-') as tmp:
    d = Path(tmp)
    sources = [src/'include/xtx_core.h', src/'src/groups.c', src/'src/rows.c']
    for path in sources:
        print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())
    opts = ['gcc','-O3','-std=gnu11','-ffp-contract=off','-fopenmp','-ffunction-sections',
            '-Wl,--gc-sections','-I',str(d)]
    originals = [p.read_text() for p in sources]
    for target in targets:
        h, groups, rows = originals
        assert '#define XTX_SUM_INTERVAL 128' in h
        if target in ('block','16','64','128','512'):
            interval = 0 if target == 'block' else int(target)
            h = h.replace('#define XTX_SUM_INTERVAL 128', f'#define XTX_SUM_INTERVAL {interval}')
        elif target == 'counter':
            groups = groups.replace('if (every) xtx_zero(total, cells);',
                                    'if (every) xtx_zero(total, cells); xtx_len left = every;')
            groups = groups.replace('if (every && (q - start[g] + 1) % every == 0)',
                                    'if (every && !--left) { left = every;')
            groups = groups.replace('total[c] += xx[e0 + c]; xx[e0 + c] = 0.0; }',
                                    'total[c] += xx[e0 + c]; xx[e0 + c] = 0.0; } }')
            assert '!--left' in groups
        elif target == 'off':
            assert 'if (!(cells > 0) || !(every < (double) rows)) return;' in rows
            assert 'if (!w || start[g + 1] - start[g] <= every) every = 0;' in groups
            rows = rows.replace('if (!(cells > 0) || !(every < (double) rows)) return;', 'return;')
            groups = groups.replace('if (!w || start[g + 1] - start[g] <= every) every = 0;', 'every = 0;')
            assert '!(every < (double) rows)' not in rows and 'every = 0;' in groups
        else:
            rows = rows.replace('XTX_SUM_INTERVAL * cells / fmax(1.0, work)',
                                'sqrt((double) rows * cells / fmax(1.0, work))')
            groups = groups.replace('XTX_SUM_INTERVAL * cells',
                                   '(xtx_len) ceil(sqrt((double) (start[g + 1] - start[g]) * cells))')
            assert 'XTX_SUM_INTERVAL' not in rows + groups
        for name, data in [('xtx_core.h',h), ('groups.c',groups), ('rows.c',rows)]:
            (d/name).write_text(data)
        subprocess.run(opts + ['-shared','-fPIC','-fvisibility=hidden','-Wl,-z,defs',
                               'groups.c','rows.c',here/'kernels.c','-lm','-o', target+'.so'],cwd=d,check=True)
    subprocess.run(opts + [here/'study.c','-ldl','-lm','-o','study'],cwd=d,check=True)
    subprocess.run(['./study',*targets],cwd=d,check=True)
    shutil.copyfile(d/'results.csv',here/'results.csv')
