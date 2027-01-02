"""Compare matched fits on main and an architecture build, one process per arm."""
import sys
from launch import run, HERE, PY, ROOT

build, mode = sys.argv[1:]
dest = ROOT/f'fits-{build}-{mode}.tsv'
with dest.open('x') as table:
    for n in ([10000] if mode == 'smoke' else [200000, 5000000]):
        for threads in ([4] if mode == 'smoke' else [4, 1]):
            for factors in [1, 2]:
                for j, arm in enumerate(['main',build] if mode == 'smoke' else ['main',build,build,'main']):
                    reps = 1 if mode == 'smoke' else 5 if n < 500000 else 3
                    args = [PY, HERE/'fit.py', '--n', n, '--factors', factors,
                            '--method', 'block' if arm == 'main' else 'prepared',
                            '--threads', threads, '--seed', 2027, '--reps', reps]
                    lines = run(arm, args, threads, threads).splitlines()
                    assert len(lines) == reps+2
                    if not table.tell():
                        print('order', lines[0], sep='\t', file=table)
                    for line in lines[1:]:
                        print(j, line, sep='\t', file=table, flush=True)
