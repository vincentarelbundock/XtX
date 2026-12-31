"""Extra operation families, plan timing, BLAS controls, one process per setting."""
from launch import run, HERE, ROOT, PY
import sys

build, *suites = sys.argv[1:]
for suite in suites:
    for t in ([4] if suite == 'blas' else [1,4]):
        target = ROOT/f'{suite}-{build}-{t}.tsv'
        if target.exists():
            continue
        if suite == 'trace':
            output = run(build,[PY,HERE/'trace.py','--threads',t,'--rows',256,16385,
                                '--p',16,'--reps',2,'--layout','borrowed','owned','factor'],t)
        elif suite == 'extra':
            output = run(build,['Rscript','--vanilla',HERE/'extended.R',t,3,73191,'all'],
                         t,extra=dict(BUILD=build,BLOCK='1'))
        elif suite == 'blas':
            lines = []
            for n in [200000,5000000]:
                for f in [1,2]:
                    for j,arm in enumerate(['main',build,build,'main']):
                        data = run(arm,[PY,HERE/'fit.py','--threads',4,'--blas',1,'--n',n,'--factors',f,
                                        '--method','block' if arm=='main' else 'prepared',
                                        '--reps',5 if n==200000 else 3],4)
                        rows = data.splitlines()
                        if not lines:
                            lines.append('order\t'+rows[0])
                        lines.extend(str(j)+'\t'+row for row in rows[1:])
            output = '\n'.join(lines)+'\n'
        else:
            raise ValueError(suite)
        target.write_text(output)
