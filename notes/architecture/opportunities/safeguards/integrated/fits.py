"""Local comparison of the unchanged verification workers, from repository root."""
import os
from pathlib import Path
from subprocess import check_output
from tempfile import TemporaryDirectory

src = Path('notes/architecture/metadata')
py = 'python/.venv/bin/python'
for factors in (1, 2):
    with TemporaryDirectory() as tmp:
        reference = {}
        for arm in ('base','inline'):
            home = Path('.arch/study', arm).absolute()
            env = dict(os.environ, XTX_EXPECT=str(home), PYTHONPATH=str(home/'src/python/src'),
                       R_LIBS=str(home/'lib'), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                       OPENBLAS_DEFAULT_NUM_THREADS='1', MKL_NUM_THREADS='1')
            for mode in ('ordinary', 'prepared'):
                env['XTX_FIT_MODE'] = mode
                for lang in ('Python', 'R'):
                    if lang == 'Python':
                        cmd = [py, src/'fit_worker.py', '--n', '200000', '--factors', str(factors),
                               '--threads','1','--blas','1','--method','prepared','--reps','2']
                    else:
                        cmd = ['Rscript','--vanilla',src/'fit_worker.R','200000',str(factors),'2','1',tmp]
                    if not reference:
                        env['XTX_WRITE_FIXTURE'] = tmp
                    rows = check_output(cmd,env=env,text=True).splitlines()
                    env.pop('XTX_WRITE_FIXTURE',None)
                    assert len(rows) == 2
                    for line in rows:
                        result = line.strip().split('\t')[5:]
                        assert result == reference.setdefault((lang,mode),result)
                    print(factors,arm,mode,lang,result[0])
