"""Run fixed manifest subsets. All output files live under .arch/study."""
import csv
import itertools
import os
import random
import sys
from launch import ROOT, HERE, PY, run
from fixtures import generate

PRIMARY = ['gram','rhs','group','joint','separate']
SHAPES = ['continuous','mixed','interaction']
LIMIT = 8 * 1024**3
HEADER = ('case split seed layout n p groups signed skew bound_bytes sha256 lang build order '
          'threads blas op rep batch ms cpu_ms peak_kib max_error design_ms prepare_ms coding_ms resolved storage')


def manifest():
    for n,p,layout in itertools.product([2048,100000,1000000], [16,128], SHAPES):
        yield 'pilot',10429,layout,n,p,128,0,0
    for i, layout in enumerate(SHAPES):
        yield 'smoke',112,layout,2048,16,15,0,0
        yield 'scale',10430,layout,65537,64,512,0,0
        for j,(n,p,g,sign,skew) in enumerate([(8193,34,7,0,1),(131071,18,4096,1,1),(25003,96,256,1,0)]):
            yield 'hold',70321+j,layout,n,p,g,sign,skew
    # Neighboring cases vary the output width, number of observations and grouping.
    for i,(n,p) in enumerate([(256,4),(16385,32),(32768,16),(8192,64),(4096,128),(2048,256),(1024,512)]):
        yield 'shape',10700+i,SHAPES[i%3],n,p,min(511,n),i%2,int(i%3==2)

    # Paired trials isolate reusable dense operands on distinct inputs.
    for i,(n,p,g) in enumerate([(65539,16,7),(65539,16,511),(98317,61,7),(98317,61,1024)]):
        yield 'focus',81002+i,'continuous',n,p,g,0,i%2

    # Fresh seeds for a variable short-wide result. No tuning on these cases.
    for seed in [73977,73978]:
        yield 'wide',seed,'continuous',1024,512,511,0,0


def cases():
    for i,(split,seed,layout,n,p,g,sign,skew) in enumerate(manifest()):
        # Allow six dense copies, response and validation blocks, and eight private tables.
        total = 512*1024**2 + 8*(n*(6*p+64) + 40*p*p + 24*p*g)
        yield (f'v1-{i:02d}',split,seed,layout,n,p,g,sign,skew,total)


def arms(split):
    if split == 'scale':
        return [(t,1) for t in (1,2,3,4,8,0)] + [(1,4),(4,4),(8,8)]
    if split in ('smoke','repeat','wide'):
        return [(4,1)]
    return [(1,1),(4,1)]


def execute(name, split, builds, repeats):
    rng = random.Random(7059)
    if split == 'repeat':
        # Recheck large changes on unchanged structured kernels and include
        # the biggest dense panel. Preserve the original IDs and seeds.
        keys = {'v1-09','v1-10','v1-11','v1-15','v1-17','v1-19','v1-27','v1-30','v1-32','v1-39'}
        selected = [row for row in cases() if row[0] in keys]
    else:
        selected = [row for row in cases() if row[1] == split]
    assert selected
    rng.shuffle(selected)
    file = ROOT/f'{name}.tsv'
    if file.exists():
        with file.open() as stream:
            done = {(z['case'],z['lang'],int(z['threads']),int(z['blas']),int(z['order']),z['build'])
                    for z in csv.DictReader(stream, delimiter='\t')}
    else:
        done = set()
    folder = ROOT/'input'
    with file.open('a') as output:
        if not output.tell():
            print(*HEADER.split(),sep='\t',file=output)
        for row in selected:
            key,_,seed,layout,n,p,g,sign,skew,total = row
            if total > LIMIT:
                print('excluded',key,total,flush=True)
                continue
            digest = generate(folder,n,p,layout,seed,g,sign,skew)
            settings = [(0,1),(4,1),(8,1)] if split=='repeat' and row[1]=='scale' else arms(split)
            tests = list(itertools.product(settings,['R','Python']))
            rng.shuffle(tests)
            for (t,blas),lang in tests:
                cmd = ['Rscript','--vanilla',HERE/'panel.R'] if lang == 'R' else [PY,HERE/'panel.py']
                ops = (['group','joint','prepared','plain','both','gram'] if split == 'focus'
                       else PRIMARY.copy())
                rng.shuffle(ops)
                if len(builds) == 4 and builds == builds[::-1]:
                    a,b = builds[:2]
                    order = builds if rng.random()<0.5 else [b,a,a,b]
                else:
                    order = builds if rng.random()<0.5 else builds[::-1]
                for j,build in enumerate(order):
                    if (key,lang,t,blas,j,build) in done:
                        continue
                    cpus = '0-7' if row[1] == 'scale' else '0,2,4,6'
                    rows = run(build, cmd+[folder,layout,n,p,t,repeats,','.join(ops)], t or 8, blas, cpus)
                    assert len(rows.splitlines()) == len(ops)*(repeats+1)
                    for sample in rows.splitlines():
                        assert len(sample.split('\t')) == 12, sample
                        print(*row,digest,lang,build,j,t,blas,sample,sep='\t',file=output)
                    output.flush()


if __name__ == '__main__':
    if sys.argv[1] == 'manifest':
        print(*HEADER.split()[:10],sep='\t')
        for row in cases():
            print(*row,sep='\t')
    else:
        assert os.environ.get('OPENBLAS_NUM_THREADS') == '1'
        name,split,builds,reps = sys.argv[1:]
        execute(name,split,builds.split(','),int(reps))
