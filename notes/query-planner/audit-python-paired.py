"""Run two warm, isolated Python builds on the same cores, alternating order."""
import csv
import os
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

here = Path(__file__).parent
checks = os.environ.get("EXPR_CHECKS")
validation = os.environ.get("PANEL_VALIDATION") == "1" or bool(checks)
if len(sys.argv) > 2:
    sys.path.insert(0, str(here / 'guard'))
    import workloads as w
    w.cases.update(selected="(D.T@D)[:, 2],(D.T@D)[2,1]",
                   many_reads="D.T@e,xt.gram_diagonal(D,weights=e),D.sum(),np.sum(e*0.)",
                   derived_finite="D.T@(y-D@b),D.sum(),xt.gram_diagonal(D,weights=w)",
                   mixed_selected="(F.T@F)[:, 2],(F.T@F)[2,1]",
                   derived_nan="D.T@(bad-D@b),D.sum(),xt.gram_diagonal(D,weights=w)",
                   trace="np.trace(D.T@D)")
    from scipy.special import expit
    import numpy as np
    def logistic():
        d,b,y = env['D'],env['b'],env['y']
        with w.xt.design_fuse() as block:
            eta = d @ b
            mu = expit(eta)
            weight = mu*(1-mu)
            block.output(result=(mu,d.crossprod(weights=weight),d.T@(y-mu),np.sum(eta*y)))
        return block['result']

    shape = None
    for line in sys.stdin:
        n,p,case = line.split()
        if shape != (n,p):
            shape = n,p
            env = w.setup(int(n),int(p))
        key = "row_program" if case == "many_reads" else case
        f = logistic if case == "logistic" else w.make(key,w.cases[case],env)
        f()
        start = perf_counter_ns()
        for _ in range(3):
            f()
        print((perf_counter_ns()-start)/3e6,flush=True)
    sys.exit()

cases = 'outside unsupported partial quadratic factor_pair designs coefficients groups nan_tail derived_nan many_partial panel selected mixed_selected trace'.split()
if validation:
    cases = "derived_nan panel partial weighted_pair nan_tail derived_finite".split()
filename = "audit-panel-validation.csv" if validation else "audit-python-paired.csv"
shapes = [(100003,8),(100003,16),(30003,64)]
pairs = 10 if validation else 8
if checks == "sweep":
    cases = "panel keep derived_finite derived_nan row_program numeric integer many_reads".split()
    shapes.insert(1,(503,9))
    filename = "simplification.csv"
elif checks == "repeat":
    cases = "many_reads row_program panel".split()
    shapes = shapes[1:]
    filename = "simplification-repeat.csv"
    pairs = 24
with (here/filename).open('w') as fd:
    out = csv.writer(fd,lineterminator='\n')
    out.writerow('threads n p case pairs base_ms combined_ms median_ratio faster'.split())
    for t in ('1','4'):
        env = dict(os.environ,OMP_NUM_THREADS=t,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_WAIT_POLICY='PASSIVE')
        procs = [subprocess.Popen(['taskset','-c','4' if validation and t == '1' else '4-7',sys.executable,__file__,sys.argv[1],b,t,'unused'],
                                  stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=env) for b in ('base','combined')]
        for n,p in shapes:
            for case in (["logistic"] if p == 8 else cases):
                if case == "many_partial" and n != 30003:
                    continue
                a,b = [],[]
                for i in range(pairs):
                    for j in ((0,1) if i%2==0 else (1,0)):
                        pr = procs[j]
                        print(n,p,case,file=pr.stdin,flush=True)
                        (a,b)[j].append(float(pr.stdout.readline()))
                ratios = [y/x for x,y in zip(a,b)]
                out.writerow([t,n,p,case,len(a),round(median(a),5),round(median(b),5),
                              round(median(ratios),4),sum(r<1 for r in ratios)])
                fd.flush()
        for pr in procs:
            pr.stdin.close()
            assert pr.wait()==0
