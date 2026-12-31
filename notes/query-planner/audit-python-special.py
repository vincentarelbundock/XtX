"""Measure wide projections, prediction covariance, repeated solves and returned registers."""
from pathlib import Path
import csv
import sys
sys.path.insert(0, str(Path(__file__).with_name("guard")))
import workloads as w
from scipy.special import expit
import numpy as np

def run(n,p,cases):
    r = np.random.default_rng(299)
    x = np.asfortranarray(r.normal(size=(n,p)))
    d = w.xt.from_array(x)
    v = r.normal(size=(p,p))
    y = r.normal(size=n)
    b,c = r.normal(size=(2,p))
    z = r.normal(size=(p,4))
    def f(case):
        with w.xt.design_fuse() as block:
            if case == 'prediction':
                ans = np.diag(d@v@d.T),
            elif case == 'logistic':
                eta = d@b
                mu = expit(eta)
                weight = mu*(1-mu)
                ans = mu,d.crossprod(weights=weight),d.T@(y-mu),np.sum(eta*y)
            else:
                g = d.T@d
                if case == 'wide':
                    ans = g[:,1],g[2,1],np.diag(g)
                if case == 'solve':
                    ans = np.linalg.solve(g,b),np.linalg.solve(g,c),np.linalg.solve(g,z)
            block.output(result=ans)
        return block['result']
    for case in cases:
        out.writerow(['py',w.build,w.threads,n,p,case,*w.measure(lambda:f(case))])
        fd.flush()

with open(w.dest,'w') as fd:
    out = csv.writer(fd)
    out.writerow('host build threads n p case ms plan_us record_us peak_mb rise_mb passes steps check'.split())
    run(73,1024,['wide'])
    run(1800,16,['prediction'])
    run(1000,512,['solve'])
    run(100003,8,['logistic'])
