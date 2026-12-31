import csv, random, sys
from statistics import median
from time import perf_counter_ns

import numpy as np
import pandas as pd
import XtX
from XtX import _core
from XtX._algebra import _gram_sel
from _frames import design_matrix

rng = np.random.default_rng(419)
shuffle = random.Random(12)
table = csv.writer(sys.stdout, lineterminator="\n")
table.writerow("kind n p t weighted shape na nb rect_us rows_us full_us".split())


def make(kind, n):
    if kind == "interaction":
        df = pd.DataFrame(dict(x=rng.normal(size=n), f=pd.Categorical(rng.integers(8,size=n)),
                               g=pd.Categorical(rng.integers(8,size=n))))
        return design_matrix("~x*f*g", df)
    k = dict(dense=128, mixed=16, factor=0)[kind]
    blocks = []
    if k:
        blocks.append(dict(names=[f"x{i}" for i in range(k)], values=list(rng.normal(size=(k,n)))))
    if k < 128:
        m = 128 - k
        blocks.append(dict(names=[f"f{i}" for i in range(m)],codes=rng.integers(m,size=n),positions=list(range(m))))
    return XtX.from_blocks(blocks,n=n)


shapes = (("point",1,1), ("strip",7,128), ("strip",8,128),
          ("strip",9,128), ("transpose",128,9), ("square",32,32),
          ("square",64,64), ("duplicates",73,59))
if sys.argv[1] == "broad":
    sys.argv.pop(1)
    shapes = (("contiguous",7,128), ("contiguous",8,128), ("contiguous",9,128),
              ("contiguous",128,7), ("contiguous",128,8), ("contiguous",128,9),
              ("contiguous",112,128), ("square",120,120), ("contiguous",128,128))

for n in map(int,sys.argv[1:]):
    for kind in ("mixed", "factor", "interaction", "dense"):
        x = make(kind,n)
        assert x.structured and x.p == 128
        X = np.asarray(x)
        native = x._core_design()
        allcols = np.arange(x.p,dtype=np.int32)
        for w in (None, rng.normal(size=n)):
            ref = X.T @ (X if w is None else w[:,None]*X)
            for t in (1,4):
                XtX.options(threads=t)
                for shape,na,nb in shapes:
                    def pick(k):
                        if shape == "contiguous":
                            return allcols[:k]
                        if shape == "duplicates":
                            return rng.integers(x.p,size=k,dtype=np.int32)
                        return allcols if k==x.p else rng.permutation(allcols)[:k]
                    a,b = pick(na),pick(nb)
                    ix = np.ix_(a,b)
                    methods = [lambda: _core.rect(native,a,b,w,t),
                               lambda: _gram_sel(x,a,cy=b,w=w),
                               lambda: _core.gram(native,w,None,t,())[ix]]
                    for f in methods:
                        np.testing.assert_allclose(f(),ref[ix],rtol=1e-10,atol=1e-9)
                    times = [[] for f in methods]
                    order = list(range(len(methods)))
                    for rep in range(5):
                        shuffle.shuffle(order)
                        for i in order:
                            start = perf_counter_ns()
                            methods[i]()
                            times[i].append(perf_counter_ns()-start)
                    table.writerow([kind,n,x.p,t,int(w is not None),shape,na,nb]+
                                   [round(median(vals)/1000,2) for vals in times])
                    sys.stdout.flush()
