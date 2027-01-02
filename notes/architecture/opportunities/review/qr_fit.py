"""Tiny whole-fit probe. Build the compact design, factor it and solve."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np


def designs():
    for a,b,kind in [(20,256,'plain'),(20,384,'plain'),(384,20,'plain'),(384,20,'int'),
                     (20,256,'hard'),(20,256,'easy'),(20,256,'alias'),(20,256,'shift')]:
        f,g = np.indices((a,b)).reshape(2,-1)
        n = len(f)
        def block(label,key,k,drop):
            return dict(names=[label+str(i) for i in range(drop,k)], codes=key,
                        positions=list(range(drop,k)))
        parts=[block("f",f,a,int(kind in ("int","shift"))),block("g",g,b,1)]
        if kind in ("int","shift"):
            parts.insert(0,dict(names=["one"]))
        if kind in ("hard","easy","alias"):
            # Two orthogonal product contrasts with zero group means.
            x = (1.-2*(f%2))*(1.-2*(g%2))
            z = (1.-2*(f%2))*(1.-2*((g//2)%2))
            delta = dict(hard=2.**-10, easy=2.**-8, alias=0.)[kind]
            parts.extend([dict(names=["x"], values=[x]),dict(names=["near"],values=[x+delta*z])])
        if kind=="shift":
            parts.append(dict(names=["year"],values=[2000.+(1.-2*(f%2))*(1.-2*(g%2))]))
        y = (f*11 + g*7 + f*g) % 17 - 8.
        yield f"{kind}_{a}x{b}", parts, y


def fit(parts,y):
    D = XtX.from_blocks(parts,n=len(y))
    q = XtX.qr(D)
    return D, q, q.coef(y)


def trial(parts,y):
    D,q,b = fit(parts,y)
    rank = q.rank
    pivot = q.pivot
    gram = D.crossprod()
    d = hashlib.sha256()
    for m in (gram,pivot,q.R(),b):
        d.update(m.tobytes())
    beta = np.nan_to_num(b)
    X = np.asarray(D)
    r = y-X@beta
    scale = np.linalg.norm(X)*np.linalg.norm(y)
    err = float(np.max(np.abs(X.T @ r))/scale)
    assert err < 1e-10 and np.count_nonzero(np.isfinite(b)) == rank
    ms = []
    for _ in range(3):
        start=time.perf_counter_ns()
        fit(parts,y)
        ms.append((time.perf_counter_ns()-start)/1.e6)
    return dict(n=D.n,p=D.p,rank=rank,err=err,digest=d.hexdigest(),ms=ms)


if __name__=="__main__":
    if sys.argv[1]=="summarize":
        data=[json.load(open(path)) for path in sys.argv[2:]]
        print("case","n","p","rank","bits_equal","err_before","err_after","before_ms","after_ms","speedup","round1","round2",sep="\t")
        for name,d in data[0].items():
            rows=[row[name] for row in data]
            equal=all(row["digest"]==d["digest"] for row in rows)
            assert all(r["rank"]==d["rank"] for r in rows)
            time1,time2,time3,time4=[np.median(r["ms"]) for r in rows]
            before=np.median(rows[0]["ms"]+rows[3]["ms"])
            after=np.median(rows[1]["ms"]+rows[2]["ms"])
            print(name,d["n"],d["p"],d["rank"],equal,f'{d["err"]:.3g}',f'{rows[1]["err"]:.3g}',
                  f"{before:.4f}",f"{after:.4f}",f"{before/after:.2f}",f"{time1/time2:.2f}",f"{time4/time3:.2f}",sep="\t")
    else:
        import XtX
        assert str(Path(sys.argv[1]).resolve()) in XtX._core.__file__
        XtX.options(threads=1)
        print(json.dumps({name: trial(parts,y) for name,parts,y in designs()}))
