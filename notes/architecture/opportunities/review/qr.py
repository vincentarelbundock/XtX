"""Small controlled QR comparisons. See qr.sh for invocation."""
import ctypes as ct
import hashlib
import json
import os
import sys
import time
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
gate = ct.CDLL(os.environ["QR_GATE"]).gate
gate.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_int)]


def screen(G, R):
    g, r = np.asfortranarray(G), np.asfortranarray(R)
    h = ct.c_int()
    accept = gate(len(G), g.ctypes.data, r.ctypes.data, ct.byref(h))
    assert not accept or h.value == 0
    return accept, h.value


def crossed(*levels, intercept=False):
    # Full factorial counts, no simulated rows. No rank or shift assumptions
    # beyond an independently known full rank in this coding.
    n = int(np.prod(levels))
    dims = ([1] if intercept else []) + list(levels)
    terms = np.repeat(np.arange(len(dims)), [l-(i != 0) for i, l in enumerate(dims)])
    d = np.array(dims)[terms]
    G = np.where(terms[:, None] == terms, 0., n / np.outer(d, d))
    np.fill_diagonal(G, n / d)
    return dict(G=G, n=n)


def cases():
    for levels in [(360,), (20, 128), (20, 256), (20, 384), (20, 512),
                   (384, 20), (3, 4, 5, 256), (2, 3, 4, 5, 6, 7, 256)]:
        yield "x".join(map(str, levels)), crossed(*levels)
    yield "int_20x384", crossed(20, 384, intercept=True)
    yield "int_384x20", crossed(384, 20, intercept=True)
    yield "remote_20x256", dict(**crossed(20, 256), remote=True)
    q = crossed(20, 256)
    D = np.exp2(np.linspace(-400., 400., len(q["G"])))
    q["G"] *= np.outer(D,D)
    yield "20x256_rescaled", q
    # A wide search that must not skip genuinely hard columns, and
    # conservative refusals where a factor search would find no hard ones.
    levels = np.indices((20,256)).reshape(2,-1)
    F = np.c_[np.eye(20)[levels[0]], np.eye(256)[levels[1],1:]]
    for gap in [.0008, .0014, .00142, .003, .01]:
        W = np.zeros((len(F)+2, F.shape[1]+2))
        W[:-2,:-2] = F
        W[-2:,-2:] = [[1.,1.], [0.,gap]]
        yield f"wide_{gap}", dict(X=W)
    rng = np.random.default_rng(452)
    n = 1400
    ones = np.ones(n)
    def factor(k):
        return np.eye(k)[rng.integers(k, size=n)]
    a = factor(200)
    b = factor(11)[:, 1:]
    sparse = np.c_[a, b]
    yield "sparse", dict(X=sparse)
    yield "many_random", dict(X=np.c_[sparse, *[factor(k)[:, 1:] for k in (3,5,7,11,13,17,19)]])
    x = rng.normal(size=n)
    yield "two_plus_slope", dict(X=np.c_[sparse, x])
    yield "alias_interior", dict(X=np.c_[a, a[:, 1], b])
    yield "empty_first", dict(X=np.c_[ones*0, sparse])
    f = np.arange(n) % 100
    yield "nested", dict(X=np.c_[np.eye(100)[f], np.eye(5)[f % 5][:, 1:]])
    yield "shifted", dict(X=np.c_[ones, 2000 + x], T=np.array([[1.,-2000.],[0.,1.]]))
    for gap in [0, 0.999e-7, 1.001e-7, 1.e-5, .0014, .0015, .003]:
        yield f"near_{gap:g}", dict(X=np.c_[ones, x, x + gap*rng.normal(size=n)])
    dense = rng.normal(size=(384, 120))
    yield "dense", dict(X=dense)
    yield "dense_bad", dict(X=np.c_[dense, dense[:, 1]+.001*dense[:, 2]+1e-5*rng.normal(size=384)])
    for v in [np.nan, np.inf, 1.e-281, 1.e281]:
        yield f"gram_{v:g}", dict(G=np.diag([1., v]), n=10)


def trial(name, G=None, X=None, n=None, T=None, remote=False):
    if X is not None:
        G = X.T @ X
        n = len(X)
    G = np.asfortranarray(G)
    p = len(G)
    questions = []
    shifted = X @ T if T is not None else None
    def ask(what, W):
        questions.append(what)
        if what == "gram": return G
        if what == "shift": return T
        if what == "rows": return n
        if what == "shifted gram": return shifted.T @ shifted
        assert X is not None, (name, what)
        if what == "smallest": return np.abs(X[X != 0]).min(initial=np.inf)
        if what == "products": return X.T @ (X @ W)
        if what == "shifted products": return shifted.T @ (shifted @ W)
        if what == "norms": return _core.col_norms(X @ W)
        raise KeyError(what)

    def run():
        questions.clear()
        return _core.qr_factor(ask,p,1.e-7,remote)
    rank, pivot, R, gram, Rt = run()
    digest = hashlib.sha256()
    accept = hard = -1
    if rank >= 0:
        assert sorted(pivot) == list(range(1,p+1))
        for array in (pivot,R,gram):
            digest.update(array.tobytes())
        if Rt is not None:
            digest.update(Rt[:rank, :rank].tobytes())
        keep = pivot[:rank] - 1
        # Compare the same downstream solve on retained columns.
        H = G[np.ix_(keep,keep)]
        rhs = H @ np.cos(np.arange(rank))[:,None]
        coef = _core.qr_solve(lambda _,v: rhs-H @ v, np.ascontiguousarray(R[:rank,:rank]), rhs, None, False)
        digest.update(coef.tobytes())
        if rank == p and not remote and T is None and questions[:3] == ["gram","rows","shift"]:
            # Test the original factor, not a possibly refined one.
            accept, hard = screen(G,np.linalg.cholesky(G).T)
    verdict = [rank,questions.copy(),digest.hexdigest()]
    ms=[]
    for _ in range(3):
        start=time.perf_counter_ns()
        run()
        ms.append((time.perf_counter_ns()-start)*1e-6)
    return dict(p=p,verdict=verdict,accept=accept,hard=hard,ms=ms)


def adversarial():
    # Tiny independent tests of the *actual* split versus gate logic.
    rng=np.random.default_rng(24)
    grids={}
    def sample(label,G):
        try:
            R=np.linalg.cholesky(G).T
        except np.linalg.LinAlgError:
            return
        yes,hard=screen(G,R)
        record=grids.setdefault(label,[0,0,0])
        record[0]+=1
        record[1]+=yes
        record[2]+=int(hard!=0)
    for q in np.linspace(.00097,.0021,33):
        G=np.array([[1.,1.],[1.,1.+q*q]])
        for exp in [-450,0,450]:
            z=np.exp2([float(exp),float(-exp)])
            sample("near-pair",G*np.outer(z,z))
    for p in [4,12,32]:
        for scale in np.geomspace(.0003,1,16):
            R=np.eye(p)
            R[:-1,-1]=rng.normal(size=p-1)/np.sqrt(p)
            R[-1,-1]=scale
            z=np.exp2(rng.integers(-430,430,size=p).astype(float))
            G=(R.T @ R)*np.outer(z,z)
            sample("near-combination",G)
            idx=rng.permutation(p)
            sample("permuted",G[np.ix_(idx,idx)])
            X=rng.normal(size=(p+8,p))*z
            sample("dense-scaled",X.T @ X)
            ones=np.ones((p,p))
            sample("equicorrelated",(ones + scale**2*np.eye(p))*np.outer(z,z))
    for label,record in grids.items():
        print(label,*record,sep="\t")


if __name__=="__main__":
    if sys.argv[1]=="summarize":
        data=[json.load(open(path)) for path in sys.argv[2:]]
        print("case","p","rank","calls","screen","hard","before_ms","after_ms","speedup","round1","round2",sep="\t")
        for name,d in data[0].items():
            rows=[row[name] for row in data]
            assert all(r["verdict"]==d["verdict"] for r in rows),name
            rank,calls,_=d["verdict"]
            time1,time2,time3,time4=[np.median(r["ms"]) for r in rows]
            before=np.median(rows[0]["ms"]+rows[3]["ms"])
            after=np.median(rows[1]["ms"]+rows[2]["ms"])
            print(name,d["p"],rank,",".join(calls),d["accept"],d["hard"],f"{before:.5f}",f"{after:.5f}",
                  f"{before/after:.2f}",f"{time1/time2:.2f}",f"{time4/time3:.2f}",sep="\t")
    elif sys.argv[1]=="adversarial":
        print("case","trials","accepted","split_nonzero",sep="\t")
        adversarial()
    else:
        from XtX import _core
        assert str(Path(sys.argv[1]).resolve()) in _core.__file__
        print(json.dumps({name: trial(name,**case) for name,case in cases()}))
