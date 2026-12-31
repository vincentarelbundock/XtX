from pathlib import Path
exec(Path("q.py").read_text().split("for k in (")[0])
for k in ("crossx","repeatx","many","nested"):
    for n in (4096,200000):
        def factor(levels):
            a=np.arange(n)%levels
            rng.shuffle(a)
            return pd.Categorical(a)
        d=pd.DataFrame(dict(x=rng.normal(size=n)))
        if k in ("crossx","repeatx"):
            d["f"]=factor(16)
            d["g"]=factor(32)
            if k=="repeatx":d["x"]=np.asarray(d.f,dtype=float)
            form="~x+f*g"
        elif k=="many":
            for j in range(16):d[f"f{j}"]=factor(32)
            form="~"+"+".join(d.columns)
        else:
            d["f"]=factor(8)
            d["g"]=factor(16)
            d["h"]=factor(32)
            form="~x+f:g+g:h"
        D=design_matrix(form,d)
        assert D.structured
        A=rng.normal(size=(D.p,D.p))
        V=np.asfortranarray(A+A.T)
        for t in (1,4):
            for sub in (False,True):run(k,D,t,V,sub)
