import os, sys
from pathlib import Path
sys.stdout=open(os.devnull,"w")
exec(Path("q.py").read_text().split("for k in (")[0])
qdraw=draw
exec(Path("rect.py").read_text().split("for k in (")[0])
print("family,kind,n,p,t,mode,path,peak_bytes,elapsed_us,plan_us,buffers_us,run_us,assembly_us,raw_or_panel,pack_worker0_us",file=sys.stderr)
for t in (1,4):
    XtX.options(threads=t)
    for k in ("dense","mixed","factor","interaction"):
        d=draw(k,16384,128)
        axis=np.arange(d.p,dtype=np.int32)
        for a,b in ((axis[:8],axis),(axis[:32],axis[:32]),(axis[:112],axis)):
            for w in (None,rng.normal(size=d.n)):
                os.environ["PROFILE_CASE"]=f"gram,{k},{d.n},{d.p},{t},{len(a)}x{len(b)}w{int(w is not None)}"
                _core.rect(d._core_design(),a,b,w,t)
                _gram_sel(d,a,cy=b,w=w)
                _core.gram(d._core_design(),w,None,t,())
    for k in ("independent","cross","mixed","slope"):
        d=qdraw(k,65536,512)
        a=rng.normal(size=(d.p,d.p))
        V=np.asfortranarray(a+a.T)
        for m in ("rows","table","observed"):
            choose(d,m)
            os.environ["PROFILE_CASE"]=f"quad,{k},{d.n},{d.p},{t},{m}"
            quadratic_diagonal(d,V)
