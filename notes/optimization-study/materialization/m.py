import XtX,duckdb,numpy as np
from formulaic import model_matrix
def setup(n,con):
    con.execute(f"CREATE TABLE d as SELECT (i//10)::int g, (hash(i)%2000)::int h, sin(i/123.0) x, cos(i/234.0) z FROM range({n}) t(i)")
    d=model_matrix("~ 0+x+z",con.table("d"),materializer=XtX.FormulaicMaterializer)
    g,h=[XtX.design_groups(d,k) for k in ("g","h")]
    return d,g,h
def current(d,g,h,count,*,prune=False):
    # Keep the original full-width baseline when replaying with a newer XtX.
    from unittest.mock import patch
    from XtX import _remote_columns as rc
    render=rc._render_nodes
    if prune:
        return _query(d,g,h,count)
    with patch.object(rc, "_render_nodes", lambda source,nodes,*args: render(source,nodes)):
        return _query(d,g,h,count)
def _query(d,g,h,count):
    start=len(d._log)
    with XtX.design_fuse() as out:
        z=d
        for group in [g,h]*count:
            z=z-group@((group.T@z)/group.counts[:,None])
        out.output(gram=z.T@z)
    assert len(d._log)==start+1
    return out['gram'], d._log[-1]
if __name__=='__main__':
    with duckdb.connect(config={"threads":4,"memory_limit":"1GB"}) as con:
        print(current(*setup(50,con),2))
