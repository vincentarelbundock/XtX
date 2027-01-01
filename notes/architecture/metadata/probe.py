"""Count numerical retries inside a disposable archive. Never time this build."""
from pathlib import Path
import sys

root = Path(sys.argv[1]).resolve()
assert root.is_relative_to(Path(".arch/study").resolve()) and (root / "c/src/reduce.c").is_file()
exact = root / "c/src/exact.c"
reduce = root / "c/src/reduce.c"


def after(s, signature, body):
    start = s.index("\n{", s.index(signature)) + 2
    return s[:start] + "\n    " + body + s[start:]


s = after(exact.read_text(), "void xtx_exact_add(", "__atomic_fetch_add(&diagnostic_terms,1,__ATOMIC_RELAXED);")
s = after(s, "double xtx_exact_value(", "__atomic_fetch_add(&diagnostic_cells,1,__ATOMIC_RELAXED);")
exact.write_text("long long diagnostic_terms, diagnostic_cells;\n" + s)
s = after(reduce.read_text(), "static void repair_cells(",
          "__atomic_fetch_add(&repairs,end-start,__ATOMIC_RELAXED);")
s = after(s, "int xtx_reduce_rows(", "repairs=diagnostic_terms=diagnostic_cells=0;")
route = "int status = route_product(&p,k,base,&budget);"
assert s.count(route) == 1
s = s.replace(route,route + r'''
        if (status == XTX_ROW_OK) fprintf(stderr, "\t%d:%lld", (int)p.route[k],
                 (long long)(p.offset[k+1]-p.offset[k]));''')
signature = "    return reduce_rows(nd,d,nc,columns,nodes,ops,nr,results,out,threads,by,ordinary,0,layouts);"
assert signature in s
s = s.replace(signature, r'''    int status = reduce_rows(nd,d,nc,columns,nodes,ops,nr,results,out,threads,by,ordinary,0,layouts);
    fprintf(stderr,"\t%lld\t%lld\t%lld\n", repairs, diagnostic_cells, diagnostic_terms);
    return status;''')
reduce.write_text("#include <stdio.h>\nextern long long diagnostic_terms,diagnostic_cells;\nstatic long long repairs;\n" + s)
