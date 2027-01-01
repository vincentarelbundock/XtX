"""Count numerical retries inside a disposable archive. Never time this build.

Set XTX_PROBE_TEAMS at runtime to append worker observations to a separate
file. The existing retry counters on stderr keep their format.
"""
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
# Log inside each callback so the records identify actual workers with
# nonempty chunks, including the serial case. No R API calls from workers.
team = r'''#include <stdio.h>
#include <stdlib.h>
#ifdef _OPENMP
#include <omp.h>
#endif
static void record_team(const char *route)
{
    int size = 1, id = 0;
#ifdef _OPENMP
    size = omp_get_num_threads();
    id = omp_get_thread_num();
#pragma omp critical(xtx_team_probe)
#endif
    {
        const char *path = getenv("XTX_PROBE_TEAMS");
        if (path && *path) {
            FILE *file = fopen(path, "a");
            if (file) {
                fprintf(file, "%s\t%d\t%d\n", route, size, id);
                fclose(file);
            }
        }
    }
}
'''
s = after(s, "static void accumulate_rows(", 'if (first && start < end) record_team("row");')
reduce.write_text(team + "extern long long diagnostic_terms,diagnostic_cells;\nstatic long long repairs;\n" + s)
gsum = root / "c/src/gsum.c"
gsum.write_text(team + after(gsum.read_text(), "static void gsum_batch(",
                            'if (first && start < end) record_team("structured");'))
