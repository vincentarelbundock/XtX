"""Count numerical retries inside a disposable archive. Never time this build.

At runtime, XTX_PROBE_TEAMS and XTX_PROBE_LAYOUT optionally name separate
files for worker and layout observations. Retry logs keep their format.
Route 6 is a grouped dense score completed by whole columns, with one
G-vector per worker. column_values counts entries processed there, separate
from rows entering the tile loader. checked includes both validation paths.
"""
from pathlib import Path
import re
import sys

root = Path(sys.argv[1]).resolve()
if not root.is_relative_to(Path(".arch/study").resolve()) or not (root / "c/src/reduce.c").is_file():
    raise ValueError("Expected a disposable archive under .arch/study")
exact = root / "c/src/exact.c"
reduce = root / "c/src/reduce.c"
if "diagnostic_terms" in exact.read_text():
    raise ValueError("Use a fresh archive for each probe build")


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
        if (status == XTX_ROW_OK) {
            int columns = p.by.codes && p.route[k] == COMPLETE;
            fprintf(stderr, "\t%d:%lld", columns ? 6 : (int)p.route[k],
                    (long long)(columns ? p.by.domain : p.offset[k+1]-p.offset[k]));
        }''')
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
s = after(s, "static void accumulate_rows(", r'''if (first && start < end) {
        const row_batch *job = ctx;
        int route = job->pass->route[job->begin];
        record_team(job->limit != job->begin+1 ? "batch" :
                    route == MAPPED ? "mapped" : route == DENSE_SCORE ? "dense" : "row");
    }''')


# Track scratch lifetimes in the disposable core, including helper calls
# (key tables, sparse gathers and retries). Keep normal host hooks intact.
def once(source, anchor, replacement):
    if source.count(anchor) != 1:
        raise ValueError(f"Expected one occurrence of {anchor!r} in the archive")
    return source.replace(anchor, replacement)


def arena(source):
    # Snapshot the byte count with the actual arena mark. A successful
    # layout can keep a mark's allocations, so a simple stack is incorrect.
    source, n = re.subn(r"void \*(\w+) = xtx_mark\(\);", r"probe_mark \1 = {xtx_mark(), probe_live};", source)
    if n != source.count("xtx_mark()"):
        raise ValueError("Unknown arena mark syntax")
    return once(source, '#include "xtx_core.h"', r'''#include "xtx_core.h"
extern _Thread_local size_t probe_live;
typedef struct { void *raw; size_t live; } probe_mark;
void *probe_alloc(size_t n, size_t width);
#define xtx_alloc(n,w) probe_alloc(n,w)
#define xtx_release(m) (probe_live = (m).live, xtx_release((m).raw))
''')


metrics = r'''
typedef struct {
    int on, workers, block, partitions, maps, shared, hits;
    size_t rows, decoded, checked, setup, panels, dots, strip, exact, peak;
    size_t column_workers, column_dots, column_values;
} probe_info;
_Thread_local size_t probe_live;
static _Thread_local probe_info meter;
static void peak(size_t *dst, size_t n) { if (n > *dst) *dst = n; }
void *probe_alloc(size_t n, size_t width)
{
    void *out = (xtx_alloc)(n,width);
    if (meter.on) {
        probe_live += n*width;
        peak(&meter.peak,probe_live);
    }
    return out;
}
'''
s = once(arena(s), "static double stable_expit(", metrics + "static double stable_expit(")
s = once(s, "} row_pass;", "    probe_info *trace;\n} row_pass;")
s = once(s, "row_pass p = {", "row_pass p = {.trace=meter.on ? &meter : NULL,")
s = after(s, "static int load_rows(",
          "if (p->trace) __atomic_fetch_add(&p->trace->rows,m,__ATOMIC_RELAXED);")
s = once(s, "if (!decode_levels(q,at,m,start)) return 0;", """if (!decode_levels(q,at,m,start)) return 0;
            if (p->trace) __atomic_fetch_add(&p->trace->decoded,m,__ATOMIC_RELAXED);""")
s = once(s, "if (p->by.codes && !checked", """if (p->trace && p->by.codes && !checked)
        __atomic_fetch_add(&p->trace->checked,m,__ATOMIC_RELAXED);
    if (p->by.codes && !checked""")
if "static int grouped_score(" in s:
    # The column schedule runs before any row batches. It can still
    # decline and replay through the rows, so count both in that case.
    s = once(s, "if (!valid_groups(p->by,0,n))", """if (p->trace) p->trace->checked += n;
    if (!valid_groups(p->by,0,n))""")
    s = once(s, "} column_task;", "    probe_info *trace;\n} column_task;")
    s = once(s, "p->error_scale,out};", """p->error_scale,out,p->trace};
    if (p->trace) {
        meter.workers = T;
        meter.setup = mark.live;
        meter.dots = (probe_live-mark.live)/sizeof(xtx_dot)/T;
        peak(&meter.column_workers,T);
        peak(&meter.column_dots,meter.dots);
    }""")
    s = once(s, "column_task *job = ctx;", """column_task *job = ctx;
    if (first && at < end) record_team("column");
    if (job->trace && at < end)
        __atomic_fetch_add(&job->trace->column_values,end-at,__ATOMIC_RELAXED);""")
s = once(s, "return e->used;", "if (meter.on) meter.hits++;\n            return e->used;")
s = once(s, "xtx_len *next = panel_key(", """if (meter.on) peak(&meter.peak,probe_live+(size_t)bytes);
        xtx_len *next = panel_key(""")
s = once(s, "if (serial) T = 1;", """if (serial) T = 1;
    if (meter.on) {
        meter.workers = T;
        meter.dots = 0;
        meter.block = block;
        meter.setup = probe_live;
        for (partition *q = p.partitions; q; q = q->next) {
            meter.partitions++;
            meter.shared += xtx_same_partition(q->rows,p.by);
            for (encoding *e = q->maps; e; e = e->next) meter.maps++;
        }
    }""")
s = once(s, "for (int begin = 0; begin < nr; )", """if (meter.on) meter.panels = probe_live-meter.setup;
    for (int begin = 0; begin < nr; )""")
s = once(s, "row_batch batch = ", """if (meter.on) peak(&meter.dots,length ? length : 1);
    row_batch batch = """)
s = once(s, "xtx_release(scratch);", """if (meter.on) {
            peak(&meter.strip,probe_live-mark.live);
            if (mode == STRIP_EXACT) peak(&meter.exact,count);
        }
        xtx_release(scratch);""")
s = once(s, "    int status = reduce_rows(nd,", """    const char *path = getenv("XTX_PROBE_LAYOUT");
    meter = (probe_info){.on=path && *path};
    probe_live = 0;
    int status = reduce_rows(nd,""")
s = once(s, '    fprintf(stderr,"\\t%lld', r'''    if (meter.on) {
        FILE *f = fopen(path,"a");
        if (!f) perror(path);
        else {
            fprintf(f,"n=%td G=%d ordinary=%d status=%d workers=%d block=%d partitions=%d maps=%d "
                      "shared=%d rows=%zu decoded=%zu checked=%zu setup=%zu panels=%zu dots=%zu "
                      "dot_bytes=%zu strip=%zu exact=%zu peak=%zu cache=%zu hits=%d",
                    by.n,by.domain,ordinary,status,meter.workers,meter.block,meter.partitions,meter.maps,
                    meter.shared,meter.rows,meter.decoded,meter.checked,meter.setup,meter.panels,
                    meter.dots,sizeof(xtx_dot),meter.strip,meter.exact,meter.peak,
                    layouts ? (size_t)layouts->bytes : 0,meter.hits);
            if (meter.column_values)
                fprintf(f," column_workers=%zu column_dots=%zu column_values=%zu",
                        meter.column_workers,meter.column_dots,meter.column_values);
            fputc('\n',f);
            fclose(f);
        }
        meter.on = 0;
    }
    fprintf(stderr,"\t%lld''')
for name in ("structured", "tiles", "rows", "cells", "contract"):
    helper = root / f"c/src/{name}.c"
    helper.write_text(arena(helper.read_text()))

reduce.write_text(team + "extern long long diagnostic_terms,diagnostic_cells;\nstatic long long repairs;\n" + s)
