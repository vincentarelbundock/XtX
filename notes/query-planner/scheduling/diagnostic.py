"""Process-local instrumentation for serial host calls. Do not ship."""
from pathlib import Path
import sys
d=Path(sys.argv[1])
for core in [d/'r/src/core',d/'python/src/XtX/core']:
    h=core/'xtx_core.h'
    s=h.read_text().replace("extern xtx_len xtx_red_min_rows;", """extern int policy, chosen;
double schedule_probe(int command);
extern xtx_len xtx_red_min_rows;""")
    i=s.index("static inline int xtx_reduce_threads(")
    j=s.index("\n}",i)
    s=s[:i]+s[i:j].replace("share >= XTX_RED_MIN_ROWS", "((policy & 1) || share >= XTX_RED_MIN_ROWS)").replace("return T;", "chosen = T; return T;")+s[j:]
    h.write_text(s)
    f=core/'rows.c'
    s=f.read_text().replace("xtx_len xtx_red_min_rows = 8192;", """#include <time.h>
int policy, chosen;
static int ticks;
static double previous, gap;
static void stamp(void) {
    double t = omp_get_wtime();
    if (t-previous>gap) gap=t-previous;
    previous=t;
}
double schedule_probe(int command) {
    if (command == -2) return chosen;
    if (command == -3) { stamp(); return gap*1e3; }
    if (command == -4) return ticks;
    policy = -command-10;
    chosen=0; ticks=0; stamp(); gap=0;
    return 0;
}
xtx_len xtx_red_min_rows = 8192;""")
    # Only selection changes with modes 1/2/3. Mode 4 changes interrupts,
    # mode 8 changes partial-sum grouping. No extra visit to the data.
    i=s.index("/* Fixed row overhead")
    a=s[:i]
    b=s[i:].replace('return JAC_ROW_COST + J->d[0]', 'return ((policy & 2) ? 0 : JAC_ROW_COST) + J->d[0]')
    b=b.replace('/* Worker choice uses', '''static double jac_poll(const xtx_jrows *J) {
    return jac_scan_work(J) + ((policy & 2) ? JAC_ROW_COST : 0) - ((policy & 4) ? JAC_ROW_COST : 0);
}
/* Worker choice uses''')
    b=b.replace("double scan = jac_scan_work(J);","double scan = jac_poll(J);")
    b=b.replace("P->src ? JAC_ROW_COST : jac_scan_work(P->A)","P->src ? ((policy & 4) ? 0 : JAC_ROW_COST) : jac_poll(P->A)")
    b=b.replace("scan += jac_scan_work(P->B)","scan += jac_poll(P->B)")
    b=b.replace("budget -= JAC_ROW_COST + m","budget -= ((policy & 4) ? 0 : JAC_ROW_COST) + m")
    b=b.replace("JAC_ROW_COST + na *", "((policy & 2) ? 0 : JAC_ROW_COST) + na *")
    b=b.replace("xtx_sums_new(n, T, JAC_ROW_COST, acc, len)", "xtx_sums_new(n, T, (policy & 8) ? (double)len : JAC_ROW_COST, acc, len)")
    b=b.replace("if (xtx_check_interrupt) xtx_check_interrupt();", "if (xtx_check_interrupt) { ticks++; stamp(); xtx_check_interrupt(); }",1)
    f.write_text(a+b)
for file,line in [('r/src/init.c','if (rows != R_NilValue && asReal(rows)<0) return ScalarReal(schedule_probe((int)asReal(rows)));'),
                  ('python/src/XtX/_core.c','if (rows < -1) return PyFloat_FromDouble(schedule_probe((int)rows));')]:
    f=d/file
    s=f.read_text().replace('xtx_len old = xtx_red_min_rows;',line+'\n    xtx_len old = xtx_red_min_rows;')
    f.write_text(s)
