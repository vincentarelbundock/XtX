# Instrumented build only, after applying overlap.patch. Run in a fresh checkout.
from pathlib import Path
p=Path("c/src/structured.c")
s=p.read_text()
s=s.replace('    xtx_gram_sum q;\n    gram_sum_init','    double start_plan = probe_time();\n    xtx_gram_sum q;\n    gram_sum_init',1)
s=s.replace('    gram_sum_workers(&q, T, direct ? out : NULL);','''    double start_alloc = probe_time();
    gram_sum_workers(&q, T, direct ? out : NULL);
    double start_run = probe_time();''')
s=s.replace('    if (direct) {\n        double cost = 0;','''    double start_assemble = probe_time();
    if (direct) {
        double cost = 0;''')
s=s.replace('    if (squares) {\n        double cost = 0;', '''    profile[0] += start_alloc - start_plan;
    profile[1] += start_run - start_alloc;
    profile[2] += start_assemble - start_run;
    profile[3] += probe_time() - start_assemble;
    profile[4] += q.G.source != NULL;
    if (squares) {
        double cost = 0;''')
s=s.replace('if (!lo && qd > 0) {','if (!lo && qd > 0) {\n            double pack_start = probe_time();',1)
s=s.replace('            if (packed) *packed = p;', '''            if (xtx_thread_id() == 0) profile[5] += probe_time() - pack_start;
            if (packed) *packed = p;''',1)
p.write_text(s)
for filename,targets in (("structured",["void xtx_test_rect(","void xtx_core_struct_gram("]),("rows",["void xtx_rows_gram_sel(","void xtx_rows_predict("]),("contract",["int xtx_core_predict("])):
    p=Path("c/src/"+filename+".c")
    s=p.read_text()
    for target in targets:
        begin=s.index('{',s.index(target))+1
        end=s.index('\n}',begin)
        body=s[begin:end]
        if 'xtx_core_predict' in target:
            body=body.replace('    return 1;', '    probe_stop("table");\n    return 1;')
        else:
            label=target.split()[1][:-1]
            body=body.replace('        return;','        probe_stop("'+label+'");\n        return;')+'\n    probe_stop("'+label+'");'
        if 'gram_sel' in target:
            body=body.replace('    jac_reduce(n, T, len, o, selgram_rows,','    profile[4] = job.panel != NULL;\n    jac_reduce(n, T, len, o, selgram_rows,')
        s=s[:begin]+'\n    probe_start();'+body+s[end:]
    s=s.replace('#include "xtx_core.h"','#include "xtx_core.h"\n#include "probe.h"')
    assert "probe.h" in s
    p.write_text(s)
p=Path('c/include/probe.h')
p.write_text('''
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
extern double profile[6];
static double probe_time(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec*1000000. + t.tv_nsec*0.001;
}
void probe_start(void);
void probe_stop(const char *);
void *probe_alloc(size_t,size_t);
void *probe_mark(void);
void probe_release(void *);
#define xtx_mark probe_mark
#define xtx_release probe_release
#define xtx_alloc probe_alloc
''')
p=Path('c/src/structured.c')
p.write_text(p.read_text()+'''
#undef xtx_mark
#undef xtx_alloc
#undef xtx_release
double profile[6];
static size_t total_bytes, peak_bytes, marker[4096];
static void *marks[4096];
static int count_marks, tracking;
static double origin;
void probe_start(void) {
    total_bytes = peak_bytes = count_marks = 0;
    for(int i=0;i<6;i++) profile[i]=0;
    tracking=1;
    origin=probe_time();
}
void *probe_mark(void) {
    void *m = xtx_mark();
    if (tracking) {
        if(count_marks>=4096) abort();
        marker[count_marks]=total_bytes;
        marks[count_marks++]=m;
    }
    return m;
}
void probe_release(void *m) {
    if(tracking) {
        while(count_marks>0 && marks[count_marks-1]!=m) count_marks--;
        if(!count_marks) abort();
        total_bytes=marker[--count_marks];
    }
    xtx_release(m);
}
void *probe_alloc(size_t n,size_t z) {
    if(tracking) {
        total_bytes += n*z;
        if(total_bytes>peak_bytes) peak_bytes=total_bytes;
    }
    return xtx_alloc(n,z);
}
void probe_stop(const char *label) {
    tracking=0;
    const char *name=getenv("PROFILE_CASE");
    if(!name) return;
    fprintf(stderr,"%s,%s,%zu,%.3f,%.3f,%.3f,%.3f,%.3f,%.0f,%.3f\\n",name,label,peak_bytes,probe_time()-origin,
            profile[0],profile[1],profile[2],profile[3],profile[4],profile[5]);
}
''')
