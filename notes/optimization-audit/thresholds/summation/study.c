#include <assert.h>
#include <dlfcn.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>

/* The generated sums are exact in binary128. All broad-range weights are
   dyadic numbers with at most 32 significant bits and 16 exponent steps. */
typedef __float128 wide;
_Static_assert(__FLT128_MANT_DIG__ >= 113, "binary128 required");
typedef struct {
    char *name;
    void (*prepare)(const int *, const int *, int, int, int);
    void (*compute)(int, int, int, const int *, const double *, double *);
    void (*check_index)(int);
} variant;
enum { REPS = 8, MAX = 16 };
static double seconds(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}
static uint32_t state = 41;
static uint32_t draw(void)
{
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}
static int compare(const void *a, const void *b)
{
    double d = *(const double *)a - *(const double *)b;
    return (d > 0) - (d < 0);
}
static wide mag(wide x) { return x < 0 ? -x : x; }
static const char *patterns[] = {"decimal","positive","signed","cancel","late_pair"};
static void test(FILE *f, variant *v, int nv, int n, int ga, int gb, const char *shape)
{
    int cells = ga*gb;
    int *codes = malloc(n*sizeof(int)), *a = malloc(n*sizeof(int)), *b = malloc(n*sizeof(int));
    int *cnt = calloc(cells,sizeof(int)), *ord = calloc(cells,sizeof(int));
    double *w = malloc(n*sizeof(double)), *out = malloc(cells*sizeof(double));
    double *baseline = malloc(cells*sizeof(double));
    wide *ref = calloc(cells,sizeof(wide)), *mass = calloc(cells,sizeof(wide));
    for (int i = 0; i < n; i++) {
        int c = i % cells;
        if (shape[0] == 's' && i >= cells && draw() % 10 != 0) c = 0;
        if (shape[0] == 'c') c = (int)((int64_t)i*cells/n);
        codes[i] = 1+c;
        cnt[c]++;
    }
    if (shape[0] != 'c') for (int i = 1; i < n; i++) {
        int j = draw() % (i+1), t = codes[i];
        codes[i] = codes[j]; codes[j] = t;
    }
    for (int i = 0; i < n; i++) {
        a[i] = 1 + (codes[i]-1)/gb;
        b[i] = 1 + (codes[i]-1)%gb;
    }
    for (int j = 0; j < nv; j++) v[j].prepare(a,b,n,ga,gb);
    for (int pat = 0; pat < 5; pat++) {
        for (int c = 0; c < cells; c++) { ord[c] = 0; ref[c] = mass[c] = 0; }
        for (int i = 0; i < n; i++) {
            int c = codes[i]-1, k = ord[c]++, last = cnt[c]-1;
            double x = 0.1;
            if (pat == 1) x = ldexp(1.0 + (draw() >> 1)*0x1p-31, (int)(i%17)-8);
            if (pat == 2) {
                uint64_t hi = (uint64_t)draw() << 20;
                x = (hi + (draw() >> 12)) * 0x1p-52 - 0.5;
            }
            if (pat == 3) x = !last ? 1 : !k ? 0x1p54 : k == last ? -0x1p54 : 1;
            if (pat == 4) x = !last ? 1 : k == last-1 ? 0x1p54 : k == last ? -0x1p54 : 1;
            w[i] = x; ref[c] += (wide)x; mass[c] += mag((wide)x);
        }
        for (int cross = 0; cross <= 1; cross++) {
            double times[MAX][REPS];
            if (pat == 1) for (int rep = -1; rep < REPS; rep++) {
                for (int si = 0; si < nv; si++) {
                    int t = (si + rep + 1) % nv;
                    double st = seconds();
                    v[t].compute(cross,n,cells,codes,w,out);
                    double elapsed = seconds()-st;
                    if (rep >= 0) times[t][rep] = elapsed*1e3;
                }
            }
            for (int t = 0; t < nv; t++) {
                v[t].compute(cross,n,cells,codes,w,out);
                if (cross) v[t].check_index(cells);
                if (!strcmp(v[t].name,"128")) memcpy(baseline,out,cells*sizeof(double));
                if (!strcmp(v[t].name,"counter")) assert(!memcmp(baseline,out,cells*sizeof(double)));
                wide err = 0, scaled = 0, rel = 0;
                int bad = 0, lost = 0;
                for (int c = 0; c < cells; c++) {
                    assert(isfinite(out[c]));
                    wide e = mag((wide)out[c] - ref[c]);
                    if (e > err) err = e;
                    if (mass[c] && e/mass[c] > scaled) scaled = e/mass[c];
                    if (ref[c] && e/mag(ref[c]) > rel) rel = e/mag(ref[c]);
                    if (out[c] != (double)ref[c]) bad++;
                    if (ref[c] && !out[c]) lost++;
                }
                fprintf(f,"%s,%s,%d,%d,%d,%s,%s,%.12g,%.12g,%.12g,%d,%d,",
                        cross ? "crosstab" : "group",shape,n,ga,gb,patterns[pat],v[t].name,
                        (double)err,(double)(scaled / DBL_EPSILON),(double)rel,bad,lost);
                if (pat == 1) {
                    qsort(times[t],REPS,sizeof(double),compare);
                    fprintf(f,"%.6f", 0.5*(times[t][REPS/2-1]+times[t][REPS/2]));
                }
                fputc('\n',f);
            }
        }
    }
    free(codes);free(a);free(b);free(cnt);free(ord);free(w);free(out);free(baseline);free(ref);free(mass);
    fflush(f);
}
int main(int argc, char **argv)
{
    variant v[MAX]; int nv = argc-1;
    assert(nv > 0 && nv <= MAX);
    for (int i = 0; i < nv; i++) {
        char name[80];
        snprintf(name,sizeof name,"./%s.so",argv[i+1]);
        void *lib = dlopen(name,RTLD_NOW | RTLD_LOCAL);
        assert(lib);
        v[i] = (variant){argv[i+1],dlsym(lib,"prepare"),dlsym(lib,"compute"),dlsym(lib,"check_index")};
        assert(v[i].prepare && v[i].compute && v[i].check_index);
    }
    FILE *f = fopen("results.csv","w");
    assert(f);
    fprintf(f,"kernel,shape,n,outer,inner,weights,policy,max_abs,max_scaled_eps,max_rel,misrounded,lost,median_ms\n");
    test(f,v,nv,5000000,1,1,"balanced");
    test(f,v,nv,1048576,1,19,"balanced");
    test(f,v,nv,1048576,1,257,"balanced");
    test(f,v,nv,1048576,1,257,"clustered");
    test(f,v,nv,1048576,1,257,"skew");
    test(f,v,nv,1048576,8,1024,"balanced");
    test(f,v,nv,1048577,8,1024,"balanced");
    test(f,v,nv,1048576,8,1024,"skew");
    test(f,v,nv,1048576,512,32,"balanced");
    test(f,v,nv,1048576,1,65536,"balanced");
    fclose(f);
}
