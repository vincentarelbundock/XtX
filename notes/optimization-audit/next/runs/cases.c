/* Appended to the host shims in followup/structured/bench.c by run.sh. */
static unsigned state;
static unsigned draw(void) {
    state ^= state<<13; state ^= state>>17; state ^= state<<5; return state;
}
static const char *layout[]={"random","sorted","alternating","partial","skew","pairs","false_hit","false_miss","runs16","constant"};
static void measure(const char *build, char op,int n,int L,int kind,int base,int T,int pass){
    srand(23);
    state=4431;
    int *F=malloc(n*sizeof(int)), *map=malloc(L*sizeof(int));
    int gram=op=='G'||op=='W'||op=='A';
    int q=op=='A'?8:op=='B'?16:1, width=L*q;
    double *x=(op=='X'||q>1)?data((size_t)n*q):NULL,*y=data(n);
    int cells=gram?width*width:width;
    double *out=malloc(cells*sizeof(double)), *ref=calloc(cells,sizeof(double));
    assert(F && map && ref && out);
    for(int i=0;i<L;i++) map[i]=i;
    for(int i=0;i<n;i++){
        int code=draw()%L;
        switch(kind){
            case 1: case 7: code=(long long)i*L/n; break;
            case 2: code=i%L; break;
            case 3: if ((i%BLOCK)<BLOCK/2) code=(long long)i*L/n; break;
            case 4: if (draw()%10) code=0; break;
            case 5: code=(i/2)%L; break;
            case 8: code=(i/16)%L; break;
            case 9: code=0; break;
        }
        F[i]=code+base;
    }
    int hits=0,blocks=0;
    for(int i=0;i<n;i+=BLOCK){
        int e=i+BLOCK<n?i+BLOCK:n;
        if(e-i<2) continue;
        if(kind==6){ F[i]=F[i+1]; F[e-1]=F[e-2]; }
        if(kind==7) F[i]=base+(F[i+1]-base+1)%L;
        hits+=F[i]==F[i+1] && F[e-1]==F[e-2];
        blocks++;
    }
    if(q>1) {
        for(int j=0;j<(gram?q:1);j++) for(int k=0;k<q;k++) for(int i=0;i<n;i++) {
            int f=F[i]-base;
            int index=f+k*L+(gram?width*(f+j*L):0);
            ref[index]+=x[k*n+i]*y[i]*(gram?x[j*n+i]:1.);
        }
    } else for(int i=0;i<n;i++)
        ref[(F[i]-base)*(gram?L+1:1)] += op=='G'?1.:op=='X'?x[i]*y[i]:y[i];
    sterm term;
    sctx S={n,width,1,&term};
    void *store=malloc(xtx_core_term_store(2));
    xtx_core_term_begin(&term,0,width,2,store);
    xtx_core_term_factor_map(&term,0,1,F,1-base,map,L,L);
    if(x) xtx_core_term_numeric(&term,1,x,q);
    xtx_core_term_end(&term);
    int reps=q>1?1:n<10000?60:3;
    for(int j=-1;j<3;j++){
        double start=omp_get_wtime();
        for(int rep=0;rep<reps;rep++){
            if(gram) xtx_core_struct_gram(&S,op=='G'?NULL:y,NULL,0,T,out);
            else xtx_core_struct_xty(&S,y,1,T,&out);
            xtx_release(pool);
        }
        double ms=(omp_get_wtime()-start)*1e3/reps;
        assert(!memcmp(ref,out,cells*sizeof(double)));
        if(j>=0) printf("%s,%d,%c,%d,%d,%s,%d,%d,%d,%d,%d,%.7f\n",build,pass,op,n,L,layout[kind],base,T,hits,blocks,j,ms);
    }
    free(store);free(F);free(map);free(ref);free(out);free(x);free(y);
}
int main(int argc,char **argv) {
    assert(argc==3);
    int pass=atoi(argv[2]);
    if (getenv("WIDE")) {
        int h[]={0,1,3,4,8};
        for(int l=2;l<=64;l*=32) for(int k=0;k<5;k++) for(int t=1;t<=2;t++)
            for(const char *p="AB";*p;p++)
                measure(argv[1],*p,524291,l,h[k],l==64,t,pass);
        return 0;
    }
    int sizes[]={2049,131071,1048579},levels[]={2,64,256};
    for(int r=0;r<3;r++) for(int l=0;l<3;l++)
        for(int kind=0;kind<10;kind++)
            for(const char *p="GWYX";*p;p++) for(int t=1;t<=2;t++) {
                if(r==0 && (t>1 || l>1)) continue;
                if(r==2 && l==2 && t==2) continue;
                measure(argv[1],*p,sizes[r],levels[l],kind,(kind+l+r)%2,t,pass);
            }
    return 0;
}
