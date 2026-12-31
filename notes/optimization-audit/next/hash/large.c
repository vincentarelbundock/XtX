#define main pressure_grid
#include "bench.c"
#undef main
#include <sys/resource.h>
int main(int argc, char**argv) {
    assert(argc==6);
    int n=atoi(argv[1]),u=atoi(argv[2]),limit=atoi(argv[3]),use_map=atoi(argv[4]);
    policy=atoi(argv[5]);
    double *x=malloc(n*sizeof(double));
    int *map=use_map?malloc(n*sizeof(int)):NULL;
    for(int i=0;i<n;i++)x[i]=i%u;
    for(int i=n-1;i>0;i--){int j=draw()%(i+1);double t=x[i];x[i]=x[j];x[j]=t;}
    const double *dc[]={x};rg_keys keys={0,1,NULL,dc};
    struct rusage start,end;
    getrusage(RUSAGE_SELF,&start);
    double ms[3];
    for(int i=0;i<3;i++){
        current=high=calls=0;
        double t=tick();
        int m=policy==5?fixed(&keys,n,limit,map):rg_hash_rows(&keys,n,limit,map);
        ms[i]=tick()-t;
        assert(m==(u>limit?-1:u));
        if(map&&m>0){
            int *ids=calloc((size_t)u,sizeof(int));
            int count=0;
            for(int j=0;j<n;j++) {
                int k=(int)x[j];
                if (!ids[k]) ids[k]=++count;
                assert(map[j]==ids[k]);
            }
            free(ids);
        }
    }
    getrusage(RUSAGE_SELF,&end);
    qsort(ms,3,sizeof(double),cmp);
    printf("%d,%d,%d,%d,%s,%.2f,%zu,%ld\n",n,u,limit,use_map,policy?"fixed":"current",ms[1],high,end.ru_maxrss-start.ru_maxrss);
}
