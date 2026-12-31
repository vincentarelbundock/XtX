/* Research kernels. Row-major upper R, finite full rank, finite complete
   unscaled data, no pivot metadata. The harness validates dimensions. */
#include <math.h>
#include <omp.h>
#include <string.h>
#include <stddef.h>

static void move(double *a, int p, int from, int to)
{
    /* Swap adjacent columns and remove the one subdiagonal by an
       orthogonal rotation. Previously moved columns stay on the right. */
    for (int j=from; j<to; ++j) {
        for (int i=0; i<=j+1; ++i) {
            double *v = a + (size_t)i*p + j;
            double tmp=v[0]; v[0]=v[1]; v[1]=tmp;
        }
        double *x=a+(size_t)j*p, *y=x+p;
        double r=hypot(x[j],y[j]), c=x[j]/r, s=y[j]/r;
        x[j]=r; y[j]=0;
        for (int h=j+1; h<p; ++h) {
            double u=x[h], v=y[h];
            x[h]=c*u+s*v; y[h]=c*v-s*u;
        }
    }
}

/* The first k entries of each index list are active in ascending order.
   Remaining indices are -1. Summation starts after a zero leading block. */
void reduce(int p, int groups, int width, const int *cols, const double *R,
            double *out, double *work, int threads)
{
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int g=0;g<groups;g++) {
        double *a=work+(size_t)omp_get_thread_num()*p*p;
        const int *idx=cols+(size_t)g*width;
        int k=0;
        while (k<width && idx[k]>=0) ++k;
        memcpy(a,R,(size_t)p*p*sizeof(double));
        for (int j=k-1;j>=0;--j) move(a,p,idx[j],p-k+j);
        for(int j=0;j<k;j++)
            memcpy(out+((size_t)g*width+j)*width,a+(size_t)(p-k+j)*p+p-k,k*sizeof(double));
    }
}

void small(int n,int w,const int *ids,const double *R,const int *vars,
           const double **x,double *out,double *work,int threads)
{
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int i=0;i<n;i++) {
        size_t off=(size_t)ids[i]*w;
        const double *a=R+off*w;
        double *z=work+(size_t)omp_get_thread_num()*w, ss=0;
        for(int j=0;j<w && vars[off+j]>=0;j++) {
            int key=vars[off+j];
            double v=key ? x[key][i] : 1;
            for(int h=0;h<j;h++) v-=z[h]*a[h*w+j];
            z[j]=v/a[j*w+j];
            ss+=z[j]*z[j];
        }
        out[i]=ss;
    }
}

/* Compare full sparse substitution with a shared solution of the
   constant prefix. Each nonzero is an outgoing dependency. */
void sparse(int n,int p,int w,const int *ids,const int *cols,const int *vars,
            const double **x,const double *diag,const int *start,const int *to,
            const double *a,int prefix,const double *base,const double *norm,
            double *out,double *work,int threads)
{
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int i=0;i<n;i++) {
        int g=ids[i];
        double *v=work+(size_t)omp_get_thread_num()*p;
        double ss=0;
        if(prefix) {
            memcpy(v+prefix,base+(size_t)g*p+prefix,(p-prefix)*sizeof(double));
            ss=norm[g];
        } else memset(v,0,p*sizeof(double));
        size_t off=(size_t)g*w;
        for(int j=0;j<w && cols[off+j]>=0;j++) {
            int c=cols[off+j], key=vars[off+j];
            if(c>=prefix) v[c]+=key ? x[key][i] : 1;
        }
        for(int j=prefix;j<p;j++) {
            if(v[j]==0) continue;
            double z=v[j]/diag[j];
            ss+=z*z;
            for(int h=start[j];h<start[j+1];h++) v[to[h]]-=z*a[h];
        }
        out[i]=ss;
    }
}

/* Complete the row after a shared leading solve, in the reordered basis. */
void tail(int n,int s,int w,int first,const int *ids,const int *cols,const int *vars,
          const double **x,const double *base,const double *ss,const double *r,
          double *out,double *tmp,int threads)
{
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int i=0;i<n;i++) {
        int g=ids[i];
        size_t off=(size_t)g*w;
        double *v=tmp+(size_t)omp_get_thread_num()*s;
        memcpy(v,base+(size_t)g*s,s*sizeof(double));
        for(int j=0;j<w;j++) {
            int key=vars[off+j];
            if(key>0) v[cols[off+j]-first]+=x[key][i];
        }
        double norm=ss[g];
        for(int j=0;j<s;j++) {
            double z=v[j]/r[(size_t)j*s+j];
            norm+=z*z;
            for(int h=j+1;h<s;h++) v[h]-=z*r[(size_t)j*s+h];
        }
        out[i]=norm;
    }
}
