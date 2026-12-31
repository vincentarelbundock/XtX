# Shared Gram coordinate planning

**Implemented.** Both hosts resolve native selectors and cached axes before calling the same C routine. It uses [the radix sorter in keys.c](../../c/src/keys.c) to produce the sorted, strictly increasing (left, right) pairs required by [xtx_core_struct_pairs](../../c/src/structured.c). The same coordinates work for the dense and sparse row kernels.

## End-to-end follow-up

Two isolated builds differed only by the coordinate change relative to c882c760. The [32 comparisons](coordinates-end.csv) include graph capture, execution and retrieval with one BLAS thread, one or four XtX workers, and passive OpenMP waiting. Each timing is the median of 16 calls per build. Separate processes alternated which build ran first in each pair. Each result matched the full Gram indexed in its host. The isolated Python indexing suite passed 16 tests and the R pair suite passed 50 checks.

At 100,000 scattered positions with one worker, R medians fell from 18 to 11.5 ms on a dense matrix and 17.5 to 10 ms on the mixed design. Python medians fell from 6.69 to 6.42 ms and 4.75 to 4.17 ms, respectively. Requests for a single entry repeated 100,000 times were less consistent. Python on the mixed design with four workers went from 2.47 to 2.72 ms. The largest increase on small requests in R was 1 ms, the timer resolution. Concurrent work affected timings. Treat these as directional comparisons. Sampled peak RSS above the baseline was lower in all 32 cases.

To repeat the workload, use seed 132 in each host. Generate a 64 × 1,024 column-major standard normal matrix and a design with 10,003 observations from the formula `~x*f`, with a standard normal x and a categorical f cycling through 350 levels. In each worker and design combination draw 3,072 and 100,000 row and column indices independently with replacement. Replace the first third with the last third with row and column exchanged. Repeat with every index selecting the second row and first column. Record `design_fuse({crossprod(d)[ij]})` in R and `f.compute((d.T @ d)[i, j])` inside a fresh Python design_fuse block. Use [the RSS sampler](guard/rss.c) on a separate warm call. The sampler includes native scratch but can miss short peaks.

## Where the languages agree

Once each host has resolved the selectors and removed entries covered by previously computed columns, a paired request has two validated arrays of equal length. For each coordinate, put the smaller index in the upper 32 bits of an unsigned 64-bit key and the larger index in the lower 32 bits. Sort the keys while carrying their original positions. Write a new pair at each run boundary and store each pair's slot in original request order. This avoids double rounding for wide R designs and does not depend on the matrix width. The structured, numeric and sparse kernels can all consume the same plan.

[R's xtx_gram_pairs](../../r/src/kernels.c) and [Python's do_gram_pairs](../../python/src/XtX/_core.c) give the sorter two private, validated arrays of zero-based positions. Packing these into keys frees both arrays for use as the two permutations. The unique prefix overwrites only consumed positions. Two key arrays, the selector arrays and the map cost 28 bytes per request during sorting. The two key arrays are released before allocating a double per unique entry and computing the numeric results. Host-owned output and caller temporaries are additional. The structured kernel still validates order for direct callers.

## Where they differ

- [R](../../r/R/graph_plan.R) resolves names, linear column-major positions, index matrices, missing axes, dimension names and dropping. A lone disjoint rectangle can use its own kernel.
- [NumPy](../../python/src/XtX/_plan.py) applies keys to broadcast views at execution time, including masks, negative positions, empty results and mutable indices. Compact structured axes can join the pairs call. Full coverage can fall back to a full Gram.
- When both axes already supply a paired entry, R writes the right-axis result last. Python reads the left-axis result first and excludes it from the right gather. The two values are mathematically equal but separately computed columns can round differently. A future common overlap routine must preserve the host preference or establish that the cached columns agree. Neither host should expand all whole columns into coordinates just to use a common routine.

## Initial isolated experiment before integration

Median microseconds per call across five batches, width 2,048, random indices with one third of the positions reversed duplicates. Timings include building unique pairs and the inverse permutation, including temporary adapter overhead. They exclude recording, resolving host selectors, computing numeric products and gathering numeric values. R and Python ran sequentially. R uses the copying .C interface here. Python includes conversion from int64 to int32. Concurrent system load was uncontrolled.

| Requested entries | R existing | R prototype | Python existing | Python prototype |
|---:|---:|---:|---:|---:|
| 32 | 18.5 | 3.6 | 7.5 | 5.9 |
| 3,072 | 127.0 | 69.7 | 42.9 | 21.5 |
| 100,000 | 6,933.3 | 2,000.0 | 2,477.9 | 1,077.2 |

All unique pairs and inverse maps matched in 500 randomized cases per language, including widths up to 2,147,483,647. The R probe preserves one-based positions. Each host's reference uses its own native sort. These measurements support integrating and testing the common routine. They do not establish end-to-end gains. Before merging, repeat [the paired workload](paired-python.md) and R selection tests, including structured fallback, all-unique, all-identical, empty and full-axis requests. Measure peak native memory alongside total time.

## Reproduce from the repository root

This is a disposable test adapter for bounded, valid arrays. Production code must use the core error and allocation conventions.

~~~sh
set -eu
root=$PWD
d=$(mktemp -d)
cd "$d"
cat > plan.c <<'C'
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
C
sed -n '/^static void sort_keys(/,/^}/p' "$root/c/src/keys.c" >> plan.c
cat >> plan.c <<'C'
void coords(int *N,int *A,int *B,int *L,int *H,int *G,int *U) {
 int n=*N;
 *U=0;
 if(!n) return;
 uint64_t *keys=malloc(sizeof(uint64_t)*2*n);
 int *ord=malloc(sizeof(int)*2*n);
 if(!keys || !ord) abort();
 for(int i=0;i<n;i++){
   int a=A[i],b=B[i];
   keys[i]=((uint64_t)(a<b?a:b)<<32)|(uint32_t)(a<b?b:a);
   ord[i]=i;
 }
 sort_keys(keys,ord,n,keys+n,ord+n);
 int k=0;
 for(int i=0;i<n;i++){
   if(i==0 || keys[i]!=keys[i-1]){
      L[k]=(int)(keys[i]>>32);
      H[k]=(int)(uint32_t)keys[i];
      k++;
   }
   G[ord[i]]=k-1;
 }
 *U=k;
 free(keys);free(ord);
}
C
cc -O3 -shared -fPIC plan.c -o plan.so
"$root/python/.venv/bin/python" - <<'PY'
import ctypes as c, numpy as np,timeit
f=c.CDLL('./plan.so').coords
f.argtypes=[c.c_void_p]*7
f.restype=None
def cplan(a,b,p):
    n=len(a)
    N=np.int32([n,0])
    l,h,g=np.empty((3,n),np.int32)
    a,b=a.astype(np.int32,copy=False),b.astype(np.int32,copy=False)
    f(N.ctypes.data,a.ctypes.data,b.ctypes.data,l.ctypes.data,h.ctypes.data,g.ctypes.data,N.ctypes.data+4)
    return l[:N[1]],h[:N[1]],g
def ref(a,b,p):
    codes=np.minimum(a,b).astype(np.int64)*p+np.maximum(a,b)
    unique,g=np.unique(codes,return_inverse=True)
    l,h=np.asarray(divmod(unique,p),dtype=np.int32)
    return l,h,g
r=np.random.default_rng(1024)
def case(n,p):
    a,b=r.integers(p,size=(2,n))
    t=n//3
    a[:t],b[:t]=b[n-t:],a[n-t:]
    return a,b,p
for j in range(500):
    x=case(j,[1,7,2048,2147483647][j%4])
    assert all(np.array_equal(a,b) for a,b in zip(cplan(*x),ref(*x)))
print('Python passed 500')
for n in [32,3072,100000]:
    x=case(n,2048)
    m=max(10,200000//n)
    print(n,[round(np.median(timeit.repeat(lambda:f(*x),number=m,repeat=5))*1e6/m,1) for f in [ref,cplan]])
PY
Rscript - <<'RS'
dyn.load('./plan.so')
cc <- function(i,j) {
 n <- length(i)
 r <- .C('coords',n,i,j,integer(n),integer(n),integer(n),integer(1))
 u <- seq_len(r[[7]])
 list(r[[4]][u],r[[5]][u],r[[6]]+1L)
}
ref <- function(i,j) {
 a <- pmin.int(i,j)
 b <- pmax.int(i,j)
 ord <- order(a,b,method="radix")
 a <- a[ord]
 b <- b[ord]
 first <- c(TRUE,diff(a)!=0L | diff(b)!=0L)
 out <- integer(length(i))
 out[ord] <- cumsum(first)
 list(a[first],b[first],out)
}
set.seed(1024)
case <- function(n,p){
 a <- sample.int(p,n,TRUE)
 b <- sample.int(p,n,TRUE)
 t <- seq_len(n%/%3L)
 a[t] <- b[n+1L-t]
 b[t] <- a[n+1L-t]
 list(a,b)
}
for(j in 1:500) {
 x <- case(j,c(1L,7L,2048L,2147483647L)[j%%4+1])
 stopifnot(identical(do.call(cc,x),do.call(ref,x)))
}
cat("R passed 500\n")
for(n in c(32,3072,100000)) {
 x <- case(n,2048L)
 m <- max(15L,1500000L%/%n)
 print(c(n,sapply(list(ref,cc),function(f) median(replicate(5,system.time(for(i in seq_len(m)) f(x[[1]],x[[2]]))[3]))*1e6/m)))
}
RS
~~~
