# Explicit response Grams

**Keep both guards until the shared moment pass can write separate response squares.** For the very same dimensions and worker count, changing which outputs survive can reverse the preferred path. A rule based only on the number of distinct operands also loses.

## What the guards control

[plan_pairs](../../c/src/plan.c) already emits the direct pair X′WX and X′WY without an aspect or width test. For a known deferred response with an eligible Y′WY consumer, the planner can attach that consumer to the same step if p² ≤ n and total response width ≤ p. The width counts matching cross-product nodes before the frontends deduplicate operands. An ordinary eager NumPy Y′Y already evaluated outside graph capture is out of scope.

[Python](../../python/src/XtX/_plan.py) and [R](../../r/R/graph_plan.R) concatenate distinct operands. Any attached square switches the entire step to augmentation. With response widths qᵢ and total Q, the augmented result stores (p + Q)² entries before extraction. The requested blocks need p² + pQ + Σ qᵢ² entries, with that sum restricted to requested squares. At p = 32 and widths 1 + 31, requesting only the first square needs 2,049 entries versus 4,096 augmented. Only one of the 528 triangular response products is needed. Requesting both squares needs 497 of those products. This explains why the benefit of reusing packed inputs can change so much.

## Execution probes

Medians in milliseconds from c882c760. Both paths compute X′WX and **all** X′WY blocks. Augmented includes extracting requested results. Separate uses the existing paired kernel plus ordinary host products for the requested response squares. All rows here use weights and four requested workers on a 20,003 × 32 mixed design. One BLAS thread. These measurements call the host step directly to force each path regardless of planner decisions. They exclude graph capture, scheduling and fallback. CPU load from concurrent tasks may affect small differences.

| Response widths | Requested squares | Python augmented | Python separate | R augmented | R separate |
|---|---|---:|---:|---:|---:|
| 32 | All | 1.276 | 1.764 | 1.667 | 3.000 |
| 1 + 31 | First | 1.635 | 1.055 | 2.500 | 2.000 |
| 1 + 31 | Both | 1.421 | 1.856 | — | — |
| 64 | All | 3.492 | 5.844 | 3.833 | 6.000 |

The width test rejects the last row even though sharing helps there. Conversely, the first two rows both pass the tests. At 1,000 × 128 with one response of width 128 the aspect test rejects augmentation. Python with one worker took 1.249 vs 0.845 ms unweighted and 1.611 vs 1.264 ms weighted, favoring rejection. At 70,003 × 128 with two 32-column responses and both squares requested, weighted Python favored separate at one worker (21.523 vs 19.263) and augmented at four (14.127 vs 17.065). No universal switch follows.

## Candidate design

Keep the existing paired [structured kernel](../../c/src/structured.c) and pass it distinct response offsets, widths and optional square destinations. Keep X′WY rectangular. In the packed dense update, accumulate one triangle for each requested Yᵢ′WYᵢ using only that slice and its existing weighted panel. Budget per-worker scratch for those triangles, preserve the existing decline path, and mirror only at output. Unweighted updates can use symmetric BLAS. Weighting one side requires a compatible triangular update preserving the current treatment of signed weights. Do not expand a response into all pairs of independent operands.

Test duplicate responses, repeated references, nonfinite and integer behavior, names, vector shapes, cancellation, unavailable weights and workspace exhaustion before retiring either guard. Compare the new direct path with both baselines on large single squares as well as fragmented outputs. A single wide BLAS call may outperform several smaller updates even when it does extra arithmetic.

## Replay

Run the snippets from the repository root with the local packages installed, OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=4 and PYTHONPATH=python/tests for Python. The measurements used Linux taskset on CPUs 8–11. The Python harness alternated 11 paired calls and the R harness randomized seven batches of six. All 56 Python and 12 R configurations passed the shown numerical comparisons. For the additional Python both-square sweep use shapes (20003,32,[1,31]), (20003,32,[16,16]) and (70003,128,[32,32]), append [31,1,1] to the augmented IDs and repeat the separate square calculation for ys[1] into out[31].

~~~python
import XtX, numpy as np,pandas as pd,time
from XtX import _plan as P
from _frames import design_matrix
for n,p,widths in [(20003,32,[1]),(20003,32,[32]),(20003,32,[64]),(20003,32,[1,31]),(20003,32,[1,63]),(20003,32,[1,127]),(20003,32,[16,16]),(1000,128,[1]),(1000,128,[64]),(1000,128,[128]),(70003,128,[8])]:
 rng=np.random.default_rng(144)
 d=design_matrix('~ x * f',pd.DataFrame(dict(x=rng.normal(size=n),f=pd.Categorical(np.arange(n)%(p//2)))))
 ys=[np.asfortranarray(rng.normal(size=(n,q))) for q in widths]
 for t in (1,4):
  XtX.options(threads=t)
  for weighted in (False,True):
   w=rng.random(n) if weighted else None
   values={-1:d,-2:w,**dict(enumerate(ys))}
   ids=[10,-1,-2 if weighted else P.NONE]
   for j in range(len(ys)):ids.extend([20+j,j,0])
   def aug():return P.gram(ids+[30,0,1],values.get)
   def pair():
    out=P.gram(ids,values.get)
    y=ys[0]
    out[30]=y.T@(y*w[:,None] if weighted else y)
    return out
   a,b=aug(),pair()
   for k in a:np.testing.assert_allclose(a[k],b[k],rtol=1e-10,atol=1e-9)
   vals={aug:[],pair:[]}
   for i in range(11):
    for f in ((pair,aug) if i%2 else (aug,pair)):
     t0=time.perf_counter_ns();f();vals[f].append((time.perf_counter_ns()-t0)*1e-6)
   x,y=[np.median(vals[f]) for f in (aug,pair)]
   print(n,p,'+'.join(map(str,widths)),t,int(weighted),'%.3f %.3f %.3f'%(x,y,x/y),flush=True)
~~~

~~~r
library(XtX)
n <- 20003L
set.seed(144)
X <- design_matrix(~x*f, data.frame(x=rnorm(n), f=factor(seq_len(n)%%16)))
for (q in list(32L,c(1L,31L),64L)) {
  ys <- lapply(q,function(k) matrix(rnorm(n*k),n))
  for (t in c(1L,4L)) for (weighted in c(FALSE,TRUE)) {
    options(xtx.threads=t)
    w <- if(weighted) runif(n)
    objects <- c(list(X,w),ys)
    get <- function(i) objects[[i]]
    ids <- c(6L,1L,if (weighted) 2L else NA_integer_,as.vector(rbind(7L+seq_along(q),2L+seq_along(q),0L)))
    aug <- function() XtX:::xtx_step_gram(c(ids,11L,3L,1L),get)[[2]]
    pair <- function() {
      a <- XtX:::xtx_step_gram(ids,get)[[2]]
      y <- ys[[1L]]
      c(a,list(if(weighted) crossprod(y,w*y) else crossprod(y)))
    }
    stopifnot(isTRUE(all.equal(aug(),pair(),tolerance=1e-9)))
    measure <- function(fun) {
      t0 <- proc.time()[3]
      for(i in 1:6) fun()
      1000*(proc.time()[3]-t0)/6
    }
    vals <- replicate(7L, if(runif(1)<.5) c(measure(aug),measure(pair)) else rev(c(measure(pair),measure(aug))))
    m <- apply(vals,1,median)
    cat(paste(q,collapse="+"),t,weighted,round(c(m,m[1]/m[2]),3),"\n")
  }
}
~~~
