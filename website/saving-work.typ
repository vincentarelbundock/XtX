#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [Computing less: cross-products cell by cell])
#metadata((title: "Computing less")) <website-metadata>

#calepin.setup(echo: true, eval: true, results: "verbatim", warning: false, message: false)

// An animation of website/animations/, whole in the page: no file to copy when the site builds.
#let animation(file, label) = context {
  if target() == "html" {
    html.elem("iframe", attrs: (
      srcdoc: read("/animations/" + file),
      title: label,
      style: "display: block; width: 100%; height: 600px; border: 0; margin: 1.5em 0",
    ))
  } else [_The animation is on the website: #label._]
}

#title()

Each cell of a cross-product is a sum over the rows of the data. Two savings follow: leave out the cells that nobody reads, and compute the others in one pass over the rows.

= Only the cells you need

Cell $(j, k)$ of $X^top X$ multiplies column $j$ of $X$ by column $k$, one observation at a time, and adds the products: $sum_i x_(i j) x_(i k)$. On the diagonal, a column meets itself, and the sum is a sum of squares.

#animation("crossprod-diag.html", "each cell of a cross-product is a sum of products, and the diagonal needs few of them")

With $n$ rows and $p$ columns, the full matrix takes $n p^2$ products, or about half with symmetry. The diagonal takes $n p$. `gram_diagonal()` computes only the diagonal:

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
dat <- data.frame(
    x1 = c(1, 2, 0, 3), x2 = c(2, 1, 3, 1),
    x3 = c(2, 0, 1, 1), y = c(1, 3, 2, 1)
)
X <- design_matrix(~ 0 + x1 + x2 + x3, dat)
gram_diagonal(X)
```
  ]
  #calepin.elements.tab("Python")[
```python
import numpy as np
import pandas as pd
import XtX
from formulaic import model_matrix

dat = pd.DataFrame({
    "x1": [1., 2, 0, 3], "x2": [2., 1, 3, 1],
    "x3": [2., 0, 1, 1], "y": [1., 3, 2, 1],
})
X = model_matrix("0 + x1 + x2 + x3", dat, materializer=XtX.FormulaicMaterializer)
XtX.gram_diagonal(X)
```
  ]
]

= One pass for several results

$X^top X$ and $X^top y$ are different sums, but they use the same rows of $X$. A pass that reads each row once can update both. The sums of squares are then on the diagonal of $X^top X$, and need no new sum.

#animation("crossprod-reuse.html", "one pass over the rows fills two cross-products, and the diagonal is copied from the first")

`design_fuse()` looks for such savings in a block of code:

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
design_fuse({
    G <- crossprod(X)
    list(gram = G, response = crossprod(X, dat$y), squares = diag(G))
})
```
  ]
  #calepin.elements.tab("Python")[
```python
with XtX.design_fuse() as out:
    G = X.T @ X
    out.output(gram=G, response=X.T @ dat["y"].to_numpy(), squares=np.diag(G))
dict(out)
```
  ]
]

The animation shows the principle. XtX shares a pass when its kernels allow it, and otherwise computes the products one by one, with the same results up to rounding. See #link("fused-operations.html")[Fused operations] for what a block can share, in memory and in a database.
