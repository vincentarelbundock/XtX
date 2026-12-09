#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [Leverage])
#metadata((title: "Leverage")) <website-metadata>

#import "/benchmarks/bench.typ": bench, bench-table, bench-code

#calepin.setup(echo: true, eval: true, results: "verbatim", warning: false, message: false)

#calepin.chunk(echo: false, results: "hide")[
```r
options(width = 200)
```
]

#title()

The leverage of an observation, its hat value, measures how much it pulls its own fitted value. Hat values are the diagonal of $X (X^top X)^(-1) X^top$, an $n times n$ matrix; `quadratic_diagonal()` computes the diagonal alone, without forming $X$.

The example uses the eight rows below, small enough to check the result against base R, or against NumPy on the dense matrix in Python. The benchmarks use other data: the 200,000 rows of the #link("../performance.html#code")[benchmark setup], with one numeric variable and two factors, and the model `y ~ x * f1 + f2` (119 columns, all but two of them factor dummies), on one thread.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(xtx)
d <- data.frame(
    y = c(0.3, -1.2, 0.8, 1.5, -0.4, 0.9, -2.1, 0.2),
    x = c(-1.5, 0.2, 1.1, -0.3, 2.0, 0.7, -0.9, 1.4),
    f = factor(c("a", "b", "c", "a", "b", "c", "a", "b")),
    cl = c(1, 1, 2, 2, 3, 3, 4, 4))
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import pandas as pd
import xtx
d = pd.DataFrame({
    "y": [0.3, -1.2, 0.8, 1.5, -0.4, 0.9, -2.1, 0.2],
    "x": [-1.5, 0.2, 1.1, -0.3, 2.0, 0.7, -0.9, 1.4],
    "f": ["a", "b", "c", "a", "b", "c", "a", "b"],
    "cl": [1, 1, 2, 2, 3, 3, 4, 4]})
```
  ]
]

The hat values of a linear model are the diagonal of `X (X'X)^-1 X'`. In R, `(X'X)^-1` is `vcov(fit) / sigma(fit)^2`.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
fit <- lm(y ~ x + f, d)
D <- design_matrix(fit, newdata = d)
a <- hatvalues(fit)
b <- quadratic_diagonal(D, vcov(fit) / sigma(fit)^2)
all.equal(a, b, check.attributes = FALSE)
```
  ]

  #calepin.elements.tab("Python")[
```python
D = xtx.design_matrix("y ~ x + f", d)
X = np.asarray(D)
a = np.diag(X @ np.linalg.inv(X.T @ X) @ X.T)
b = xtx.quadratic_diagonal(D, np.linalg.inv(D.crossprod()))
np.allclose(a, b)
```
  ]
]

`hatvalues()` works from the QR decomposition stored in the fit. Both manual calculations start with a prebuilt design and the same precomputed inverse crossproduct.

The benchmark runs in a fresh R process. The `xtx` bar times the first call on a freshly built design; its label gives the time of a repeated call on the same design in parentheses.

#bench("leverage")
