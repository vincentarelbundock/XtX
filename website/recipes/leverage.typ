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

The examples use the data of the benchmarks: 200,000 rows with one numeric variable and two factors, and the model `y ~ x * f1 + f2` (119 columns, all but two of them factor dummies). Each one checks the result against base R, or against NumPy on the dense matrix in Python, and its benchmark times it on one thread.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(xtx)
set.seed(1)
n <- 2e5
d <- data.frame(
    y = rnorm(n),
    x = rnorm(n),
    f1 = factor(sample(sprintf("a%02d", 1:50), n, TRUE)),  # 50 levels
    f2 = factor(sample(letters[1:20], n, TRUE)),           # 20 levels
    cl = sample(1:1000, n, TRUE))                          # 1,000 clusters
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import pandas as pd
import xtx
rng = np.random.default_rng(1)
n = 200_000
d = pd.DataFrame({
    "y": rng.normal(size=n),
    "x": rng.normal(size=n),
    "f1": pd.Categorical(rng.choice([f"a{i:02d}" for i in range(1, 51)], n)),
    "f2": pd.Categorical(rng.choice(list("abcdefghijklmnopqrst"), n)),
    "cl": rng.integers(1, 1001, n)})
```
  ]
]

The hat values of a linear model are the diagonal of `X (X'X)^-1 X'`. In R, `(X'X)^-1` is `vcov(fit) / sigma(fit)^2`.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
fit <- lm(y ~ x * f1 + f2, d)
D <- design_matrix(fit, newdata = d)
a <- hatvalues(fit)
b <- quadratic_diagonal(D, vcov(fit) / sigma(fit)^2)
all.equal(a, b, check.attributes = FALSE)
```
  ]

  #calepin.elements.tab("Python")[
```python
D = xtx.design_matrix("y ~ x * f1 + f2", d)
X = np.asarray(D)
a = np.sum((X @ np.linalg.inv(X.T @ X)) * X, axis=1)   # the diagonal of X (X'X)^-1 X'
b = xtx.quadratic_diagonal(D, np.linalg.inv(D.crossprod()))
np.allclose(a, b)
```
  ]
]

`hatvalues()` works from the QR decomposition stored in the fit. Both manual calculations start with a prebuilt design and the same precomputed inverse crossproduct.

The benchmark runs in a fresh R process. The `xtx` bar times the first call on a freshly built design; its label gives the time of a repeated call on the same design in parentheses.

#bench("leverage")
