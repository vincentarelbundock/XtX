if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

## Repeated input references are aliases, equally valued matrices need
## separate entries. Copy-on-modify must preserve the first operand.
registry <- new.env(parent = emptyenv())
registry$about <- registry$outside <- list()
id <- function(x) XtX:::xtx_plan_number(registry, x)
a <- matrix(as.double(1:12), 3L)
alias <- a
b <- a + 0
i <- id(a)
expect_identical(id(alias), i)
expect_false(id(b) == i)
a[1L] <- -10
expect_false(id(a) == i)
expect_identical(registry$outside[[-i]], alias)
expect_identical(id(1), id(as.double(1L)))
expect_false(id(1L) == id(1))
expect_false(id(TRUE) == id(1L))
expect_false(id(0) == id(-0))
expect_identical(1 / registry$outside[[-id(-0)]], -Inf)

## Recording should not infer a product's axes until a consumer needs
## them. Replanning after another operation sees the new graph.
d <- design_matrix(alias)
g <- new.env(parent = emptyenv())
g$nodes <- g$records <- g$outside <- g$about <- list()
g$shared <- new.env(parent = emptyenv())
g$compress <- FALSE
z <- XtX:::xtx_graph_add(g, "crossprod", crossprod, list(d), TRUE)
expect_false(exists("axes", z, inherits = FALSE))
first <- XtX:::xtx_plan_request(g, z)
expect_false(exists("axes", z, inherits = FALSE))
expect_identical(dim(z), c(4L, 4L))
expect_identical(XtX:::xtx_plan_request(g, z), first)
s <- XtX:::xtx_graph_add(g, "diag", diag, list(z))
second <- XtX:::xtx_plan_request(g, s)
expect_identical(length(second$stages), 2L)
expect_identical(second$stages[1L], -1L)
expect_true("diagonal" %in% names(second$steps))
