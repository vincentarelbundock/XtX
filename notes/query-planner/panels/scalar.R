## Use the same harness as run.R, with many scalar interactions.
z <- readLines("notes/query-planner/panels/run.R")
eval(parse(text=z[seq_len(grep("^for[(]shape",z)-1)]))
n <- 2048
x <- matrix(rnorm(n*513),n)
z <- matrix(rnorm(n*48),n)
f <- factor(seq_len(n)%%3)
d <- design_matrix(~0+x+z:f,data.frame(x=I(x),z=I(z),f=f))
for(t in c(1L,4L)) run("scalar",x,t,function()crossprod(d))
