source("notes/query-planner/guard/workloads.R")
cases <- c(
    derived_nan="crossprod(D,bad-D%*%b),colSums(D),gram_diagonal(D,weights=w)",
    derived_extreme="crossprod(D,big-D%*%b),colSums(D),gram_diagonal(D,weights=w)",
    integer_nan="crossprod(I,bad),colSums(I),gram_diagonal(I,weights=w)",
    two_vectors="crossprod(D,y),crossprod(D,z)",
    product_and_rhs="D%*%b,crossprod(D,y)",
    row_program="crossprod(D,w*e),sum(e*e)",
    full_and_diag="A,diag(A)",
    many_partial=paste(c("crossprod(D,Y)",sprintf("crossprod(D,y+%d)",1:48)),collapse=",")
)
run()
