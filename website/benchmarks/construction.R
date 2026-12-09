# Building the matrix from the formula and the data frame: the dense model
# matrix against the design matrix.
bench::mark(
    "model.matrix(fo, big)"  = model.matrix(fo, big),
    "design_matrix(fo, big)" = design_matrix(fo, big),
    iterations = iters(10), check = FALSE)
