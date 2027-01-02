## Enlarge the group contrast probe when the regular fixture finishes too quickly.
source_lines <- readLines("tools/check-interrupts.R")
prefix <- grep("^D <- design_matrix", source_lines)[1L] - 1L
stopifnot(prefix > 0L)
eval(parse(text = source_lines[seq_len(prefix)]))
f <- factor(seq_len(900L))
cm <- list(f = matrix(runif(900L * 899L), 900L))
f <- rep(f, 128L)
X <- design_matrix(~ f, contrasts.arg = cm)
g <- design_groups(X, data.frame(id = seq_along(f)))
probe("group contrasts", design_statistic(X, "sum", by = g))
stopifnot(results[["group contrasts"]] == "passed")
