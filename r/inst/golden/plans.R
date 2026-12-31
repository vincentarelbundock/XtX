## Writes the plans of plans.txt again from what R does, from the root of the repository.
library(XtX)
options(xtx.threads = 1L)
source("r/inst/tinytest/helpers.R")
path <- "r/inst/golden/plans.txt"
lines <- readLines(path)
blocks <- plan_blocks(path)
out <- lapply(names(blocks), function(nm) {
    b <- blocks[[nm]]
    c("", paste("##", nm), paste("R:", b$R), paste("Python:", b$Python), plan_text(b$R))
})
writeLines(c(lines[seq_len(which(startsWith(lines, "## "))[1L] - 2L)], unlist(out)), path)
