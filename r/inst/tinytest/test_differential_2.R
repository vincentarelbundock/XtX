## a quarter of the differential tests (differential.R): seeds 2, 6, ...
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
shard <- 2L
source("differential.R", local = TRUE)
