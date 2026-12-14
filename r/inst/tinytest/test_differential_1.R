## a quarter of the differential tests (differential.R): seeds 1, 5, ...
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
shard <- 1L
source("differential.R", local = TRUE)
