## a quarter of the differential tests (differential.R): seeds 3, 7, ...
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
shard <- 3L
source("differential.R", local = TRUE)
