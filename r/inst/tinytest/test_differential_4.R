## a quarter of the differential tests (differential.R): seeds 4, 8, ...
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
shard <- 4L
source("differential.R", local = TRUE)
