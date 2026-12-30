if (!at_home()) exit_file("at home only")
library(XtX)
source("helpers.R")

## Both languages give the planner the same blocks, and get the same plans
## (python/tests/test_plans.py).
blocks <- plan_blocks(system.file("golden", "plans.txt", package = "XtX"))
expect_true(length(blocks) > 25L)
for (nm in names(blocks)) expect_identical(plan_text(blocks[[nm]]$R), blocks[[nm]]$steps, info = nm)
