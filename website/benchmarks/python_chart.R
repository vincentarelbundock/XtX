# Charts of the Python benchmarks (python/run.py), drawn in R like the others:
# results/python_workflow.csv (one task on several data sets). Sourced after chart.R.
# The task of python/workflow.py, formulaic + NumPy against XtX
py_workflow_chart <- function() {
    bench_workflow_chart(bench_workflow(python = TRUE), c("formulaic + NumPy", "XtX"),
                         c("formulaic's dense matrix + NumPy", "XtX"))
}
