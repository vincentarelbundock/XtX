# Charts of the Python benchmarks (python/run.py), drawn in R like the others:
# results/python_operations.csv (one step at a time) and
# results/python_summary.csv (whole tasks). Sourced after chart.R.
py_packages <- c("NumPy, dense matrix", "SciPy, sparse matrix", "xtx, design matrix")
py_colours <- setNames(c("#a9a9a9", "#d9d9d9", bench_colours[["xtx"]]), py_packages)
py_models <- c("Numeric and factors", "Numeric only")

# The commands of each operation: NumPy on formulaic's dense matrix X, SciPy
# on its sparse matrix Xs, xtx on the design D
py_cmd <- c(
    "build" = 'model_matrix(f, d)\nmodel_matrix(f, d, output="sparse")\nxtx.design_matrix(f, d)',
    "X @ b" = "X @ b\nXs @ b\nD @ b",
    "X.T @ w" = "X.T @ w\nXs.T @ w\nD.T @ w",
    "mean" = "X.mean(axis=0)\nXs.mean(axis=0)\nD.mean()",
    "X.T @ X" = "X.T @ X\nXs.T @ Xs\nD.crossprod()",
    "grouped sum" = 'pd.DataFrame(w[:, None] * X).groupby(g).sum()\nindicator(g).T @ Xs.multiply(w[:, None])\nxtx.design_statistic(D, "sum", by=g, w=w)',
    "quadratic" = "((X @ V) * X).sum(axis=1)\nXs.multiply(Xs @ V).sum(axis=1)\nxtx.quadratic_diagonal(D, V)")

py_operations_chart <- function() {
    res <- read.csv(file.path(bench_dir, "results", "python_operations.csv"))
    stopifnot(res$operation %in% names(py_cmd))
    res$label <- bench_time_label(res$ms, res$repeated_ms)
    res$operation <- factor(res$operation, rev(names(py_cmd)))
    res$model <- factor(res$model, py_models)
    res$package <- factor(res$package, rev(py_packages))
    ggplot(res, aes(ms, operation, fill = package)) +
        geom_col(position = position_dodge(width = 0.85, preserve = "single"), width = 0.8) +
        geom_text(aes(label = label), position = position_dodge(width = 0.85, preserve = "single"),
                  hjust = -0.12, size = 3.2, colour = "grey30") +
        facet_wrap(~ model, scales = "free_x") +
        scale_x_continuous(expand = expansion(mult = c(0, 0.85)), labels = scales::label_comma()) +
        scale_y_discrete(labels = py_cmd) +
        scale_fill_manual(values = py_colours, breaks = py_packages,
                          labels = c("NumPy on X, dense", "SciPy on Xs, sparse", "xtx on D, design matrix")) +
        labs(x = "Median time, ms", y = NULL, fill = NULL) +
        bench_theme() +
        theme(legend.position = "bottom", axis.text.y = element_text(size = 9.5))
}

py_task_cmd <- c(
    "Predictions on new data" = 'spec.get_model_matrix(d, output="numpy") @ beta\nspec.get_model_matrix(d, output="sparse") @ beta\nxtx.design_matrix(D, d) @ beta',
    "Standard errors of predictions" = "X = spec.get_model_matrix(d, ...); sqrt(((X @ V) * X).sum(axis=1))\nthe same with Xs, sparse\nsqrt(xtx.quadratic_diagonal(xtx.design_matrix(D, d), V))",
    "Least squares coefficients" = "X = model_matrix(f, d, ...); solve(X.T @ X, X.T @ y)\nthe same with Xs, sparse\nD = xtx.design_matrix(f, d); solve(D.crossprod(), D.T @ y)")

# `log`: a log scale (the introduction's chart)
py_task_chart <- function(log = FALSE) {
    s <- read.csv(file.path(bench_dir, "results", "python_summary.csv"), check.names = FALSE)
    stopifnot(identical(s$Task, names(py_task_cmd)))
    cols <- c("formulaic + NumPy" = py_packages[1], "formulaic sparse + SciPy" = py_packages[2], "xtx" = py_packages[3])
    long <- do.call(rbind, lapply(names(cols), function(k)
        data.frame(task = s$Task, package = cols[[k]], ms = bench_ms(s[[k]]), label = trimws(s[[k]]))))
    long$task <- factor(long$task, rev(s$Task))
    long$package <- factor(long$package, rev(py_packages))
    p <- ggplot(long, aes(ms, task, fill = package)) +
        geom_col(position = position_dodge(width = 0.85), width = 0.8) +
        geom_text(aes(label = label), position = position_dodge(width = 0.85), hjust = -0.12, size = 3.4, colour = "grey30") +
        scale_y_discrete(labels = if (log) waiver() else py_task_cmd) +
        scale_fill_manual(values = py_colours, breaks = py_packages,
                          labels = c("formulaic's dense matrix + NumPy", "formulaic's sparse matrix + SciPy", "xtx")) +
        labs(x = if (log) "Median time, ms (log scale)" else "Median time, ms", y = NULL, fill = NULL) +
        bench_theme() +
        theme(legend.position = "bottom")
    if (log) {
        p + scale_x_log10(expand = expansion(mult = c(0, 0.25))) + theme(axis.text.y = element_text(family = "sans"))
    } else {
        p + scale_x_continuous(expand = expansion(mult = c(0, 0.3)), labels = scales::label_comma()) +
            theme(axis.text.y = element_text(size = 9.5))
    }
}
