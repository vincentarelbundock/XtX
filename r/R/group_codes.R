## The codes of groupings (class xtx_codes: `codes` and `G`), which the
## functions that sum over several groupings of the same rows take.

## The codes of a grouping of design_groups() (codes as they are).
xtx_group_codes <- function(x) {
    if (xtx_is_codes(x)) {
        return(x)
    }
    xtx_groups_check(x, "x", na_ok = TRUE)
    xtx_groups_codes(x)
}

## design_group_sums(x, groups, w = NULL, extra = NULL, pairs = NULL), for
## the fits of xtx.fit (unexported): for several groupings at once, the sums
## of the columns of a design (a design_matrix, a remote design, or a plain
## numeric matrix, see as_design()), of its weights and of other columns
## within groups, and the crosstabs of pairs of groupings.
##   groups  a list of groupings over the rows of x: bare codes, or
##           groupings of design_groups();
##   w       weights, a column over the rows of x, or NULL;
##   extra   NULL, or columns to sum within groups with the columns of the
##           design;
##   pairs   NULL, or a list of pairs of indices of `groups` whose crosstabs
##           are wanted: the sums and the crosstabs then come from one fused
##           pass in memory, with w the weights of every sum.
## Without pairs, a list with, per grouping, S (a G x ncol(x) matrix of sums
## of the columns of x, scaled by w), n (the sums of the weights) and extra;
## with pairs, a list with gs (that list) and ct (one sparse crosstab per
## pair).
design_group_sums <- function(x, groups, w = NULL, extra = NULL, pairs = NULL) {
    if (is.matrix(x)) {
        x <- as_design(x)
    }
    checkmate::assert_multi_class(x, c("xtx_matrix", "xtx_remote"))
    if (!all(vapply(groups, xtx_is_codes, NA))) {
        groups <- lapply(groups, xtx_group_codes)
    }
    if (is.null(pairs)) {
        return(xtx_p_colsums_groups(if (is.null(w)) x else xtx_p_scale(x, w), groups, extra))
    }
    xtx_p_fe_sums(x, w, groups, extra = extra, pairs = pairs)
}
