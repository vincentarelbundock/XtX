## Each group has a row in the result, including unobserved levels.
xtx_group_stat_kernel <- function(x, codes, G, stat, weights = NULL) {
    .Call(C_xtx_group_stat, x, codes, as.integer(G), stat, weights, design_threads())
}
