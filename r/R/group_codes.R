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
