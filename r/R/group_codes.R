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

## Do distinct labels in C order strictly increase in the session locale?
## Only the neighbors whose order can depend on it are compared there.
xtx_collates <- function(labels) {
    at <- .Call(C_xtx_key_collate, labels)
    isTRUE(all(labels[at] < labels[at + 1L]))
}

## Single-vector consumers present levels as rowsum() does. Public
## design_groups() keeps its own ordering for strings and logical keys.
## Both derive membership and counts from the same local key coder.
xtx_vector_codes <- function(group) {
    n <- length(group)
    if (!is.object(group) && is.integer(group) && n > 0L) {
        r <- range(group)
        if (!anyNA(r) && r[1L] == 1L && r[2L] <= n) {
            counts <- tabulate(group, nbins = r[2L])
            if (all(counts > 0L)) return(list(codes = group, levels = seq_len(r[2L]), counts = counts))
        }
    }
    time <- inherits(group, c("Date", "POSIXct", "difftime"))
    if (!typeof(group) %in% c("integer", "double", "logical", "character") ||
        (is.object(group) && !time && !is.factor(group))) {
        ## Methods on other classes can define their own order or equality.
        if (anyNA(group)) stop(xtx_groups_na_msg("by"), call. = FALSE)
        labels <- sort(unique(group), na.last = TRUE, method = "quick")
        codes <- xtx_match_values(group, labels)
        return(list(codes = codes, levels = labels, counts = tabulate(codes, length(labels))))
    }

    ## (the native coder gives the positions of the levels of a factor)
    key <- list(by = group)
    part <- if (is.factor(group)) .Call(C_xtx_key_groups, key) else xtx_key_groups(key)
    if (!is.list(part)) stop(xtx_groups_na_msg("by"), call. = FALSE)
    labels <- part$levels[[1L]]
    if (is.factor(group)) {
        ## Keep the original factor domain for prepared result labels.
        labels <- structure(labels, levels = levels(group), class = class(group))
    } else if (time) {
        ## Codes compare the original numbers, including fractional days
        ## and seconds. Restore units only when presenting the levels.
        class(labels) <- class(group)
        attr(labels, "tzone") <- attr(group, "tzone")
        attr(labels, "units") <- attr(group, "units")
    } else if (is.logical(group)) {
        labels <- as.logical(labels)
    } else if (is.character(group) && !xtx_collates(labels)) {
        ## Sort the labels as the session does. For collating ties, start
        ## with levels in order of first occurrence.
        first <- unique(part$codes)
        ord <- first[order(labels[first], method = "shell")]
        if (is.unsorted(ord)) {
            to <- integer(part$G)
            to[ord] <- seq_along(ord)
            part$codes <- to[part$codes]
            part$n <- part$n[ord]
            labels <- labels[ord]
        }
    }
    list(codes = part$codes, levels = labels, counts = part$n)
}
