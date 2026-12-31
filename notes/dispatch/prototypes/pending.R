## Source from the worktree root after building pending.c in .dispatch.
dyn.load(".dispatch/pending.so")
pending_queue <- new.env(parent = emptyenv())
pending_queue$todo <- list()
pending_queue$active <- FALSE
pending_queue$trace <- character()
pending_queue$batches <- integer()

pending <- function(D, kernel, dim = NULL, labels = NULL, n = if (is.null(dim)) 1 else prod(dim),
                    label = deparse1(substitute(kernel))) {
    req <- new.env(parent = emptyenv())
    req$con <- XtX:::xtx_con(D)
    req$label <- label
    req$pid <- Sys.getpid()
    req$kernel <- kernel
    req$n <- n
    q <- pending_queue
    q$todo[[length(q$todo) + 1L]] <- .Call("pending_weak", req)
    .Call("pending_new", pending_callback(req), as.double(n), if (!is.null(dim)) as.integer(dim), labels)
}

pending_callback <- function(req) {
    force(req)
    function(method) {
        q <- pending_queue
        q$trace <- c(q$trace, method)
        if (!is.null(req$kernel)) {
            if (req$pid != Sys.getpid())
                stop(req$label, ": a fork cannot read its parent's pending request.", call. = FALSE)
            if (q$active)
                stop(req$label, ": cannot read another pending request during a fetch.", call. = FALSE)
            pending_flush(req)
        }
        if (!is.null(req$error)) stop(req$label, ": ", req$error, call. = FALSE)
        req$value
    }
}

pending_task <- function(req) {
    force(req)
    function() tryCatch({
        v <- as.double(req$kernel())
        if (length(v) != req$n) stop("Unexpected result length.")
        list(value = v)
    }, error = function(e) {
        if (XtX:::xtx_fuse_stopped(e) && grepl("interrupt|cancel", conditionMessage(e), ignore.case = TRUE))
            stop(structure(list(message = conditionMessage(e), call = NULL), class = c("interrupt", "condition")))
        list(error = conditionMessage(e))
    })
}

pending_flush <- function(req) {
    q <- pending_queue
    q$active <- TRUE
    on.exit(q$active <- FALSE)
    refs <- q$todo
    keys <- lapply(refs, function(ref) .Call("pending_key", ref))
    live <- vapply(keys, function(k) !is.null(k$kernel), TRUE)
    same <- live & vapply(keys, function(k) identical(k$con, req$con) && identical(k$pid, req$pid), TRUE)
    todo <- keys[same]
    stopifnot(any(vapply(todo, identical, TRUE, req)))
    q$batches <- c(q$batches, length(todo))
    ## Do not remove anything before successful return. Ordinary errors are
    ## values here, while interrupts escape the batch and leave it retryable.
    result <- if (!DBI::dbIsValid(req$con)) {
        rep(list(list(error = "database connection closed")), length(todo))
    } else {
        XtX:::xtx_fuse(lapply(todo, pending_task))
    }
    suspendInterrupts({
        for (i in seq_along(todo)) {
            k <- todo[[i]]
            k$error <- result[[i]]$error
            k$value <- result[[i]]$value
            k$kernel <- NULL
            k$con <- NULL
        }
        ## Callbacks might have *created* more waiting results.
        q$todo <- c(refs[live & !same], q$todo[seq_along(q$todo) > length(refs)])
    })
}

pending_gram <- function(D, w = NULL) {
    force(D)
    force(w)
    pending(D, function() if (is.null(w)) crossprod(D) else crossprod(D, D * w),
            rep(length(colnames(D)), 2L), rep(list(colnames(D)), 2L), label = deparse1(sys.call()))
}
pending_rhs <- function(D, y) {
    force(D)
    force(y)
    pending(D, function() crossprod(D, y), c(length(colnames(D)), 1L),
            list(colnames(D), NULL), label = deparse1(sys.call()))
}
