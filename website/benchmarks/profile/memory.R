heap_meter <- function() {
    lib <- dyn.load(Sys.getenv("XTX_HEAP"))
    start <- getNativeSymbolInfo("heap_begin", lib)
    stop_meter <- getNativeSymbolInfo("heap_end", lib)
    function(call) {
        invisible(gc())
        .C(start)
        value <- call()
        bytes <- .C(stop_meter, double(2L))[[1L]]
        if (bytes[1L] < 0 || bytes[1L] > bytes[2L]) stop("Check jemalloc thread counters and XTX_JEMALLOC.")
        list(value = value, peak = bytes[1L], allocated = bytes[2L])
    }
}
