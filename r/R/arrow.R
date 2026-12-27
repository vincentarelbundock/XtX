## Replay the projected scanner for each pass over an Arrow object.
xtx_scan_arrow <- function(x, args, consume) {
    for (key in args) {
        if (!is.null(key)) checkmate::assert_string(key)
    }
    cols <- unique(c(x$plan$inputs, unlist(args, use.names = FALSE)))
    fields <- x$dataset$schema$names
    if (!all(cols %in% fields)) stop("Unknown Arrow column: ", setdiff(cols, fields)[1L])
    scanner <- arrow::Scanner$create(x$dataset, projection = as.character(cols),
        batch_size = x$chunk_size, use_threads = design_threads() > 1L,
        fragment_scan_options = arrow::ParquetFragmentScanOptions$create(pre_buffer = FALSE))
    reader <- scanner$ToRecordBatchReader()
    on.exit(reader$Close())
    repeat {
        batch <- reader$read_next_batch()
        if (is.null(batch)) break
        if (!batch$num_rows) next
        d <- as.data.frame(batch)
        values <- lapply(args, function(key) if (!is.null(key)) d[[key]])
        consume(xtx_apply_plan(x$plan, d, stats::na.pass), values)
    }
}
