## Inspect the planner directly. Test helpers and control flow are outside
## the straight-line syntax accepted by public design_fuse() blocks.
inspect_graph <- function(expr) {
    old <- options(xtx.graph_tiles = TRUE)
    on.exit(options(old))
    context <- XtX:::xtx_graph_context
    previous <- context$current
    context$current <- XtX:::xtx_new_graph()
    on.exit(context$current <- previous, add = TRUE)
    scope <- new.env(parent = parent.frame())
    scope$plogis <- XtX:::xtx_plogis
    design_compute(eval(substitute(expr), scope))
}
