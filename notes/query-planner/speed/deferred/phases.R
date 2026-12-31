# Measure warm ordinary full products. Insert timestamps inside the existing
# functions in one disposable R process. The numerical call remains base R.
library(XtX)
library(microbenchmark)
options(xtx.threads = as.integer(Sys.getenv("OMP_NUM_THREADS", "1")))
ns <- asNamespace("XtX")
probe <- new.env(parent = ns)
events <- new.env(parent = emptyenv())
probe$stamp <- compiler::cmpfun(function(key) events[[key]] <- get_nanotime())
edit <- function(name, before = NULL, replacements = list()) {
    f <- get(name, ns)
    text <- paste(deparse(body(f), width.cutoff = 500L), collapse = "\n")
    for (key in names(replacements)) {
        stopifnot(grepl(key, text, fixed = TRUE))
        text <- sub(key, replacements[[key]], text, fixed = TRUE)
    }
    expr <- parse(text = text)[[1L]]
    if (!is.null(before)) expr <- as.call(c(list(quote(`{`)), as.list(parse(text = before)), list(expr)))
    body(f) <- expr
    environment(f) <- probe
    assignInNamespace(name, compiler::cmpfun(f), "XtX")
}
edit("xtx_graph_block", 'stamp("code")', list(
    'graph <- new.env' = 'stamp("setup"); graph <- new.env',
    'result <- eval' = 'stamp("eval"); result <- eval'))
# The forced arguments are already required, in this order, on this path.
edit("xtx_block_cross", 'stamp("promise"); force(f); force(x); force(y); stamp("validate")')
edit("xtx_plain_design", 'stamp("adapter")')
edit("xtx_graph_add", 'stamp("node")')
edit("xtx_plan_record", 'stamp("record")')
edit("xtx_plan_number", 'stamp("register")')
edit("xtx_graph_run", 'stamp("roots")')
edit("xtx_plan_steps", 'stamp("pack")', list(
    'plan <- .Call' = 'stamp("native"); plan <- .Call',
    'names(plan) <-' = 'stamp("steps"); names(plan) <-'))
edit("xtx_graph_call", 'stamp("dispatch")')
edit("xtx_plain_gram", 'stamp("kernel"); on.exit(stamp("collect"))')
labels <- c("entry", "code", "setup", "eval", "promise", "validate", "adapter", "node",
            "record", "register", "roots", "pack", "native", "steps", "dispatch", "kernel", "collect")
set.seed(38)
cat("n,p,stage,us\n")
for (n in c(16L, 32768L)) {
    X <- matrix(rnorm(n * 32L), n)
    f <- function() design_fuse({crossprod(X)})
    stopifnot(identical(f(), crossprod(X)))
    for (i in 1:10) f()
    samples <- replicate(101L, {
        probe$stamp("entry")
        f()
        probe$stamp("end")
        ticks <- vapply(c(labels, "end"), function(key) if (is.null(events[[key]])) NA_real_ else events[[key]], 0)
        recorded <- which(!is.na(ticks))
        stopifnot(all(diff(ticks[recorded]) >= 0))
        out <- numeric(length(labels))
        out[recorded[-length(recorded)]] <- diff(ticks[recorded]) / 1000
        out
    })
    write.table(data.frame(n, 32, labels, round(apply(samples, 1L, median), 2)), stdout(), sep = ",",
                row.names = FALSE, col.names = FALSE, quote = FALSE)
}
