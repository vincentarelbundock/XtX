if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

reference <- function(plan, newdata, na.action = stats::na.pass) {
    mf <- stats::model.frame(plan$terms, newdata, xlev = plan$xlevels, na.action = na.action)
    stats::model.matrix(plan$terms, mf, contrasts.arg = plan$contrasts)
}

set.seed(2)
train <- fuzz_data(300, special = FALSE)
fo <- y ~ x1 * f1 + poly(z, 2) + ch + lg + o1 + m + splines::ns(x2, 3)
p <- plan_of(fo, train)
expect_inherits(p, "xtx_plan")

## A plan keeps the names its variables are computed from, so that each
## application records the inputs for within() without parsing the terms
## again (xtx#41jd). The record is the one read column by column with `[[`,
## also from a plan made before it kept the names.
expect_identical(p$inputs, XtX:::xtx_term_inputs(p$terms))
rec <- design_matrix(p, train)$data_inputs
expect_true(all(c("x1", "f1", "z", "m") %in% names(rec)))
expect_identical(
    rec,
    lapply(train[names(rec)], function(v) {
        if (is.matrix(v)) list(ncol = ncol(v), colnames = colnames(v)) else NA
    })
)
p_before <- p
p_before$inputs <- NULL
expect_identical(design_matrix(p_before, train)$data_inputs, rec)
expect_false(is.null(p$fast))

# fast path: subsets, reordered rows, a single row, NA values (na.pass)
nd_list <- list(
    train[1:5, ],
    train[c(9, 3, 3, 200), ],
    train[7, ],
    transform(
        train[1:10, ],
        x1 = replace(x1, 2, NA),
        ch = replace(ch, 3, NA),
        f1 = replace(f1, 4, NA),
        lg = replace(lg, 5, NA)
    ),
    transform(train[1:6, ], x1 = c(Inf, -0, NaN, 1, -Inf, 3))
)
for (nd in nd_list) {
    D <- design_matrix(p, nd)
    expect_identical(D$path, "fast")
    expect_true(strict_identical(as.matrix(D), reference(p, nd)))
}

# a factor whose levels differ, a character given as factor: general path
nd <- train[1:8, ]
nd$f1 <- factor(as.character(nd$f1), levels = rev(levels(train$f1)))
D <- design_matrix(p, nd)
expect_identical(D$path, "general")
expect_true(strict_identical(as.matrix(D), reference(p, nd)))
nd <- train[1:8, ]
nd$ch <- factor(nd$ch)
expect_true(strict_identical(as.matrix(design_matrix(p, nd)), reference(p, nd)))

# new levels and missing columns: same errors as the reference
nd <- train[1:4, ]
nd$ch[1] <- "zzz"
expect_true(same_outcome(capture(function() as.matrix(design_matrix(p, nd))), capture(function() reference(p, nd))))
nd <- train[1:4, ]
nd$f1 <- factor(c("a", "b", "q", "a"))
expect_true(same_outcome(capture(function() as.matrix(design_matrix(p, nd))), capture(function() reference(p, nd))))
expect_error(as.matrix(design_matrix(p, train[1:4, setdiff(names(train), "x1")])))

# other na.action: general path, rows dropped as in the reference
nd <- transform(train[1:10, ], x1 = replace(x1, 2, NA))
D <- design_matrix(p, nd, na.action = stats::na.omit)
expect_identical(D$path, "general")
expect_true(strict_identical(as.matrix(D), reference(p, nd, stats::na.omit)))

# contrasts.arg in the plan; plan without response; numeric given as integer
p2 <- plan_of(~ f2 * x1 + i1, train, contrasts.arg = list(f2 = "contr.sum"))
nd <- train[5:9, ]
nd$i1 <- as.double(nd$i1)
D <- design_matrix(p2, nd)
expect_identical(D$path, "fast")
expect_true(strict_identical(as.matrix(D), reference(p2, nd)))

# randomized plans
set.seed(3)
for (k in 1:60) {
    tr <- fuzz_data(sample(c(30, 200), 1), special = stats::runif(1) < 0.5)
    fk <- fuzz_formula(response = TRUE)
    # With the response also on the right-hand side, delete.response()
    # leaves a term without variables, and R's C routine returns that
    # column uninitialised: the reference itself is not deterministic.
    if ("y" %in% all.vars(fk[[3L]])) {
        next
    }
    pk <- tryCatch(plan_of(fk, tr), error = function(e) NULL, warning = function(w) NULL)
    if (is.null(pk)) {
        next
    }
    rows <- sample(nrow(tr), sample(1:12, 1), replace = TRUE)
    nd <- tr[rows, ]
    a <- capture(function() as.matrix(design_matrix(pk, nd)))
    b <- capture(function() reference(pk, nd))
    expect_true(same_outcome(a, b), info = sprintf("plan case %d: %s", k, deparse(fk)))
}

# printing
expect_stdout(print(p), "design_plan")
expect_stdout(print(design_matrix(p, train[1:3, ])), "design_matrix")

# Rebinding uses training levels and the training polynomial basis on every batch.
train <- data.frame(y = 1:8, x = 1:8, f = factor(rep(c("a", "b"), 4)), l = c(TRUE, FALSE))
fo <- y ~ poly(x, 2) + f + l
p <- plan_of(fo, train)
original <- design_matrix(fo, train)
a <- data.frame(x = c(10, 12), f = "a", l = TRUE)
b <- data.frame(x = c(-3, -1), f = "b", l = FALSE)
for (D in list(original, design_matrix(p, train), unserialize(serialize(original, NULL)))) {
    before <- as.matrix(D)
    A <- design_matrix(D, a)
    B <- design_matrix(A, b)
    expect_identical(as.matrix(B), as.matrix(design_matrix(p, b)))
    expect_identical(as.matrix(design_matrix(D, b)), as.matrix(B))
    expect_identical(as.matrix(A), as.matrix(design_matrix(p, a)))
    expect_identical(as.matrix(D), before)
}
expect_error(design_matrix(original), "data")
expect_error(design_matrix(-original, a), "formula or a plan")
expect_error(design_matrix(original, transform(a, f = "new")), "new level")

# Retain the fitted transformation even when model.matrix subsets a supplied frame.
mf <- model.frame(fo, train)
subdesign <- design_matrix(~ poly(x, 2), mf)
expect_identical(as.matrix(design_matrix(subdesign, b)), as.matrix(design_matrix(plan_of(~ poly(x, 2), train), b)))

fit <- lm(fo, train)
trained <- design_matrix(fit, output = "plan")
deferred <- design_matrix(fo, output = "plan")
expect_identical(as.matrix(design_matrix(fit, newdata = b)), as.matrix(design_matrix(trained, b)))
expect_identical(as.matrix(design_matrix(design_matrix(deferred, train), b)), as.matrix(design_matrix(trained, b)))
## `newdata` is the new rows of a fitted model; the data of anything else
## is `data`. Also with `fallback = TRUE`, which would give a dense matrix
Db <- design_matrix(fo, train)
for (obj in list(
    formula = fo,
    terms = terms(fo),
    specification = deferred,
    design = Db,
    plan = trained,
    subset = Db[, 1:3]
)) {
    expect_error(design_matrix(obj, newdata = b), "`newdata` is for a fitted model", fixed = TRUE)
    expect_error(design_matrix(obj, newdata = b), "design_matrix(D, data)", fixed = TRUE)
    expect_error(design_matrix(obj, newdata = b, fallback = TRUE), "`newdata` is for a fitted model", fixed = TRUE)
    expect_error(design_matrix(obj, newdata = b, output = "matrix"), "`newdata` is for a fitted model", fixed = TRUE)
}
expect_error(design_matrix(Db, train, newdata = b), "`newdata` is for a fitted model", fixed = TRUE)
expect_error(design_matrix(fit, train, newdata = b), "only one of `data` and `newdata`", fixed = TRUE)
expect_identical(as.matrix(design_matrix(fit)), model.matrix(fit))
## (exported for package developers since jf7f)
expect_true("design_parts" %in% getNamespaceExports("XtX"))
expect_false("design_plan" %in% getNamespaceExports("XtX"))

## output = : the design of a fitted model's training rows, plans, matrices
local({
    set.seed(3)
    d <- data.frame(
        y = rnorm(60),
        x = rnorm(60),
        f = gl(3, 20),
        lg = rep(c(TRUE, FALSE), 30),
        ch = rep(c("u", "v", "w"), 20)
    )
    d$b <- rbinom(60, 1, 0.5)
    fl <- lm(y ~ splines::ns(x, 3) * f + lg + ch, data = d)
    fg <- glm(b ~ poly(x, 2) + f, family = binomial, data = d)
    for (fit in list(fl, fg)) {
        D <- design_matrix(fit)
        expect_inherits(D, "xtx_matrix")
        expect_false(identical(D$path, "dense"))
        expect_true(strict_identical(as.matrix(D), stats::model.matrix(fit)))
        expect_true(strict_identical(design_matrix(fit, output = "matrix"), stats::model.matrix(fit)))
        expect_inherits(design_matrix(fit, output = "plan"), "xtx_plan")
        ## reusable on new data and with design_replace()
        expect_identical(as.matrix(design_matrix(D, d[1:5, ])), as.matrix(design_matrix(fit, newdata = d[1:5, ])))
        dc <- d
        dc$f <- factor("b", levels = levels(d$f))
        Dr <- design_replace(D, list(f = dc$f[1L]))
        expect_equal(drop(Dr %*% coef(fit)), unname(predict(fit, dc)))
    }
    ## the stored frame suffices: the training data is not read again
    e <- new.env()
    e$dd <- d
    fit <- eval(quote(lm(y ~ splines::ns(x, 3) + f, data = dd)), e)
    rm("dd", envir = e)
    expect_true(strict_identical(as.matrix(design_matrix(fit)), stats::model.matrix(fit)))
    ## a fit without its frame
    expect_error(design_matrix(lm(y ~ x, data = d, model = FALSE)), "model frame")
    ## a plan applies to no rows
    expect_error(design_matrix(fl, newdata = d, output = "plan"), "no rows")
    ## formulas: a plan learned from training data, and a deferred one
    p <- design_matrix(y ~ poly(x, 2) + f, d, output = "plan")
    expect_inherits(p, "xtx_plan")
    expect_identical(
        as.matrix(design_matrix(p, d[1:4, ])),
        as.matrix(design_matrix(design_matrix(y ~ poly(x, 2) + f, d), d[1:4, ]))
    )
    expect_inherits(design_matrix(y ~ x, output = "plan"), "xtx_formula")
    ## output = "matrix" with new data is the dense matrix of the design
    expect_identical(
        design_matrix(fl, newdata = d[1:5, ], output = "matrix"),
        as.matrix(design_matrix(fl, newdata = d[1:5, ]))
    )
})

## na.action with a formula: as in model.frame(), and as model.matrix()
## without it
local({
    d <- data.frame(y = c(1, 2, 3, 4), x = c(1, NA, 3, 5), f = c("a", "b", "c", "a"))
    f <- y ~ log(x) + f
    for (na in list(na.omit, na.exclude, na.pass, "na.omit", "na.pass", NULL)) {
        ref <- model.matrix(f, model.frame(f, d, na.action = na))
        expect_true(strict_identical(as.matrix(design_matrix(f, d, na.action = na)), ref))
        expect_true(strict_identical(as.matrix(design_matrix(f, d, na.action = na, fallback = TRUE)), ref))
        expect_true(strict_identical(design_matrix(f, d, na.action = na, output = "matrix"), ref))
        expect_true(strict_identical(as.matrix(design_matrix(design_matrix(f, output = "plan"), d, na.action = na)), ref))
        ## a model frame is evaluated already
        frame <- model.frame(f, d, na.action = NULL)
        expect_true(strict_identical(as.matrix(design_matrix(f, frame, na.action = na)), ref))
        ## without `data`
        y <- d$y
        x <- d$x
        g <- d$f
        expect_true(strict_identical(as.matrix(design_matrix(y ~ x + g, na.action = na)),
                                     model.matrix(y ~ x + g, model.frame(y ~ x + g, na.action = na))))
        ## the design is reused as any other
        D <- design_matrix(y ~ x + f, d, na.action = na)
        plan <- design_matrix(y ~ x + f, d, na.action = na, output = "plan")
        same <- d[c(4, 1), ]
        expect_identical(as.matrix(design_matrix(D, same)), as.matrix(design_matrix(plan, same)))
        expect_equal(as.vector(as.matrix(within(D, x <- 2))[, "x"]), rep(2, nrow(D)))
    }
    for (args in list(list(), list(fallback = TRUE), list(output = "matrix"), list(output = "plan"))) {
        expect_error(do.call(design_matrix, c(list(f, d, na.action = na.fail), args)), "missing values")
    }
    expect_equal(nrow(design_matrix(y ~ ., d, na.action = na.pass)), 4L)
    ## (without it, options("na.action") as in model.matrix())
    expect_equal(nrow(design_matrix(f, d)), 3L)
    if (requireNamespace("duckdb", quietly = TRUE) && requireNamespace("DBI", quietly = TRUE)) {
        con <- DBI::dbConnect(duckdb::duckdb(config = list(threads = "1")))
        DBI::dbWriteTable(con, "d", d)
        for (na in list(na.omit, na.exclude, na.pass, NULL)) {
            R <- as.matrix(design_matrix(y ~ x + (f == "a"), con, table = "d", na.action = na))
            M <- as.matrix(design_matrix(y ~ x + (f == "a"), d, na.action = na))
            expect_equal(unname(R)[, ], unname(M)[, ])
        }
        ## The formula learns "b" from the retained row with missing x.
        form <- y ~ x + f
        ref <- model.matrix(form, model.frame(form, d, na.action = na.pass))
        remote <- as.matrix(design_matrix(form, con, table = "d", na.action = na.pass))
        expect_identical(colnames(remote), colnames(ref))
        expect_identical(as.double(remote), as.double(ref))
        ## A plan learned from complete rows has never seen "b".
        trained <- design_matrix(form, d, na.action = na.omit, output = "plan")
        expect_error(design_matrix(trained, con, table = "d", na.action = na.pass), "new level")
        expect_error(crossprod(design_matrix(y ~ x + f, con, table = "d", na.action = na.fail)), "missing values")
        expect_equal(nrow(design_matrix(y ~ x + f, con, table = "d")), 3L)
        DBI::dbDisconnect(con, shutdown = TRUE)
    }
})
