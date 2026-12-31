if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

# The promise of design_parts(), for every class that XtX supports and for each
# component: the design of a fit is model.matrix(fit); that of new data times
# the coefficients is predict(), whatever the order of the levels in the new
# data, the type of its columns and options("contrasts") now; a level that the
# fit has not seen is an error. A class that is not in this file has no method.

set.seed(7)
n <- 400
d <- data.frame(
    x = rnorm(n),
    z = runif(n, 1, 2),
    f = factor(sample(c("a", "b", "c"), n, TRUE)),
    o = factor(sample(c("lo", "mid", "hi"), n, TRUE), levels = c("lo", "mid", "hi")),
    ch = sample(c("u", "v", "w"), n, TRUE),
    lg = runif(n) > 0.5,
    g = factor(rep(1:20, length.out = n))
)
d$zi <- d$x + rnorm(n)
eta <- d$x / 2 + (d$f == "b") - (d$f == "c") + (d$ch == "v") / 2
d$y <- eta + rnorm(n)
d$y01 <- rbinom(n, 1, plogis(eta))
d$yc <- rnbinom(n, mu = exp(0.3 * eta + 1), size = 3)
d$yz <- d$yc * rbinom(n, 1, 0.7)
d$yo <- cut(d$y, 3, labels = 1:3, ordered_result = TRUE)
d$yn <- factor(sample(1:3, n, TRUE))
d$yb <- plogis(d$y)
d$time <- rexp(n, exp(0.2 * eta))
d$status <- rbinom(n, 1, 0.8)

ns <- splines::ns
rows <- c(5, 3, 77, 120, 8, 9, 33, 41, 200, 18)
# the same rows with the levels in another order, and as text
other_levels <- function(nd) {
    nd$f <- factor(as.character(nd$f), levels = c("c", "b", "a"))
    nd$o <- as.character(nd$o)
    nd$ch <- factor(nd$ch, levels = c("w", "u", "v"))
    nd
}

quiet <- function(expr) suppressMessages(suppressWarnings(expr))
default <- c("contr.treatment", "contr.poly")
tested <- character()
k <- NULL

# `fit()`: the model of `d`, with the contrasts `k` when `arg` is TRUE (both are
# variables of this file, where the fitting functions look for them);
# `beta(m)`: one coefficient per column; `predicted(m, nd)`: predict() on the
# scale of the linear predictor; `matrix(m)`: the matrix of the fit, NULL when
# the model stores no model frame, which is an error. `refit`: FALSE for the
# slow ones, whose contrasts are only those of the variables.
check_class <- function(class, fit, beta = coef, predicted = predict, matrix = model.matrix, arg = TRUE,
                        refit = TRUE, ...) {
    data <- d
    on.exit(d <<- data)
    comp <- list(...)
    design <- function(...) do.call(design_matrix, c(list(...), comp))
    ways <- c("default", if (refit) "options", "variables", if (arg) "argument")
    for (way in ways) {
        label <- paste(class, way, unlist(comp))
        k <<- NULL
        chosen <- default
        d <<- data
        if (way == "options") {
            chosen <- c("contr.sum", "contr.helmert")
        } else if (way == "variables") {
            d$f <<- C(d$f, contr.sum)
            contrasts(d$o) <<- cbind(q1 = c(1, 0, 3), q2 = c(0, 1, -1))
        } else if (way == "argument") {
            k <<- list(f = "contr.sum", ch = contr.sum(c("u", "v", "w")))
        }
        old <- options(contrasts = chosen)
        m <- quiet(fit())
        M <- if (!is.null(matrix)) matrix(m)
        nd <- data[rows, ]
        ref <- quiet(predicted(m, nd))
        ref1 <- quiet(predicted(m, nd[1:2, ]))
        options(old)

        expect_identical(class(m)[1L], class, info = label)
        tested <<- union(tested, class)
        if (is.null(M)) {
            expect_error(design(m), "does not store its model frame", info = label)
        } else {
            X <- as.matrix(design(m))
            expect_identical(unname(X)[, ], unname(M)[, ], info = label)
            expect_identical(colnames(X), colnames(M), info = label)
        }
        b <- beta(m)
        same <- function(D, ref) {
            expect_equal(as.vector(D %*% b), as.vector(as.matrix(ref)), tolerance = 1e-8, info = label)
        }
        same(design(m, newdata = nd), ref)
        same(design(m, newdata = other_levels(nd)), ref)
        same(design(m, other_levels(nd)), ref)
        same(design(m, newdata = other_levels(nd[1:2, ])), ref1)
        same(design(m, newdata = other_levels(nd), fallback = TRUE), ref)
        nd$f <- as.character(nd$f)
        nd$f[1L] <- "zz"
        expect_error(design(m, newdata = nd), "new level", info = label)
        expect_error(design(m, newdata = nd, fallback = TRUE), "new level", info = label)
    }
}

rhs <- "poly(x, 2) * f + ns(z, 3) + o + ch + lg"
form <- function(y, rhs. = rhs) as.formula(paste(y, "~", rhs.))
first_cut <- function(m, nd) m$zeta[1L] - qlogis(predict(m, nd, type = "probs")[, 1L])
no_intercept <- function(m) c(0, m$coefficients)

check_class("lm", function() lm(form("y"), d, contrasts = k))
check_class("aov", function() aov(form("y"), d, contrasts = k))
check_class("mlm", function() lm(form("cbind(y, z)", "poly(x, 2) * f + o + ch + lg"), d, contrasts = k))
check_class("glm", function() glm(form("y01"), binomial, d, contrasts = k))

if (requireNamespace("MASS", quietly = TRUE)) {
    check_class("rlm", function() MASS::rlm(form("y"), d, contrasts = k))
    check_class("negbin", function() MASS::glm.nb(form("yc"), d, contrasts = k))
    check_class("polr", function() MASS::polr(form("yo"), d), no_intercept, first_cut, arg = FALSE)
}
if (requireNamespace("nnet", quietly = TRUE)) {
    log_odds <- function(m, nd) {
        p <- predict(m, nd, type = "probs")
        log(p[, -1L] / p[, 1L])
    }
    # (model.matrix() of a multinom ignores its `contrasts` argument)
    multinom_matrix <- function(m) {
        model.matrix(terms(m), model.frame(m), contrasts.arg = m$contrasts)
    }
    check_class(
        "multinom",
        function() nnet::multinom(form("yn"), d, contrasts = k, trace = FALSE, maxit = 500, model = TRUE),
        function(m) t(coef(m)),
        log_odds,
        multinom_matrix
    )
    # (a response of two classes: one vector of coefficients; no model frame)
    check_class(
        "multinom",
        function() nnet::multinom(form("y01"), d, contrasts = k, trace = FALSE, maxit = 500),
        predicted = function(m, nd) qlogis(predict(m, nd, type = "probs")),
        matrix = NULL
    )
}

# nlme stores the levels of factors only, in their contrasts
if (requireNamespace("nlme", quietly = TRUE)) {
    noch <- "poly(x, 2) * f + ns(z, 3) + o"
    fixed <- function(m, nd) predict(m, nd, level = 0)
    check_class("gls", function() nlme::gls(form("y", noch), d), matrix = NULL, arg = FALSE)
    check_class(
        "lme",
        function() nlme::lme(form("y", noch), random = ~ 1 | g, data = d),
        nlme::fixef,
        fixed,
        NULL,
        arg = FALSE
    )
    if (requireNamespace("MASS", quietly = TRUE)) {
        check_class(
            "glmmPQL",
            function() MASS::glmmPQL(form("y01", noch), random = ~ 1 | g, family = binomial, data = d, verbose = FALSE),
            nlme::fixef,
            fixed,
            NULL,
            arg = FALSE
        )
    }
    for (v in c("ch", "lg")) {
        m <- nlme::gls(form("y", v), d)
        expect_error(design_matrix(m, newdata = d[1:6, ]), sprintf("levels and contrasts of `%s`,", v))
        expect_error(design_matrix(m, newdata = d[1:6, ], fallback = TRUE), sprintf("contrasts of `%s`,", v))
        m <- nlme::lme(form("y", v), random = ~ 1 | g, data = d)
        expect_error(design_matrix(m, newdata = d[1:6, ]), sprintf("levels and contrasts of `%s`,", v))
    }
}

if (requireNamespace("lme4", quietly = TRUE)) {
    mixed <- paste(rhs, "+ (1 | g)")
    fixed <- function(m, nd) predict(m, nd, re.form = NA)
    check_class("lmerMod", function() lme4::lmer(form("y", mixed), d, contrasts = k), lme4::fixef, fixed)
    check_class(
        "glmerMod",
        function() lme4::glmer(form("y01", mixed), d, binomial, contrasts = k, nAGQ = 0),
        lme4::fixef,
        fixed
    )
    if (requireNamespace("lmerTest", quietly = TRUE)) {
        check_class(
            "lmerModLmerTest",
            function() lmerTest::lmer(form("y", mixed), d, contrasts = k),
            lme4::fixef,
            fixed
        )
    }
    # a column that the fit dropped
    m <- quiet(lme4::lmer(y ~ x + I(2 * x) + f + (1 | g), d))
    expect_error(design_matrix(m), "not the coefficients of the fit (`I(2 * x)`)", fixed = TRUE)
    expect_error(design_matrix(m, newdata = d[1:5, ], fallback = TRUE), "not the coefficients of the fit")
}

if (requireNamespace("glmmTMB", quietly = TRUE)) {
    glmmTMB <- glmmTMB::glmmTMB
    fixed <- function(type) function(m, nd) predict(m, nd, type = type, re.form = NA)
    check_class(
        "glmmTMB",
        function() glmmTMB(form("y", mixed), d, contrasts = k),
        function(m) glmmTMB::fixef(m)$cond,
        fixed("link"),
        component = "cond"
    )
    # (predict() of glmmTMB stops for the contrasts of a variable that is in
    # another component only: the variables are in both)
    zi <- quiet(glmmTMB(yz ~ x + f + ch + (1 | g), d, ziformula = ~ poly(x, 2) * f + ch, dispformula = ~ poly(z, 2) + f,
                        family = glmmTMB::nbinom2()))
    for (comp in c("zi", "disp")) {
        b <- glmmTMB::fixef(zi)[[comp]]
        X <- design_matrix(zi, component = comp)
        M <- zi$obj$env$data[[c(zi = "Xzi", disp = "Xdisp")[[comp]]]]
        expect_identical(unname(as.matrix(X))[, ], unname(M)[, ], info = comp)
        expect_identical(colnames(X), names(b), info = comp)
        ref <- if (comp == "zi") {
            predict(zi, d[rows, ], type = "zlink", re.form = NA)
        } else {
            log(predict(zi, d[rows, ], type = "disp", re.form = NA))
        }
        new <- design_matrix(zi, newdata = other_levels(d[rows, ]), component = comp)
        expect_equal(as.vector(new %*% b), as.vector(ref), tolerance = 1e-8, info = comp)
    }
    m <- glmmTMB(y ~ x + (1 | g), d)
    expect_error(design_matrix(m, newdata = d[1:5, ], component = "zi"), "no fixed effects")
    m <- quiet(glmmTMB(y ~ s(x) + f + (1 | g), d))
    expect_error(design_matrix(m, newdata = d[1:5, ]), "smooth terms")
}

if (requireNamespace("ordinal", quietly = TRUE)) {
    check_class(
        "clm",
        function() ordinal::clm(form("yo"), data = d, contrasts = k),
        function(m) c(0, m$beta),
        function(m, nd) m$alpha[1L] - qlogis(predict(m, nd[names(nd) != "yo"], type = "prob")$fit[, 1L]),
        function(m) model.matrix(m)$X
    )
    m <- ordinal::clm(yo ~ x, scale = ~z, data = d)
    expect_error(design_matrix(m), "scale or nominal")
    m <- ordinal::clm(yo ~ x, nominal = ~lg, data = d)
    expect_error(design_matrix(m), "scale or nominal")
}

if (requireNamespace("survival", quietly = TRUE)) {
    Surv <- survival::Surv
    surv <- form("Surv(time, status)")
    centered <- function(m, nd) predict(m, nd, type = "lp", reference = "zero")
    lp <- function(m, nd) predict(m, nd, type = "lp")
    check_class("coxph", function() survival::coxph(surv, d), predicted = centered, matrix = NULL, arg = FALSE)
    # (with its model frame)
    check_class("coxph", function() survival::coxph(surv, d, model = TRUE), predicted = centered, arg = FALSE)
    check_class("survreg", function() survival::survreg(surv, d), predicted = lp, matrix = NULL, arg = FALSE)
    m <- survival::survreg(Surv(time, status) ~ x + survival::strata(f), d)
    expect_error(design_matrix(m, newdata = d[1:5, ]), "strata(f)`, so new data cannot be coded", fixed = TRUE)
}

if (requireNamespace("survey", quietly = TRUE)) {
    weighted <- function() survey::svydesign(~1, data = d, weights = ~z)
    # (it evaluates its call where `k` is not visible: give the value)
    svyglm <- function(formula) do.call(survey::svyglm, list(formula, weighted(), contrasts = k))
    # (predict.svyglm() computes poly() again on the new data: compare with
    # the linear predictor of the same rows in the fit)
    check_class(
        "svyglm",
        function() svyglm(form("y")),
        predicted = function(m, nd) m$linear.predictors[match(rownames(nd), rownames(d))]
    )
    check_class(
        "svyglm",
        function() svyglm(form("y", "x * f + o + ch + lg")),
        predicted = function(m, nd) as.numeric(predict(m, nd))
    )
    check_class("svyolr", function() survey::svyolr(form("yo"), weighted()), no_intercept, first_cut, NULL, arg = FALSE)
    if (requireNamespace("survival", quietly = TRUE)) {
        check_class("svycoxph", function() survey::svycoxph(surv, weighted()), predicted = centered, arg = FALSE)
        check_class("svysurvreg", function() survey::svysurvreg(surv, weighted()), predicted = lp, arg = FALSE)
    }
}

if (requireNamespace("betareg", quietly = TRUE)) {
    check_class(
        "betareg",
        function() betareg::betareg(yb ~ poly(x, 2) * f + ns(z, 3) + o + ch + lg | x + f, d),
        function(m) m$coefficients$mean,
        function(m, nd) predict(m, nd, type = "link"),
        arg = FALSE,
        component = "mean"
    )
    check_class(
        "betareg",
        function() betareg::betareg(yb ~ x | poly(x, 2) * f + ch + lg, d),
        function(m) m$coefficients$precision,
        function(m, nd) m$link$precision$linkfun(predict(m, nd, type = "precision")),
        function(m) model.matrix(m, model = "precision"),
        arg = FALSE,
        component = "precision"
    )
}

if (requireNamespace("estimatr", quietly = TRUE)) {
    check_class("lm_robust", function() estimatr::lm_robust(form("y"), d), matrix = NULL, arg = FALSE)
    m <- estimatr::lm_robust(y ~ x + f, d, fixed_effects = ~g)
    expect_error(design_matrix(m, newdata = d[1:5, ]), "levels and contrasts of `f`,")
    m <- estimatr::lm_robust(y ~ x, d, fixed_effects = ~g)
    expect_error(design_matrix(m, newdata = d[1:5, ]), "not the coefficients of the fit")
}
# (predict() of these classes computes poly() again on the new data: see
# test_parts.R for poly())
iv <- y ~ x * f + log(z) + o + ch + lg | zi * f + log(z) + o + ch + lg
regressors <- function(m) model.matrix(m, component = "regressors")
if (requireNamespace("estimatr", quietly = TRUE)) {
    check_class("iv_robust", function() estimatr::iv_robust(iv, d), matrix = NULL, arg = FALSE)
}
if (requireNamespace("ivreg", quietly = TRUE)) {
    check_class("ivreg", function() ivreg::ivreg(iv, data = d, contrasts = k), matrix = regressors)
}
if (requireNamespace("AER", quietly = TRUE)) {
    check_class("ivreg", function() AER::ivreg(iv, data = d, contrasts = k), matrix = regressors)
}

if (requireNamespace("pscl", quietly = TRUE)) {
    long <- yz ~ x * f + log(z) + o + ch + lg | x + f
    short <- yz ~ x | z * f + ch + lg
    count <- function(m) m$coefficients$count
    zero <- function(m) m$coefficients$zero
    log_count <- function(m, nd) log(predict(m, nd, type = "count"))
    zero_matrix <- function(m) model.matrix(m, model = "zero")
    check_class("zeroinfl", function() pscl::zeroinfl(long, d), count, log_count, arg = FALSE, component = "count")
    check_class(
        "zeroinfl",
        function() pscl::zeroinfl(short, d),
        zero,
        function(m, nd) qlogis(predict(m, nd, type = "zero")),
        zero_matrix,
        arg = FALSE,
        component = "zero"
    )
    check_class("hurdle", function() pscl::hurdle(long, d), count, log_count, arg = FALSE, component = "count")
    check_class(
        "hurdle",
        function() pscl::hurdle(short, d),
        zero,
        function(m, nd) qlogis(1 - predict(m, nd, type = "prob")[, 1L]),
        zero_matrix,
        arg = FALSE,
        component = "zero"
    )
}

# every method of the package is tested here (when its package is installed)
methods <- sub("^design_parts[.]", "", grep("^design_parts[.]", ls(asNamespace("XtX")), value = TRUE))
packages <- c("MASS", "nnet", "nlme", "lme4", "lmerTest", "glmmTMB", "ordinal", "survival", "survey", "betareg",
              "estimatr", "ivreg", "AER", "pscl")
if (all(vapply(packages, requireNamespace, NA, quietly = TRUE))) {
    expect_identical(sort(tested), sort(methods))
}
expect_true(all(tested %in% methods))

# any other class is an error that names the class and both remedies, by
# every route, whatever it inherits from
# (mgcv sets the number of OpenMP threads of the whole process, one by default:
# without `nthreads`, the next files of this process would test one thread)
unsupported <- list(
    child = structure(lm(y ~ x, d), class = c("child", "lm")),
    unknown = structure(list(terms = terms(y ~ x), xlevels = NULL, contrasts = NULL), class = "unknown"),
    mgcv = if (requireNamespace("mgcv", quietly = TRUE)) {
        mgcv::gam(y ~ s(x) + f, data = d, control = list(nthreads = XtX:::xtx_max_threads()))
    },
    fixest = if (requireNamespace("fixest", quietly = TRUE)) fixest::feols(y ~ x + f, d)
)
for (m in Filter(Negate(is.null), unsupported)) {
    routes <- list(
        function(...) design_matrix(m, ...),
        function(...) design_matrix(m, d[1:5, ], ...),
        function(...) design_matrix(m, newdata = d[1:5, ], ...)
    )
    for (route in routes) {
        for (args in list(list(), list(fallback = TRUE), list(output = "matrix"))) {
            msg <- tryCatch(do.call(route, args), error = conditionMessage)
            expect_true(is.character(msg) && grepl(sprintf("class \"%s\" are not supported", class(m)[1L]), msg))
            expect_true(grepl("design_matrix(design_matrix(formula, train), new)", msg, fixed = TRUE))
            expect_true(grepl(sprintf("design_parts.%s()", class(m)[1L]), msg, fixed = TRUE))
        }
    }
    expect_error(design_matrix(m, output = "plan"), "are not supported")
}
expect_error(design_matrix(lm(y ~ f, d), xlev = list(f = c("a", "b", "c"))), "apply only to a formula")

# and on remote data, where the design of a supported model is that of memory
if (requireNamespace("duckdb", quietly = TRUE) && requireNamespace("DBI", quietly = TRUE)) {
    con <- DBI::dbConnect(duckdb::duckdb(config = list(threads = "1")))
    nd <- d[rows, c("x", "f", "ch", "lg")]
    nd$f <- as.character(nd$f)
    DBI::dbWriteTable(con, "nd", nd)
    for (m in Filter(Negate(is.null), unsupported)) {
        expect_error(design_matrix(m, con, table = "nd"), "are not supported")
        expect_error(design_matrix(m, newdata = con, table = "nd", fallback = TRUE), "are not supported")
    }
    m <- lm(y ~ x * f + ch + lg, d)
    expect_equal(as.vector(as.matrix(design_matrix(m, con, table = "nd") %*% coef(m))), as.vector(predict(m, nd)))
    if (requireNamespace("nlme", quietly = TRUE)) {
        for (v in c("ch", "lg")) {
            m <- nlme::gls(form("y", v), d)
            expect_error(crossprod(design_matrix(m, con, table = "nd")), sprintf("levels and contrasts of `%s`,", v))
        }
    }
    if (requireNamespace("estimatr", quietly = TRUE)) {
        m <- estimatr::lm_robust(y ~ x, d, fixed_effects = ~g)
        expect_error(crossprod(design_matrix(m, con, table = "nd")), "not the coefficients of the fit")
    }
    DBI::dbDisconnect(con, shutdown = TRUE)
}

# a method for a class of one's own (the example of ?design_parts), alone and
# in a class that inherits from it
toy <- function(formula, data) {
    frame <- model.frame(formula, data)
    X <- model.matrix(terms(frame), frame)
    structure(
        list(
            terms = terms(frame),
            levels = .getXlevels(terms(frame), frame),
            contrasts = attr(X, "contrasts"),
            beta = qr.coef(qr(X), model.response(frame))
        ),
        class = "xtx_toy"
    )
}
design_parts.xtx_toy <- function(model, ...) {
    list(terms = model$terms, xlevels = model$levels, contrasts = model$contrasts, columns = names(model$beta))
}
.S3method("design_parts", "xtx_toy", design_parts.xtx_toy)
m <- toy(form("y"), d)
ref <- predict(lm(form("y"), d), d[rows, ])
expect_equal(as.vector(design_matrix(m, newdata = other_levels(d[rows, ])) %*% m$beta), as.vector(ref))
class(m) <- c("xtx_toy2", "xtx_toy")
expect_error(design_matrix(m, newdata = d[rows, ]), "class \"xtx_toy2\" are not supported")
class(m) <- "xtx_toy"
# a method that forgets the levels, the contrasts, or a column
for (part in c("levels", "contrasts")) {
    bad <- m
    bad[[part]]$f <- NULL
    expect_error(design_matrix(bad, newdata = d[rows, ]), "levels and contrasts of `f`,")
}
bad <- m
bad$beta <- bad$beta[-2L]
expect_error(design_matrix(bad, newdata = d[rows, ]), "not the coefficients of the fit")
