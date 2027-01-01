#' Support the fitted models of a class
#'
#' `design_parts()` extracts from a fitted model the pieces that
#' [design_matrix()] needs to build the model matrix of new data as the fit
#' did: the terms, the levels of the factors, the contrasts and the names of
#' the columns. A package, or a user, supports a class of models with a method.
#'
#' `design_matrix(fit)` and `design_matrix(fit, newdata = )` accept only a model
#' whose class has a method, that is, the first element of `class(fit)`. A
#' method for a class that the model inherits from does not count: a model of
#' class `c("gam", "glm", "lm")` has other columns than a `glm`. Any other
#' model is an error, also with `fallback = TRUE` and for remote data. Without a
#' method, use the design of the training data:
#' `design_matrix(design_matrix(formula, train), new)`.
#'
#' 'XtX' has methods for:
#' * \pkg{stats}: `lm`, `mlm`, `aov`, `glm`;
#' * \pkg{MASS}: `rlm`, `negbin` (`glm.nb()`), `polr`, `glmmPQL`; \pkg{nnet}: `multinom`;
#' * \pkg{nlme}: `lme`, `gls`;
#' * \pkg{lme4}: `lmerMod`, `glmerMod`; \pkg{lmerTest}: `lmerModLmerTest`; \pkg{glmmTMB}: `glmmTMB`;
#' * \pkg{ordinal}: `clm`; \pkg{survival}: `coxph`, `survreg`;
#' * \pkg{survey}: `svyglm`, `svyolr`, `svycoxph`, `svysurvreg`;
#' * \pkg{betareg}: `betareg`; \pkg{pscl}: `zeroinfl`, `hurdle`;
#' * \pkg{estimatr}: `lm_robust`, `iv_robust`; \pkg{ivreg} and \pkg{AER}: `ivreg`.
#'
#' Some fits of these classes are errors, because the model does not store what
#' new data needs, or has columns that a formula does not give: character and
#' logical variables with \pkg{nlme}, smooth terms with `glmmTMB`, scale or
#' nominal effects with `clm`, `fixed_effects` with \pkg{estimatr}, `strata()` with
#' `survreg`, and columns that \pkg{lme4}, \pkg{glmmTMB} or `polr()` dropped.
#'
#' Models with several linear predictors have an argument `component`:
#' `"mean"` or `"precision"` for `betareg`; `"count"` or `"zero"` for
#' `zeroinfl` and `hurdle`; `"cond"`, `"zi"` or `"disp"` for `glmmTMB`. For
#' instrumental-variable models (`ivreg`, `iv_robust`), the parts are those of
#' the regressors; for mixed models, those of the fixed effects. For `coxph`,
#' `strata()` and `cluster()` terms are removed and the intercept column is
#' dropped, as in `model.matrix()` for these models. An offset is not part of
#' the design.
#'
#' @section Writing a method:
#' Register the method with `S3method(XtX::design_parts, <class>)` in the
#' NAMESPACE of a package that suggests \pkg{XtX}, or with [.S3method()] in a
#' script. It returns a list with elements:
#' * `terms`: a `terms` object, with the response or without. Its
#'   `"predvars"` attribute must keep the parameters of data-dependent
#'   transformations such as [stats::poly()], [splines::ns()] or [scale()],
#'   as the `terms` of a model frame do; its environment is where the
#'   variables and functions of the formula are looked up.
#' * `xlevels`: a named list of character vectors, the levels of each factor
#'   and character variable in the fit (as in the `xlev` argument of
#'   [stats::model.frame()]). Levels of variables that are not in `terms` are
#'   ignored.
#' * `contrasts`: a named list as in the `contrasts.arg` argument of
#'   [stats::model.matrix()] (contrast names or matrices), with those of each
#'   factor, character and logical variable in the fit.
#' * `columns`: the names of the columns of the fit, in order, usually those of
#'   its coefficients. Optional, but give it: a design with other names is
#'   then an error.
#' * `drop_intercept` (optional): `TRUE` removes the intercept column after
#'   the matrix is built, so that the factors are still coded as in a model
#'   with an intercept (as `model.matrix()` does for `coxph`).
#'
#' By returning them, the method guarantees that for each model of its class
#' the design of any new data, times the coefficients, is the linear predictor
#' of the model. It reads the pieces from the fitted object, never from new
#' data, from `options("contrasts")`, or from a data set that may have changed since the
#' fit, and it calls [stop()] for the models of the class for which it cannot.
#' New data with a variable whose levels or contrasts are missing from the
#' list is an error.
#'
#' @param model A fitted model.
#' @param component For models with several linear predictors, which one.
#' @param ... Passed to methods.
#' @return A list with elements `terms`, `xlevels` and `contrasts`, and
#'   optionally `columns` and `drop_intercept` (see *Writing a method*).
#' @seealso [design_matrix()], which compiles these pieces into a reusable
#'   plan.
#' @examples
#' fit <- lm(mpg ~ poly(hp, 2) + factor(cyl), data = mtcars)
#' parts <- design_parts(fit)
#' names(parts)
#' parts$xlevels
#'
#' # a method for a new class: a fit that stores its terms, levels and contrasts
#' toy <- function(formula, data) {
#'     frame <- model.frame(formula, data)
#'     X <- model.matrix(terms(frame), frame)
#'     structure(list(terms = terms(frame), levels = .getXlevels(terms(frame), frame),
#'                    contrasts = attr(X, "contrasts"),
#'                    beta = qr.coef(qr(X), model.response(frame))),
#'               class = "toyfit")
#' }
#' design_parts.toyfit <- function(model, ...) {
#'     list(terms = model$terms, xlevels = model$levels, contrasts = model$contrasts,
#'          columns = names(model$beta))
#' }
#' .S3method("design_parts", "toyfit", design_parts.toyfit)
#' fit <- toy(mpg ~ wt + factor(gear), mtcars)
#' design_matrix(fit, newdata = head(mtcars)) %*% fit$beta
#' @export
design_parts <- function(model, ...) {
    cl <- class(model)[1L]
    ## (where UseMethod() looks, but for this class only)
    name <- paste0("design_parts.", cl)
    registered <- topenv()[[".__S3MethodsTable__."]]
    if (is.null(get0(name, parent.frame(), mode = "function")) && is.null(registered[[name]])) {
        stop(
            sprintf("Models of class \"%s\" are not supported: XtX cannot be certain of the columns of their design. ", cl),
            "Apply the design of the training data, design_matrix(design_matrix(formula, train), new), ",
            sprintf("or write a method for the class, design_parts.%s() (see ?design_parts).", cl),
            call. = FALSE
        )
    }
    UseMethod("design_parts")
}

## The pieces a model stores, read with `[[` (no partial matching).
xtx_parts <- function(terms, xlevels, contrasts, columns, drop_intercept = FALSE) {
    if (!inherits(terms, "terms")) {
        stop("The model does not store a terms object.", call. = FALSE)
    }
    list(terms = terms, xlevels = xlevels, contrasts = contrasts, columns = columns, drop_intercept = drop_intercept)
}

## New data can be coded as in the fit only with the levels and the contrasts
## of the fit: those of the new data, or of options("contrasts"), would give
## other columns, or the same ones with another meaning. `mf`: the model
## frame of the new data, whose first columns are the variables of `plan`.
xtx_check_levels <- function(plan, mf) {
    fac <- attr(plan$terms, "factors")
    if (!length(fac)) {
        return(invisible())
    }
    v <- names(mf)[which(rowSums(fac) > 0)]
    coded <- vapply(v, function(nm) is.factor(mf[[nm]]) || is.character(mf[[nm]]), NA)
    logical <- vapply(v, function(nm) is.logical(mf[[nm]]), NA)
    lost <- v[coded & !v %in% names(plan$xlevels) | (coded | logical) & !v %in% names(plan$contrasts)]
    if (length(lost)) {
        xtx_stop_levels(lost)
    }
}

xtx_stop_levels <- function(names) {
    stop(
        "The model does not store the levels and contrasts of ",
        paste0("`", names, "`", collapse = ", "),
        ", so new data cannot be coded as in the fit. Apply the design of the training data instead: ",
        "design_matrix(design_matrix(formula, train), new).",
        call. = FALSE
    )
}

## The columns of a design `d` of the plan of a model are those of the fit.
xtx_check_columns <- function(plan, d) {
    expected <- plan$model$columns
    if (is.null(expected)) {
        return(invisible())
    }
    ## (not colnames(d), which makes the names of the rows too)
    columns <- if (identical(d$path, "dense")) colnames(d$dense) else xtx_layout(d)$xnames
    if (!identical(as.character(columns), as.character(expected))) {
        differ <- c(setdiff(columns, expected), setdiff(expected, columns))
        stop(
            "XtX cannot build the design of this model: its columns are not the coefficients of the fit",
            if (length(differ)) paste0(" (", paste0("`", utils::head(differ, 5L), "`", collapse = ", "), ")"),
            ". Apply the design of the training data instead: design_matrix(design_matrix(formula, train), new).",
            call. = FALSE
        )
    }
}

## Some models store the terms of a component without the "predvars" that
## keep the parameters of transformations such as poly(); their predict()
## methods build the model frame from the full terms instead. Copy the
## predvars of the full terms to the variables of the component.
xtx_inherit_predvars <- function(tt, full) {
    if (
        !inherits(tt, "terms") ||
            !is.null(attr(tt, "predvars")) ||
            !inherits(full, "terms") ||
            is.null(attr(full, "predvars"))
    ) {
        return(tt)
    }
    vars <- as.list(attr(tt, "variables"))[-1L]
    fvars <- vapply(as.list(attr(full, "variables"))[-1L], deparse2, "")
    fpred <- as.list(attr(full, "predvars"))[-1L]
    idx <- match(vapply(vars, deparse2, ""), fvars)
    if (anyNA(idx)) {
        stop("Could not match the variables of the model component to those ", "of the full model.", call. = FALSE)
    }
    attr(tt, "predvars") <- as.call(c(list(as.name("list")), fpred[idx]))
    tt
}

## The names of the coefficients, one per column of the design.
xtx_coef_names <- function(model, coefs = model[["coefficients"]]) {
    if (is.matrix(coefs)) rownames(coefs) else names(coefs)
}

## Models that store `terms`, `xlevels` and `contrasts`, which their
## predict() methods use, and one coefficient per column. `intercept`: the
## name of an intercept column that has no coefficient of its own (the cut
## points take its place).
xtx_parts_stored <- function(model, intercept = NULL, columns = c(intercept, xtx_coef_names(model))) {
    xtx_parts(model[["terms"]], model[["xlevels"]], model[["contrasts"]], columns)
}

## One method for each class that test_parts.R checks against model.matrix()
## and predict(): a class is never supported because it inherits from another.

#' @exportS3Method
design_parts.lm <- function(model, ...) xtx_parts_stored(model)

#' @exportS3Method
design_parts.mlm <- design_parts.lm

#' @exportS3Method
design_parts.aov <- design_parts.lm

#' @exportS3Method
design_parts.glm <- design_parts.lm

#' @exportS3Method
design_parts.rlm <- design_parts.lm

#' @exportS3Method
design_parts.negbin <- design_parts.lm

#' @exportS3Method
design_parts.svyglm <- design_parts.lm

#' @exportS3Method
design_parts.survreg <- design_parts.lm

#' @exportS3Method
design_parts.svysurvreg <- design_parts.lm

#' @exportS3Method
design_parts.lm_robust <- design_parts.lm

#' @exportS3Method
design_parts.polr <- function(model, ...) xtx_parts_stored(model, "(Intercept)")

#' @exportS3Method
design_parts.svyolr <- design_parts.polr

#' @exportS3Method
design_parts.multinom <- function(model, ...) xtx_parts_stored(model, columns = model[["vcoefnames"]])

#' @exportS3Method
design_parts.clm <- function(model, ...) {
    if (!is.null(model[["S.terms"]]) || !is.null(model[["nom.terms"]])) {
        stop("clm models with scale or nominal effects are not supported.", call. = FALSE)
    }
    xtx_parts_stored(model, columns = c("(Intercept)", names(model[["beta"]])))
}

#' @exportS3Method
design_parts.iv_robust <- function(model, ...) {
    ## terms() folds the instruments into the formula; the regressors have
    ## their own terms, which predict.iv_robust() uses
    tt <- xtx_inherit_predvars(model[["terms_regressors"]], model[["terms"]])
    xtx_parts(tt, model[["xlevels"]], model[["contrasts"]], xtx_coef_names(model))
}

#' @exportS3Method
design_parts.ivreg <- function(model, ...) {
    ## as predict.ivreg() in ivreg and AER, except that the parameters of
    ## transformations such as poly() are those of the training data: ivreg
    ## keeps them only in the terms of the stored model frame
    full <- attr(model[["model"]], "terms")
    if (is.null(attr(full, "predvars"))) {
        full <- model[["terms"]][["full"]]
    }
    tt <- xtx_inherit_predvars(model[["terms"]][["regressors"]], full)
    xtx_parts(tt, model[["levels"]], model[["contrasts"]][["regressors"]], xtx_coef_names(model))
}

#' @exportS3Method
design_parts.coxph <- function(model, ...) {
    ## as survival's model.matrix.coxph(): cluster() terms, and strata()
    ## terms that do not interact with others, are removed before the matrix
    ## is built, and the intercept column is dropped after
    tt <- model[["terms"]]
    if (!inherits(tt, "terms")) {
        stop("The model does not store a terms object.", call. = FALSE)
    }
    tx <- stats::delete.response(tt)
    specials <- attr(tx, "specials")
    drop <- integer()
    if (length(specials$cluster)) {
        drop <- survival::untangle.specials(tx, "cluster")$terms
    }
    if (length(specials$strata)) {
        st <- survival::untangle.specials(tx, "strata", 1)
        fac <- attr(tx, "factors")
        ord <- attr(tx, "order")
        interacts <- any(vapply(st$vars, function(v) any(ord[fac[v, ] > 0] > 1), NA))
        if (interacts) {
            stop("coxph models whose strata() terms interact with other ", "terms are not supported.", call. = FALSE)
        }
        drop <- c(drop, st$terms)
    }
    if (length(drop)) {
        tt <- tt[-drop]
    }
    xtx_parts(tt, model[["xlevels"]], model[["contrasts"]], xtx_coef_names(model), drop_intercept = TRUE)
}

#' @exportS3Method
design_parts.svycoxph <- design_parts.coxph

#' @exportS3Method
design_parts.gls <- function(model, ...) {
    ## as nlme's predict.lme() and predict.gls(): the levels are the row
    ## names of the stored contrast matrices. nlme stores none for character
    ## and logical variables: new data with these is an error.
    contrasts <- model[["contrasts"]]
    coefs <- model[["coefficients"]]
    columns <- names(if (is.list(coefs)) coefs[["fixed"]] else coefs)
    xtx_parts(model[["terms"]], lapply(contrasts, rownames), contrasts, columns)
}

#' @exportS3Method
design_parts.lme <- design_parts.gls

#' @exportS3Method
design_parts.glmmPQL <- design_parts.gls

#' @exportS3Method
design_parts.lmerMod <- function(model, ...) {
    ## lme4 stores the levels in the model frame, and the contrasts with the
    ## matrix of the fixed effects
    tt <- stats::terms(model, fixed.only = TRUE)
    X <- stats::model.matrix(model)
    xtx_parts(tt, stats::.getXlevels(tt, stats::model.frame(model)), attr(X, "contrasts"), colnames(X))
}

#' @exportS3Method
design_parts.glmerMod <- design_parts.lmerMod

#' @exportS3Method
design_parts.lmerModLmerTest <- design_parts.lmerMod

#' @rdname design_parts
#' @exportS3Method
design_parts.glmmTMB <- function(model, component = c("cond", "zi", "disp"), ...) {
    component <- match.arg(component)
    info <- model[["modelInfo"]]
    tt <- info[["terms"]][[component]][["fixed"]]
    if (!inherits(tt, "terms")) {
        stop(sprintf("The model has no fixed effects for component \"%s\".", component), call. = FALSE)
    }
    if (length(info[["reTrms"]][[component]][["smooth_info"]])) {
        stop("glmmTMB models with smooth terms are not supported.", call. = FALSE)
    }
    ## the matrix that the model was fit with has the contrasts
    X <- model[["obj"]][["env"]][["data"]][[c(cond = "X", zi = "Xzi", disp = "Xdisp")[[component]]]]
    if (is.null(X)) {
        stop("The model does not store the matrix of its fixed effects.", call. = FALSE)
    }
    xtx_parts(tt, stats::.getXlevels(tt, model[["frame"]]), attr(X, "contrasts"), colnames(X))
}

#' @rdname design_parts
#' @exportS3Method
design_parts.betareg <- function(model, component = c("mean", "precision"), ...) {
    component <- match.arg(component)
    xtx_parts(
        model[["terms"]][[component]],
        model[["levels"]][[component]],
        model[["contrasts"]][[component]],
        names(model[["coefficients"]][[component]])
    )
}

#' @rdname design_parts
#' @exportS3Method
design_parts.zeroinfl <- function(model, component = c("count", "zero"), ...) {
    ## as predict.zeroinfl() and predict.hurdle(): one set of levels, for
    ## all the variables of the model
    component <- match.arg(component)
    tt <- xtx_inherit_predvars(model[["terms"]][[component]], model[["terms"]][["full"]])
    xtx_parts(
        tt,
        model[["levels"]],
        model[["contrasts"]][[component]],
        names(model[["coefficients"]][[component]])
    )
}

#' @rdname design_parts
#' @exportS3Method
design_parts.hurdle <- design_parts.zeroinfl
