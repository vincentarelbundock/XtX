xtx_statements <- function(code, head_of, bind) {
    if (head_of(code) != "{") return(code)
    if (length(code) < 2L) stop("Expected a final expression.")
    for (i in seq_len(length(code) - 2L)) {
        stmt <- code[[i + 1L]]
        if (!head_of(stmt) %in% c("<-", "=") || length(stmt) != 3L || !is.symbol(stmt[[2L]])) {
            stop("Only simple local assignments may precede the result.")
        }
        bind(as.character(stmt[[2L]]), stmt[[3L]])
    }
    code[[length(code)]]
}

## Inspect binding locations before reading values. Attached Matrix
## supplies standard S4 generics for several otherwise base operations.
xtx_trusted_binding <- function(name, e) {
    if (identical(e, emptyenv()) || bindingIsActive(name, e)) return(FALSE)
    if (identical(e, baseenv()) || identical(e, asNamespace("base"))) return(TRUE)
    for (package in if (name == "plogis") "stats" else c("Matrix", "XtX")) {
        attached <- paste0("package:", package)
        if (identical(e, asNamespace(package)) ||
            (attached %in% search() && identical(e, as.environment(attached)))) return(TRUE)
    }
    FALSE
}

xtx_recipe_names <- function(x) is.character(x) && !is.object(x) && is.null(dim(x)) && !anyNA(x)

xtx_row_plan <- function(fun, designs, coefficients, fixed, rows, sources = NULL) {
    if (!length(designs) || !xtx_recipe_names(designs)) stop("Declare design names.")
    if (!is.null(coefficients) && !xtx_recipe_names(coefficients)) stop("Declare coefficient names or NULL.")
    if (!is.null(fixed) && !xtx_recipe_names(fixed)) stop("Declare fixed input names.")
    if (!xtx_recipe_names(rows)) stop("Declare row inputs with a character vector of names.")
    if ("outputs" %in% c(coefficients, rows)) stop("The name 'outputs' is reserved for output selection.")
    code <- xtx_recipe_function(fun, coefficients, c(fixed, rows), designs, sources)
    code$design_names <- designs
    code$coefficients <- coefficients
    code$fixed <- fixed
    code$rows <- rows
    code
}

## Inspect syntax only. Neither call the supplied function nor look up its
## values. Input and assignment names are the entire row vocabulary.
xtx_recipe_function <- function(fun, coefficient, columns, designs = "X", sources = NULL) {
    valid <- function(x) all(grepl("^[A-Za-z_][A-Za-z_0-9]{0,62}$", x, useBytes = TRUE))
    inputs <- c(designs, coefficient, columns)
    if (!valid(inputs) || anyDuplicated(inputs)) stop("Declare distinct ASCII input names of 1 to 63 bytes.")
    if (typeof(fun) != "closure" || is.object(fun)) stop("Expected an ordinary R function.")
    args <- formals(fun)
    if (length(args) != length(inputs) || !setequal(names(args), inputs) ||
        !all(vapply(seq_along(args), function(i) identical(args[[i]], quote(expr = )), TRUE))) {
        stop("Required function arguments must be exactly ", paste(inputs, collapse = ", "), " without defaults or dots.")
    }

    unary <- c("-" = "negative", exp = "exp", log = "log", log1p = "log1p", expm1 = "expm1",
               sqrt = "sqrt", abs = "absolute", plogis = "stable_expit")
    binary <- c("+" = "add", "-" = "subtract", "*" = "multiply", "/" = "divide", "<" = "less", pmax = "maximum")
    allowed <- c(names(unary), names(binary), "(", "{", "<-", "=", "drop", "as.vector",
                 "%*%", "return", "list", "sum", "crossprod")
    ## External inputs have negative indices, then literals in order of use.
    ids <- -seq_along(inputs)
    ## Grouped names pointing to the same inner slot denote one table.
    ## Give them the first formal's reference before lowering the outer products.
    if (!is.null(sources)) ids[seq_along(designs)] <- -match(sources, sources)
    X <- ids[seq_along(designs)]
    b <- ids[length(X) + seq_along(coefficient)]
    bindings <- setNames(as.list(ids[c(seq_along(X), length(X) + length(b) + seq_along(columns))]), c(designs, columns))
    constants <- records <- list()
    shared <- new.env(parent = emptyenv())
    checked <- character()
    head_of <- function(x) {
        if (!is.call(x) || is.object(x) || !is.symbol(x[[1L]])) stop("Expected a direct call to a supported function.")
        name <- as.character(x[[1L]])
        if (!name %in% allowed) stop("Unsupported call or control flow: ", name, ".")
        if (name != "list" && !is.null(names(x))) stop("Use positional arguments for ", name, ".")
        if (name %in% inputs || !is.null(bindings[[name]])) stop("Masked function: ", name, ".")
        if (!name %in% checked) {
            ## Existence checks never force a promise or read an active
            ## binding. Only accept the original binding in a trusted frame.
            e <- environment(fun)
            while (!identical(e, emptyenv()) && !exists(name, e, inherits = FALSE)) e <- parent.env(e)
            if (!xtx_trusted_binding(name, e)) {
                stop("Masked or unavailable function: ", name, ".")
            }
            checked <<- c(checked, name)
        }
        name
    }

    projected <- logical(length(coefficient))
    emit <- function(kind, ...) {
        record <- c(the$plan$kind[[kind]], ...)
        key <- paste(record, collapse = " ")
        if (!is.null(shared[[key]])) return(shared[[key]])
        id <- length(records)
        shared[[key]] <- id
        records[[id + 1L]] <<- record
        id
    }
    row <- function(x) {
        if (is.object(x)) stop("Objects are not row expressions.")
        if (is.symbol(x)) {
            key <- as.character(x)
            if (is.null(bindings[[key]])) stop("Undeclared row input or forward reference: ", key, ".")
            return(bindings[[key]])
        }
        if ((is.integer(x) || is.double(x)) && length(x) == 1L && is.null(attributes(x))) {
            if (!is.finite(x)) stop("Expected a finite numeric literal.")
            value <- as.double(x)
            ## Keep positive and negative zero distinct.
            for (i in seq_along(constants)) {
                if (identical(constants[[i]], value, num.eq = FALSE)) return(-length(inputs) - i)
            }
            constants[[length(constants) + 1L]] <<- value
            return(-length(inputs) - length(constants))
        }
        op <- head_of(x)
        if (length(x) == 2L) {
            if (op == "(") return(row(x[[2L]]))
            if (op %in% names(unary)) return(emit(unary[[op]], row(x[[2L]])))
            if (op %in% c("as.vector", "drop")) {
                m <- x[[2L]]
                if (head_of(m) == "%*%" && length(m) == 3L && is.symbol(m[[2L]]) && is.symbol(m[[3L]])) {
                    j <- match(as.character(m[[2L]]), designs)
                    k <- match(as.character(m[[3L]]), coefficient)
                    if (is.na(j) || is.na(k)) {
                        stop("Expected a design and its declared coefficient vector.")
                    }
                    projected[k] <<- TRUE
                    return(emit("product", X[[j]], b[[k]]))
                }
            }
        }
        if (length(x) == 3L && op %in% names(binary)) return(emit(binary[[op]], row(x[[2L]]), row(x[[3L]])))
        stop("Unsupported row expression or wrong argument count for ", op, ".")
    }

    code <- xtx_statements(body(fun), head_of, function(key, rhs) {
        if (!valid(key) || key %in% inputs || !is.null(bindings[[key]])) stop("Invalid or duplicate name: ", key, ".")
        slot <- row(rhs)
        bindings[[key]] <<- slot
    })
    if (head_of(code) == "return" && length(code) == 2L) code <- code[[2L]]
    if (head_of(code) != "list") stop("Return a named list of reductions.")
    labels <- names(code)[-1L]
    if (!length(labels) || !valid(labels) || anyDuplicated(labels)) {
        stop("Return a list of distinct, named reductions using ASCII names of 1 to 63 bytes.")
    }
    outputs <- integer(length(labels))
    for (i in seq_along(labels)) {
        z <- code[[i + 1L]]
        op <- head_of(z)
        outputs[i] <- if (op == "sum" && length(z) == 2L) {
            emit("sum", row(z[[2L]]))
        } else if (op == "crossprod" && length(z) %in% 2:3 && is.symbol(z[[2L]]) && as.character(z[[2L]]) %in% designs) {
            left <- row(z[[2L]])
            emit("cross", left, if (length(z) == 2L) left else row(z[[3L]]))
        } else stop("Expected a sum or a cross-product for ", labels[i], ".")
    }
    if (!all(projected)) stop("Expected a projection for each declared coefficient vector.")
    type <- the$plan$type
    about <- c(rep.int(type[["design"]], length(X)), rep.int(type[["vector"]], length(b) + length(columns)),
               rep.int(type[["scalar"]], length(constants)))
    plan <- .Call(C_xtx_graph_plan, as.integer(unlist(records)), as.integer(about))
    code <- xtx_row_code(plan[[1L]])
    if (is.null(sources)) code$layouts <- plan[[3L]]
    slots <- plan[[2L]][outputs + 1L] + 1L
    if (anyNA(slots) || any(slots < 1L | slots > ncol(code$results))) stop("Invalid result slot.")
    code$outputs <- setNames(slots, labels)
    code$constants <- constants
    code
}

## The second function sees one row per group. Its inputs refer to the
## first function's reductions by name, irrespective of declaration order.
xtx_group_products <- function(fun, inner) {
    if (!is.function(fun)) stop("Supply a function for then.")
    args <- names(formals(fun))
    ids <- inner$outputs[args]
    if (anyNA(ids) || any(inner$results[3L, ids] >= 0L)) stop("Use grouped scores or sums as inputs to then.")
    code <- xtx_row_plan(fun, args, character(), character(), character(), sources = ids)
    if (any(code$results[2:3, ] < 0L) || length(code$columns) ||
        any(code$ops[seq.int(1L, length(code$ops), 3L)] != the$plan$kind[["unit"]])) {
        stop("Only unweighted cross-products are supported in then.")
    }
    code$inputs <- ids[-code$designs]
    code
}
