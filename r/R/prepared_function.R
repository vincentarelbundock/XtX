## Inspect syntax only. Neither call the supplied function nor look up its
## values. Input and assignment names are the entire row vocabulary.
xtx_recipe_function <- function(fun, coefficient, columns) {
    valid <- function(x) all(grepl("^[A-Za-z_][A-Za-z_0-9]{0,62}$", x, useBytes = TRUE))
    inputs <- c("X", coefficient, columns)
    if (!valid(inputs) || anyDuplicated(inputs)) stop("Declare distinct ASCII input names of 1 to 63 bytes.")
    if (typeof(fun) != "closure" || is.object(fun)) stop("Expected an ordinary R function.")
    args <- formals(fun)
    if (length(args) != length(inputs) || !setequal(names(args), inputs) ||
        !all(vapply(seq_along(args), function(i) identical(args[[i]], quote(expr = )), TRUE))) {
        stop("Required function arguments must be exactly ", paste(inputs, collapse = ", "), " without defaults or dots.")
    }

    unary <- xtx_plan_unary[c("-", "exp", "log", "log1p", "expm1", "sqrt", "abs")]
    unary["plogis"] <- "stable_expit"
    binary <- c(xtx_plan_binary[c("+", "-", "*", "/", "<")], pmax = "maximum")
    allowed <- c(names(unary), names(binary), "(", "{", "<-", "=", "drop", "as.vector",
                 "%*%", "return", "list", "sum", "crossprod")
    ## The external slots -1 and -2 are reserved for X and b even
    ## without a projection. Row inputs precede scalar literals.
    bindings <- setNames(as.list(-2L - seq_along(columns)), columns)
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
            trusted <- if (name == "plogis") {
                identical(e, asNamespace("stats")) ||
                    ("package:stats" %in% search() && identical(e, as.environment("package:stats")))
            } else identical(e, baseenv()) || identical(e, asNamespace("base"))
            if (!trusted || bindingIsActive(name, e)) stop("Masked or unavailable function: ", name, ".")
            checked <<- c(checked, name)
        }
        name
    }

    records <- constants <- list()
    projected <- FALSE
    emit <- function(kind, ...) {
        ## Evaluate children before numbering their parent, exactly as a
        ## recorded block does. References within the graph start at zero.
        operands <- c(...)
        i <- length(records)
        records[[i + 1L]] <<- c(the$plan$kind[[kind]], 0L, length(operands), operands)
        i
    }
    row <- function(x) {
        if (is.object(x)) stop("Objects are not row expressions.")
        if (is.symbol(x)) {
            key <- as.character(x)
            if (is.null(bindings[[key]])) stop("Undeclared row input or forward reference: ", key, ".")
            return(bindings[[key]])
        }
        if ((is.integer(x) || is.double(x)) && length(x) == 1L && is.null(attributes(x))) {
            i <- length(constants) + 1L
            constants[[i]] <<- as.double(x)
            return(-2L - length(columns) - i)
        }
        op <- head_of(x)
        if (length(x) == 2L) {
            if (op == "(") return(row(x[[2L]]))
            if (op %in% names(unary)) return(emit(unary[[op]], row(x[[2L]])))
            if (op %in% c("as.vector", "drop")) {
                m <- x[[2L]]
                if (!is.null(coefficient) && head_of(m) == "%*%" && length(m) == 3L &&
                    identical(m[[2L]], quote(X)) && identical(m[[3L]], as.name(coefficient))) {
                    projected <<- TRUE
                    return(emit("product", -1L, -2L))
                }
            }
        }
        if (length(x) == 3L && op %in% names(binary)) return(emit(binary[[op]], row(x[[2L]]), row(x[[3L]])))
        stop("Unsupported row expression or wrong argument count for ", op, ".")
    }

    code <- body(fun)
    if (head_of(code) == "{") {
        if (length(code) < 2L) stop("Missing result list.")
        for (i in seq_len(length(code) - 2L)) {
            stmt <- code[[i + 1L]]
            if (!head_of(stmt) %in% c("<-", "=") || length(stmt) != 3L || !is.symbol(stmt[[2L]])) {
                stop("Only simple assignments may precede the result list.")
            }
            key <- as.character(stmt[[2L]])
            if (!valid(key) || key %in% inputs || !is.null(bindings[[key]])) stop("Invalid or duplicate name: ", key, ".")
            slot <- row(stmt[[3L]])
            bindings[[key]] <- slot
        }
        code <- code[[length(code)]]
    }
    if (head_of(code) == "return" && length(code) == 2L) code <- code[[2L]]
    if (head_of(code) != "list") stop("Return a named list of reductions.")
    labels <- names(code)[-1L]
    if (!length(labels) || !valid(labels) || anyDuplicated(labels)) {
        stop("Return a list of distinct, named reductions using ASCII names of 1 to 63 bytes.")
    }
    outputs <- setNames(character(length(labels)), labels)
    for (i in seq_along(labels)) {
        z <- code[[i + 1L]]
        op <- head_of(z)
        if (op == "sum" && length(z) == 2L) {
            outputs[i] <- "value"
            emit("sum", row(z[[2L]]))
        } else if (op == "crossprod" && length(z) == 3L && identical(z[[2L]], quote(X))) {
            rhs <- z[[3L]]
            if (is.call(rhs) && head_of(rhs) == "*" && length(rhs) == 3L &&
                (identical(rhs[[2L]], quote(X)) || identical(rhs[[3L]], quote(X)))) {
                outputs[i] <- "info"
                rhs <- rhs[[if (identical(rhs[[2L]], quote(X))) 3L else 2L]]
                emit("gram", -1L, row(rhs))
            } else {
                outputs[i] <- "gradient"
                emit("cross", -1L, row(rhs))
            }
        } else stop("Expected sum(v), crossprod(X, u) or crossprod(X, X * w) for ", labels[i], ".")
    }
    if (!is.null(coefficient) && !projected) stop("Expected a projection of the design onto its coefficient vector.")
    plan <- .Call(C_xtx_graph_plan, as.integer(unlist(records)), NULL,
                  as.double(unlist(constants)), as.integer(length(columns)))
    code <- xtx_row_code(plan[[2L]][[1L]][-1L])
    code$slots <- -code$slots - 2L
    code$outputs <- outputs
    code$constants <- constants
    code
}
