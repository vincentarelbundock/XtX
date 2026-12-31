"""Private experiment with one local design and one stage of row reductions."""

import ast
import inspect
import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from textwrap import dedent
from types import CodeType, FunctionType

import numpy as np
from scipy.special import expit

from . import _core
from ._design import Design
from ._numpy import unwrap
from ._options import n_threads
from ._plan import KIND


def _names(value, what):
    if isinstance(value, str):
        value = (value,)
    if not isinstance(value, Sequence) or not all(isinstance(x, str) and x and "\0" not in x for x in value):
        raise ValueError(f"{what} must contain nonempty names without embedded null characters.")
    return tuple(value)


def _column(value, length, name):
    if isinstance(value, (np.ndarray, tuple, list)):
        a = np.asanyarray(value)
        if a.dtype.kind in "biuf" and a.shape == (length,):
            return a
    raise ValueError(f"Input {name!r} must be a numeric vector of length {length}.")


def _bind(a):
    """Convert only live operands, preserving missing values for the core's checks."""
    if type(a) is float:  # Literal from the compiler.
        return a
    if np.ma.isMaskedArray(a):
        a = a.astype(np.float64, copy=False).filled(np.nan)
    return np.asarray(a, dtype=np.float64)


def _freeze(a):
    # A subclass can override copy(). Own both the payload and any mask.
    data = np.array(a, copy=True, subok=False)
    if np.ma.isMaskedArray(a):
        return np.ma.array(data, mask=np.array(np.ma.getmask(a), copy=True), copy=False)
    return data


def _snapshot(X):
    x = unwrap(X)
    if isinstance(x, Design) and x._scale is None and x._dense is not None:
        x = x._dense
    if isinstance(x, np.ndarray):
        if x.ndim != 2 or x.dtype.kind not in "biuf" or not all(x.shape):
            raise ValueError("X must be a nonempty numeric matrix.")
        if np.ma.isMaskedArray(x) and np.any(np.ma.getmask(x)):
            raise ValueError("X has missing entries.")
        # Strip subclasses after checking masks. The capsule owns the only
        # copy, whose range the core validates once before publishing it.
        matrix = np.asarray(x)
        return _core.prepare_dense(matrix), *matrix.shape
    if not isinstance(x, Design) or x._scale is not None or x._structure is None:
        raise TypeError("Expected a plain local design or numeric matrix.")
    if not x.n or not x.p:
        raise ValueError("X must have at least one row and one column.")
    # Copy only the arrays and descriptors the core will read. deepcopy
    # preserves component sharing across terms, without retaining the source
    # frame, formula context, or a verdict cached before a caller edit.
    terms = deepcopy([term.core() for term in x._structure.terms])
    design = _core.Design(x.n, x.p, terms)
    if _core.struct_ok(design, _core.TABLE_CAP) != 1:
        raise ValueError("Unsupported structured design layout or product range.")
    return design, x.n, x.p


_NUMPY = {"sum": np.sum, "exp": np.exp, "log": np.log, "log1p": np.log1p, "expm1": np.expm1,
          "sqrt": np.sqrt, "abs": np.abs, "maximum": np.maximum}
_DIRECT = {"expit": expit, "abs": abs, "dict": dict}
_BINARY = {ast.Add: "add", ast.Sub: "subtract", ast.Mult: "multiply", ast.Div: "divide"}
_CALL = {"abs": "absolute", "expit": "stable_expit"}
_REDUCTIONS = ("sum", "cross", "gram")  # sum, transpose product, weighted Gram


def _fail(node, reason):
    raise ValueError(f"line {node.lineno}, column {node.col_offset + 1}: {reason}")


def _source(fun, inputs):
    if type(fun) is not FunctionType or fun.__code__.co_name == "<lambda>" or dict.__contains__(vars(fun), "__wrapped__"):
        raise ValueError("Expected a source-defined Python function (def).")
    if type(fun.__globals__) is not dict or type(fun.__builtins__) is not dict:
        raise ValueError("Expected plain global and built-in bindings.")
    try:
        tree = ast.parse(dedent(inspect.getsource(fun)))
    except (OSError, TypeError, SyntaxError, RecursionError) as err:
        raise ValueError(f"Cannot retrieve source for {fun.__name__}.") from err
    code = fun.__code__
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("Expected a single source-defined Python function (def).")
    f = tree.body[0]
    if f.decorator_list or f.name != code.co_name or f.name != fun.__name__:
        _fail(f, "expected an undecorated function matching the available source")
    a = f.args
    if (a.vararg or a.kwarg or a.defaults or any(v is not None for v in a.kw_defaults)
            or fun.__defaults__ is not None or fun.__kwdefaults__ is not None
            or code.co_flags & (inspect.CO_VARARGS | inspect.CO_VARKEYWORDS)):
        _fail(f, "defaults, *args and **kwargs are unsupported")
    names = tuple(arg.arg for arg in a.posonlyargs + a.args + a.kwonlyargs)
    if (len(names) != len(inputs) or set(names) != set(inputs)
            or names != code.co_varnames[:code.co_argcount + code.co_kwonlyargcount]):
        _fail(f, "the arguments must be X and each declared input exactly once: " + ", ".join(inputs))
    return tree, f


def _verify_source(tree, fun):
    """Reject stale source. Compile only the checked syntax, never run it."""
    code = fun.__code__
    fields = ("co_code", "co_names", "co_varnames", "co_argcount", "co_posonlyargcount",
              "co_kwonlyargcount", "co_freevars", "co_cellvars", "co_consts")

    def matches(tree):
        try:
            module = compile(tree, code.co_filename, "exec", dont_inherit=True)
        except (SyntaxError, ValueError) as err:
            raise ValueError("Cannot verify function source.") from err
        bodies = [c for c in module.co_consts if isinstance(c, CodeType) and c.co_name == code.co_name]
        return (len(bodies) == 1 and all(getattr(bodies[0], k) == getattr(code, k) for k in fields)
                and all(type(a) is type(b) for a, b in zip(bodies[0].co_consts, code.co_consts)))

    if matches(tree):
        return
    # Python can compile calls on imported modules differently. Recreate
    # that context for known NumPy bindings without executing any imports.
    aliases = [ast.alias(name="numpy", asname=k) for k in code.co_names if dict.get(fun.__globals__, k) is np]
    if aliases:
        tree.body.insert(0, ast.Import(names=aliases))
        if matches(ast.fix_missing_locations(tree)):
            return
    raise ValueError("Function source does not match its loaded code.")


def _name(node, name):
    return isinstance(node, ast.Name) and node.id == name


class _Function:
    """Translate the closed set of expressions. Never call the supplied function."""

    def __init__(self, fun, beta, columns):
        self.fun = fun
        self.beta = beta
        self.inputs = ("X", *columns) if beta is None else ("X", beta, *columns)
        # Planner operands -1 and -2 name X and beta, even if beta is absent.
        # Fixed and dynamic row columns precede literals in the input tuple.
        self.ncolumns = len(columns)
        self.values = {name: -3 - i for i, name in enumerate(columns)}
        self.reductions = {}
        self.graph = []
        self.nodes = 0
        self.literals = []
        self.scalars = set()
        self.project = None

    def emit(self, op, *args):
        index = self.nodes
        self.graph.extend((KIND[op], 0, len(args), *args))
        self.nodes += 1
        # Validate assigned reductions even when they are never returned.
        if all(arg in self.scalars for arg in args):
            self.scalars.add(index)
        return index

    def binding(self, name):
        code = self.fun.__code__
        if name in code.co_varnames or name in code.co_freevars or name in code.co_cellvars:
            return None
        return self.fun.__globals__.get(name, self.fun.__builtins__.get(name))

    def call(self, node):
        f = node.func
        if isinstance(f, ast.Name) and f.id in _DIRECT and self.binding(f.id) is _DIRECT[f.id]:
            return f.id
        if (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name)
                and f.attr in _NUMPY and self.binding(f.value.id) is np
                and vars(np).get(f.attr) is _NUMPY[f.attr]):
            return f.attr
        _fail(f, "unsupported or shadowed function")

    def row(self, node):
        if isinstance(node, ast.Name):
            if node.id in self.values:
                return self.values[node.id]
            _fail(node, f"expected an input column or earlier row expression, got {node.id!r}")
        if isinstance(node, ast.Constant) and type(node.value) in (float, int):
            try:
                value = float(node.value)
            except OverflowError:
                _fail(node, "numeric literal is out of range")
            if not math.isfinite(value) or value != node.value:
                _fail(node, "numeric literal is not representable as a finite double")
            slot = -3 - self.ncolumns - len(self.literals)
            self.literals.append(value)
            self.scalars.add(slot)
            return slot
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return self.emit("negative", self.row(node.operand))
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Lt):
            return self.emit("less", self.row(node.left), self.row(node.comparators[0]))
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.MatMult) and _name(node.left, "X") and _name(node.right, self.beta):
                if self.project is None:
                    self.project = self.emit("product", -1, -2)
                return self.project
            if type(node.op) in _BINARY:
                return self.emit(_BINARY[type(node.op)], self.row(node.left), self.row(node.right))
        if isinstance(node, ast.Call):
            op = self.call(node)
            if op in ("dict", "sum"):
                _fail(node, "a reduction or dictionary cannot be a row expression")
            arity = 2 if op == "maximum" else 1
            if node.keywords or len(node.args) != arity:
                _fail(node, f"{op} expects {arity} positional argument(s)")
            return self.emit(_CALL.get(op, op), *(self.row(arg) for arg in node.args))
        _fail(node, f"unsupported row expression ({type(node).__name__})")

    def reduction(self, node):
        if isinstance(node, ast.Name) and node.id in self.reductions:
            return self.reductions[node.id]
        if isinstance(node, ast.Call) and self.call(node) == "sum":
            if node.keywords or len(node.args) != 1:
                _fail(node, "np.sum expects one row expression")
            root = self.row(node.args[0])
            if root in self.scalars:
                _fail(node, "a sum requires a row vector")
            return "sum", root
        if (isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult)
                and isinstance(node.left, ast.Attribute) and node.left.attr == "T" and _name(node.left.value, "X")):
            rhs = node.right
            if isinstance(rhs, ast.BinOp) and isinstance(rhs.op, ast.Mult) and (
                    _name(rhs.left, "X") or _name(rhs.right, "X")):
                w = rhs.right if _name(rhs.left, "X") else rhs.left
                if isinstance(w, ast.Subscript) and isinstance(w.slice, ast.Tuple) and len(w.slice.elts) == 2:
                    rows, axis = w.slice.elts
                    if (isinstance(rows, ast.Slice) and rows.lower is rows.upper is rows.step is None
                            and isinstance(axis, ast.Constant) and axis.value is None):
                        weight = self.row(w.value)
                        if weight in self.scalars:
                            _fail(w, "a scalar cannot be indexed as a row vector")
                        return "gram", self.emit("column", weight)
                _fail(w, "row weights require an explicit column axis: w[:, None] * X")
            root = self.row(rhs)
            if root in self.scalars:
                _fail(node, "a transpose product requires a row vector")
            return "cross", root
        return None

    def outputs(self, node):
        if isinstance(node, ast.Dict):
            pairs = [(k.value if isinstance(k, ast.Constant) else None, v) for k, v in zip(node.keys, node.values)]
        elif isinstance(node, ast.Call) and self.call(node) == "dict" and not node.args:
            pairs = [(kw.arg, kw.value) for kw in node.keywords]
        else:
            _fail(node, "return a dictionary of named reductions")
        if not pairs:
            _fail(node, "return at least one reduction")
        result = []
        seen = set()
        for label, expr in pairs:
            if not isinstance(label, str) or not label.isascii() or not label.isidentifier() or len(label) > 63:
                _fail(expr, "output names must be ASCII identifiers of at most 63 characters")
            if label in seen:
                _fail(expr, f"duplicate output name {label!r}")
            seen.add(label)
            reduction = self.reduction(expr)
            if reduction is None:
                _fail(expr, "expected np.sum(v), X.T @ u or X.T @ (w[:, None] * X)")
            result.append((label, *reduction))
        return result

    def compile(self):
        tree, f = _source(self.fun, self.inputs)
        for i, stmt in enumerate(f.body[:-1]):
            if (i == 0 and isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, str)):
                continue  # function docstring
            if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)):
                _fail(stmt, f"unsupported statement ({type(stmt).__name__}), expected a simple assignment")
            name = stmt.targets[0].id
            if name in self.inputs or name in self.values or name in self.reductions:
                _fail(stmt, f"duplicate assignment to {name!r}")
            reduction = self.reduction(stmt.value)
            if reduction is None:
                self.values[name] = self.row(stmt.value)
            else:
                self.reductions[name] = reduction
        last = f.body[-1]
        if not isinstance(last, ast.Return) or last.value is None:
            _fail(last, "expected a final return of named reductions")
        results = self.outputs(last.value)
        if self.beta is not None and self.project is None:
            _fail(f, f"expected a projection X @ {self.beta}")
        _verify_source(tree, self.fun)
        # Append only the requested reductions, in dictionary order. The
        # planner numbers output masks by this order, not assignment order.
        for _, op, root in results:
            if op == "sum":
                self.emit(op, root)
            else:
                self.emit(op, -1, root)
        variants = _core.prepare_plan(np.asarray(self.graph, dtype=np.intc), self.ncolumns,
                                      np.asarray(self.literals, dtype=np.float64))
        outputs = tuple((name, _REDUCTIONS.index(op)) for name, op, _ in results)
        return outputs, tuple(self.literals), variants


def _compile(fun, beta, columns):
    try:
        return _Function(fun, beta, columns).compile()
    except RecursionError as err:
        raise ValueError("Expression nesting is too deep.") from err


def prepare(fun, X, fixed=None, coefficients="b", rows=()):
    """Compile a Python function and snapshot X and fixed row vectors.

    The source of an undecorated def must be available and match the loaded
    code. Declare X and all inputs as arguments without defaults or variadics.
    Use fresh local assignments, then return a dictionary of named reductions
    with np.sum(v), X.T @ u or X.T @ (w[:, None] * X). Only the supported
    arithmetic and known functions are accepted. Captures and control flow
    are rejected. The function itself is never invoked.

    Pass coefficients=None for reductions without X @ b and omit the
    coefficient argument from the function and each invocation.
    Bind every changing input by name at each invocation. A string or sequence
    of output names selects a subset. The default is all in declaration order.
    """
    return _own_rows(X, fixed)(fun, coefficients, rows)


def _own_rows(X, fixed=None):
    """Own one snapshot and bind functions without revisiting its sources."""
    fixed = {} if fixed is None else fixed
    if not isinstance(fixed, Mapping):
        raise ValueError("Fixed inputs must be a mapping of names to row vectors.")
    fixed_names = _names(tuple(fixed), "Fixed inputs")
    matrix, n, p = _snapshot(X)
    frozen = tuple(_freeze(_column(fixed[k], n, k)) for k in fixed_names)

    def bind(fun, coefficients="b", rows=()):
        if coefficients is None:
            coefficients, beta = (), None
        else:
            coefficients = _names(coefficients, "Coefficients")
            if len(coefficients) != 1:
                raise ValueError("Declare one coefficient name.")
            beta = coefficients[0]
        rows = _names(rows, "Rows")
        dynamic = coefficients + rows
        if "outputs" in dynamic:
            raise ValueError("The name 'outputs' is reserved for output selection.")
        outputs, literals, variants = _compile(fun, beta, fixed_names + rows)
        # tile_expr returns (Gram, transpose, sum), in reverse kind order.
        slots = {name: 2 - kind for name, kind in outputs}
        bits = {name: 1 << i for i, name in enumerate(slots)}
        labels = tuple(slots)

        def step(*, outputs=None, **values):
            if len(values) != len(dynamic) or any(k not in values for k in dynamic):
                raise ValueError("Supply each dynamic input once by name: " + ", ".join(dynamic))
            names = labels if outputs is None else _names(outputs, "Outputs")
            if not names or len(set(names)) != len(names) or any(k not in slots for k in names):
                raise ValueError("Select distinct output names from " + ", ".join(labels))
            mask = sum(bits[k] for k in names)
            ops, active, uses_beta, g, h, total = variants[mask - 1]
            b = None if beta is None else _column(values[beta], p, beta)
            inputs = frozen + tuple(_column(values[k], n, k) for k in rows) + literals
            args = tuple(_bind(inputs[i]) for i in active)
            result = _core.tile_expr(matrix, _bind(b) if uses_beta else None, ops, args, g, h, total, n_threads())
            if result is None:
                raise ValueError("Prepared evaluation failed: non-finite value, arithmetic domain error "
                                 "or unsupported product range.")
            return {k: result[slots[k]] for k in names}

        return step

    return bind
