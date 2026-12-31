"""Compile one stage of row reductions independently of its data source."""

import ast
import inspect
import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from textwrap import dedent
from types import CodeType, FunctionType
from typing import NamedTuple

import numpy as np
from scipy.special import expit

from . import _core
from ._design import Design
from ._numpy import unwrap
from ._options import n_threads
from ._plan import GraphBuilder, RowProgram, _row_operand, grouped_result
from ._remote import RemoteDesign


def _names(value, what):
    if isinstance(value, str):
        value = (value,)
    if not isinstance(value, Sequence) or not all(isinstance(x, str) and x and "\0" not in x for x in value):
        raise ValueError(f"{what} must contain nonempty names without embedded null characters.")
    return tuple(value)


def _column(value, length, name):
    if isinstance(value, (np.ndarray, tuple, list)):
        a = np.asanyarray(value)
        if a.dtype.kind in "biuf" and a.ndim == 1 and (length is None or a.size == length):
            return a
    raise ValueError(f"Input {name!r} must be a numeric vector" + ("" if length is None else f" of length {length}"))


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
        _fail(f, "supply each declared argument exactly once: " + ", ".join(inputs))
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


class _Function(GraphBuilder):
    """Translate the closed set of expressions. Never call the supplied function."""

    def __init__(self, fun, designs, coefficients, columns):
        super().__init__()
        self.fun = fun
        self.inputs = designs + coefficients + columns
        self.designs = {name: self.placeholder(design=True) for name in designs}
        self.coefficients = {name: self.placeholder() for name in coefficients}
        self.locals = dict(self.designs)
        self.locals.update((name, self.placeholder()) for name in columns)
        self.reductions = {}
        self.projected = set()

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
            if node.id in self.locals:
                return self.locals[node.id]
            _fail(node, f"expected an input column or earlier row expression, got {node.id!r}")
        if isinstance(node, ast.Constant) and type(node.value) in (float, int):
            try:
                value = float(node.value)
            except OverflowError:
                _fail(node, "numeric literal is out of range")
            if not math.isfinite(value) or value != node.value:
                _fail(node, "numeric literal is not representable as a finite double")
            return self.number(value)
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Tuple) and len(node.slice.elts) == 2:
            rows, axis = node.slice.elts
            if (isinstance(rows, ast.Slice) and rows.lower is rows.upper is rows.step is None
                    and isinstance(axis, ast.Constant) and axis.value is None):
                return self.emit("column", self.row(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return self.emit("negative", self.row(node.operand))
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Lt):
            return self.emit("less", self.row(node.left), self.row(node.comparators[0]))
        if isinstance(node, ast.BinOp):
            if (isinstance(node.op, ast.MatMult) and isinstance(node.left, ast.Name)
                    and node.left.id in self.designs and isinstance(node.right, ast.Name)
                    and node.right.id in self.coefficients):
                self.projected.add(node.right.id)
                return self.emit("product", self.designs[node.left.id], self.coefficients[node.right.id])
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
            return "sum", self.row(node.args[0])
        if (isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult)
                and isinstance(node.left, ast.Attribute) and node.left.attr == "T"
                and isinstance(node.left.value, ast.Name) and node.left.value.id in self.designs):
            return "cross", self.designs[node.left.value.id], self.row(node.right)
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
            if name in self.inputs or name in self.locals or name in self.reductions:
                _fail(stmt, f"duplicate assignment to {name!r}")
            reduction = self.reduction(stmt.value)
            if reduction is None:
                self.locals[name] = self.row(stmt.value)
            else:
                self.reductions[name] = reduction
        last = f.body[-1]
        if not isinstance(last, ast.Return) or last.value is None:
            _fail(last, "expected a final return of named reductions")
        results = self.outputs(last.value)
        for name in self.coefficients:
            if name not in self.projected:
                _fail(f, f"expected a projection using {name}")
        _verify_source(tree, self.fun)
        outputs = {name: self.emit(op, *args, share=None) for name, op, *args in results}
        _, steps = self.plan()
        if len(steps) != 1 or steps[0][0] != "rows":
            raise ValueError("Expected one row reduction step.")
        program = steps[0][1]
        slots = {name: program.outputs.index(node) for name, node in outputs.items()}
        return slots, self.literals(), program


def _compile(fun, coefficients, columns, designs=("X",)):
    coefficients = () if coefficients is None else _names(coefficients, "Coefficients")
    try:
        return _Function(fun, designs, coefficients, columns).compile()
    except RecursionError as err:
        raise ValueError("Expression nesting is too deep.") from err


def compile_rows(fun, designs=("X",), coefficients="b", fixed=(), rows=()):
    """Compile an ordinary function once, without invoking it or retaining its environment.

    Declare all function arguments by name. Return a dictionary of sums,
    transpose products and weighted products. Use coefficients=None for
    expressions without projections. Bind the result to local matrices or
    to DuckDB designs on the same rows.
    """
    designs = _names(designs, "Designs")
    if not designs:
        raise ValueError("Supply at least one design.")
    coefficients = () if coefficients is None else _names(coefficients, "Coefficients")
    fixed, rows = _names(fixed, "Fixed inputs"), _names(rows, "Rows")
    for key in ("outputs", "meat"):
        if key in coefficients + rows:
            raise ValueError(f"The name {key!r} is reserved for output selection.")
    slots, literals, program = _compile(fun, coefficients, fixed + rows, designs)
    return _CompiledRows(designs, coefficients, fixed, rows, slots, literals, program)


class _CompiledRows(NamedTuple):
    designs: tuple
    coefficients: tuple
    fixed: tuple
    rows: tuple
    slots: dict
    literals: tuple
    program: RowProgram

    def bind(self, X, fixed=None, *, by=None):
        """Bind by name. A grouping vector or DuckDB column name adds sorted
        'keys' to the result and a leading group axis to each reduction.
        Use meat=True for score crossproducts, by default for every score.
        """
        if len(self.designs) == 1 and not isinstance(X, Mapping):
            X = {self.designs[0]: X}
        return self._bind(_OwnedRows(X, fixed), by)

    def _bind(self, data, by):
        if data.designs.keys() != set(self.designs) or data.fixed.keys() != set(self.fixed):
            raise ValueError("Supply exactly the declared design and fixed input names.")
        program = self.program
        matrices = tuple(data.designs[k] for k in self.designs)
        frozen = tuple(data.fixed[k] for k in self.fixed)
        selected_designs = tuple(matrices[-1 - i] for i in program.designs)
        dynamic = self.coefficients + self.rows
        labels = tuple(self.slots)
        scores = tuple(name for name, i in self.slots.items()
                       if program.results[i, 1] >= 0 and program.results[i, 2] < 0)

        grouped = by is not None
        key = None
        groups = ()
        if grouped:
            if "keys" in labels:
                raise ValueError("The output name 'keys' is reserved for group labels.")
            if data.remote:
                from ._row_sql import group_key

                key = group_key(data.anchor, by)
            else:
                from ._groups import _by_codes

                if isinstance(by, str) or np.ma.is_masked(by):
                    raise ValueError("Supply a grouping vector without missing values.")
                codes, count, levels = _by_codes(by, data)
                groups = (np.ascontiguousarray(codes - 1, dtype=np.intc), int(count))
                widths = tuple(data.widths[self.designs[-1 - i]] for i in program.designs)

        def step(*, outputs=None, meat=False, **values):
            if values.keys() != set(dynamic):
                raise ValueError("Supply each dynamic input once by name: " + ", ".join(dynamic))
            default = scores if meat else labels
            names = default if outputs is None else _names(outputs, "Outputs")
            if meat and (not grouped or not names or any(k not in scores for k in names)):
                raise ValueError("meat=True requires grouped vector scores only.")
            if not names or len(set(names)) != len(names) or any(k not in self.slots for k in names):
                raise ValueError("Select distinct output names from " + ", ".join(labels))
            selected = [self.slots[k] for k in names]
            betas = tuple(_column(values[k], None, k) for k in self.coefficients)
            if data.remote:
                betas = tuple(map(_row_operand, betas))
            inputs = tuple(data.column(values[k], k) for k in self.rows)
            outside = matrices + betas + frozen + inputs + self.literals
            if data.remote:
                from ._row_sql import execute

                columns = tuple(outside[-1 - i] for i in program.inputs)
                result = execute(program, selected_designs, columns, selected, key, meat)
                if grouped and not meat and result is not None:
                    keys, *result = result
            else:
                result = program.execute(selected_designs, lambda i: outside[-1 - i], n_threads(), selected, groups)
                if groups and result is not None:
                    if meat:
                        result = tuple(score.T @ score for score in result)
                        if not all(np.isfinite(x).all() for x in result):
                            result = None
                    else:
                        keys = levels.copy()
                        result = tuple(grouped_result(x, program.results[i], widths) for x, i in zip(result, selected))
            if result is None:
                raise ValueError("Prepared evaluation failed: non-finite value, arithmetic domain error "
                                 "or unsupported product range.")
            out = dict(zip(names, result))
            return {"keys": keys, **out} if grouped and not meat else out

        return step


class _OwnedRows:
    """Keep local snapshots or remote references reusable across functions."""

    def __init__(self, X, fixed):
        fixed = {} if fixed is None else fixed
        if not isinstance(fixed, Mapping):
            raise ValueError("Fixed inputs must be a mapping of names to row vectors.")
        keys = _names(tuple(fixed), "Fixed inputs")
        sources = X if isinstance(X, Mapping) else {"X": X}
        names = _names(tuple(sources), "Designs")
        if not names:
            raise ValueError("Supply at least one design.")
        matrices = tuple(unwrap(sources[k]) for k in names)
        self.remote = any(isinstance(x, RemoteDesign) for x in matrices)
        if self.remote:
            from ._row_sql import validate

            if not all(isinstance(x, RemoteDesign) for x in matrices):
                raise TypeError("Use all local or all remote designs.")
            validate(matrices)
            self.anchor = matrices[0]
        else:
            matrices, counts, widths = zip(*map(_snapshot, matrices))
            self.widths = dict(zip(names, widths))
            if len(set(counts)) != 1:
                raise ValueError("All designs must have the same number of rows.")
            self.n = counts[0]
        self.designs = dict(zip(names, matrices))
        self.fixed = {k: self.column(fixed[k], k, freeze=True) for k in keys}

    def column(self, value, name, freeze=False):
        if self.remote:
            from ._row_sql import column_sql

            column_sql(self.anchor, value)
            return value
        a = _column(value, self.n, name)
        return _freeze(a) if freeze else a

    def __call__(self, fun, coefficients="b", rows=(), *, by=None):
        plan = compile_rows(fun, tuple(self.designs), coefficients, tuple(self.fixed), rows)
        return plan._bind(self, by)


def _own_rows(X, fixed=None):
    return _OwnedRows(X, fixed)


def prepare(fun, X, fixed=None, coefficients="b", rows=(), *, by=None):
    """Compile and bind a function to matrices or DuckDB designs in one call."""
    return _own_rows(X, fixed)(fun, coefficients, rows, by=by)
