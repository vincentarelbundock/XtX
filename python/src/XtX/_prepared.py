"""Compile one stage of row reductions independently of its data source."""

import ast
import inspect
import math
from collections.abc import Mapping, Sequence
from textwrap import dedent
from types import CodeType, FunctionType
from typing import NamedTuple

import numpy as np
from scipy.special import expit

from . import _core
from ._core import Design as _CoreDesign
from ._numpy import unwrap
from ._options import n_threads
from ._plan import KIND, FixedColumn, GraphBuilder, RowProgram
from ._remote import RemoteDesign
from ._storage import _freeze, _snapshot


def _names(value, what):
    if isinstance(value, str):
        value = (value,)
    if not isinstance(value, Sequence) or not all(isinstance(x, str) and x and "\0" not in x for x in value):
        raise ValueError(f"{what} must contain nonempty names without embedded null characters.")
    return tuple(value)


def _column(value, length, name, anchor=None):
    if anchor is not None:
        from ._row_sql import column_sql

        return column_sql(anchor, value)
    if isinstance(value, (np.ndarray, tuple, list)):
        a = np.asanyarray(value)
        if a.dtype.kind in "biuf" and a.ndim == 1 and (length is None or a.size == length):
            return a
    raise ValueError(f"Input {name!r} must be a numeric vector" + ("" if length is None else f" of length {length}"))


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

    def __init__(self, fun, designs, coefficients, columns, aliases=None):
        super().__init__()
        self.fun = fun
        self.inputs = designs + coefficients + columns
        self.designs = {name: self.placeholder(design=True) for name in designs}
        if aliases is not None:
            # Two grouped arguments may refer to one physical first-stage
            # result. Expose that identity before C lowers the outer products.
            first = {}
            self.designs = {name: first.setdefault(aliases[name], ref) for name, ref in self.designs.items()}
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
                _fail(expr, "expected a sum or transpose product")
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
        outputs = {name: self.emit(op, *args) for name, op, *args in results}
        slots, program = self.plan(outputs)
        return slots, self.literals(), program


def _compile(fun, coefficients, columns, designs=("X",), aliases=None):
    coefficients = () if coefficients is None else _names(coefficients, "Coefficients")
    try:
        return _Function(fun, designs, coefficients, columns, aliases).compile()
    except RecursionError as err:
        raise ValueError("Expression nesting is too deep.") from err


def design_compile(fun, designs=("X",), coefficients="b", fixed=(), rows=()):
    """Compile a function once for repeated evaluation on different data.

    Save an ordinary undecorated Python function in a source file. XtX
    inspects its source without calling it. Use required arguments, simple
    assignments and a final dictionary of named reductions. Keep loops,
    branching, helper calls and solves in the caller. Captured data and
    source strings are unsupported.

    Parameters
    ----------
    fun : function
        Return sums (``np.sum(u)``), scores (``X.T @ u``) or products
        (``X.T @ Z`` or ``X.T @ (w[:, None] * Z)``). Form row vectors with
        ``X @ b``, arithmetic, ``<``, NumPy exp, log, expm1, log1p, sqrt, abs,
        maximum or directly imported ``scipy.special.expit``.
    designs : str or sequence of str
        Design arguments. All designs must have the same rows.
    coefficients : str, sequence of str or None
        Coefficient arguments, each used in a projection. Pass None for a
        function without projections.
    fixed, rows : str or sequence of str
        Row inputs supplied at binding and at each evaluation, respectively.
        Together the declarations must name every function argument once.

    Returns
    -------
    plan
        Call ``plan.bind(X, fixed=None, by=None, then=None)`` to get an evaluator.
        See :func:`design_prepare` for binding and output selection.
        You can pickle the plan. Binding it after loading rebuilds any
        native layouts on demand.

    Notes
    -----
    Save this example in a Python file::

        import numpy as np
        import XtX

        def objective(X, b, y):
            e = X @ b - y
            return dict(loss=np.sum(e * e / 2), score=X.T @ e)

        plan = XtX.design_compile(objective, fixed="y")
        step = plan.bind(np.eye(2), fixed={"y": [1., 3.]})
        loss = step(b=[0., 0.], outputs="loss")["loss"]
    """
    designs = _names(designs, "Designs")
    if not designs:
        raise ValueError("Supply at least one design.")
    coefficients = () if coefficients is None else _names(coefficients, "Coefficients")
    fixed, rows = _names(fixed, "Fixed inputs"), _names(rows, "Rows")
    if "outputs" in coefficients + rows:
        raise ValueError("The name 'outputs' is reserved for output selection.")
    slots, literals, program = _compile(fun, coefficients, fixed + rows, designs)
    return _CompiledRows(designs, coefficients, fixed, rows, slots, literals, program)


def _finish(inner, fun):
    """Compile group products with one design per named group table."""
    if type(fun) is not FunctionType:
        raise ValueError("then requires a source-defined Python function.")
    code = fun.__code__
    names = code.co_varnames[:code.co_argcount + code.co_kwonlyargcount]
    for name in names:
        if name not in inner.slots or inner.program.results[inner.slots[name], 2] >= 0:
            raise ValueError(f"Expected a grouped sum or score, got {name!r}.")
    if not names:
        raise ValueError("Supply at least one grouped table to then.")
    slots, _, program = _compile(fun, None, (), names, aliases=inner.slots)
    if (program.inputs or np.any(program.results[:, 1:3] < 0)
            or np.any(program.ops[:, 0] != KIND["unit"])):
        raise ValueError("then must return unweighted crossproducts of grouped sums or scores.")
    # External references in this program point to the first stage's results.
    sources = tuple(inner.slots[names[-1 - i]] for i in program.designs)
    return slots, program._replace(designs=sources)


class _CompiledFields(NamedTuple):
    designs: tuple
    coefficients: tuple
    fixed: tuple
    rows: tuple
    slots: dict
    literals: tuple
    program: RowProgram


class _CompiledRows(_CompiledFields):
    def __reduce__(self):
        # Only the mathematical program survives serialization.
        return type(self), tuple(self)

    def _layout_cache(self):
        # Publish one process-local capsule even if first bindings race.
        state = vars(self)
        if "_layout" not in state:
            state.setdefault("_layout", _core.layout_cache())
        return state["_layout"]

    def bind(self, X, fixed=None, *, by=None, then=None):
        """Bind by name. A grouping vector or DuckDB column name adds sorted
        'keys' to the result and a leading group axis to each reduction.
        Local design_groups objects reuse their own codes and key order.
        An optional then function receives grouped scores or sums as
        matrices and returns a dictionary of unweighted crossproducts.
        Output selection applies to the final dictionary.
        """
        if then is not None and by is None:
            raise ValueError("then requires a grouping supplied with by.")
        slots, finish = (self.slots, None) if then is None else _finish(self, then)
        # Capture everything a later output selection can read. A
        # second stage can leave entire first-stage tables unreachable.
        records = self.program.results
        if finish is not None:
            records = records[list(finish.designs), :]
        active, live = self.program.dependencies(records)
        needed = {self.designs[-1 - i] for i, use in zip(self.program.designs, active) if use}
        # External slots count down from -1 in declaration order.
        used = {-1 - i for i, use in zip(self.program.inputs, live) if use}
        offset = len(self.designs) + len(self.coefficients)
        needed_fixed = {k for i, k in enumerate(self.fixed, offset) if i in used}
        if (isinstance(X, _OwnedRows) and fixed is None and len(needed) == len(self.designs)
                and len(needed_fixed) == len(self.fixed)):
            data = X
        else:
            data = _OwnedRows(X, fixed, needed=needed, needed_fixed=needed_fixed)
        return data._bind(self, by, slots, finish)


class _LiveBinding:
    """Native ownership and database connections belong to the current process."""

    __slots__ = ()

    def __getstate__(self):
        # Dense handles own private storage. Saving their source instead
        # could capture later mutations. Apply one rule to every layout.
        raise TypeError("XtX snapshots and bound evaluators cannot be pickled. "
                        "Save the compiled plan and bind it again to the inputs.")

    def __setstate__(self, state):
        # Older structured snapshots could serialize slots directly,
        # bypassing validation and freezing when loaded.
        raise TypeError("Saved XtX bindings cannot be restored. Rebind the plan to the inputs.")


class _BoundStep(_LiveBinding):
    def __init__(self, run, select, backend, grouped, program, finish):
        self.run = run
        self.select = select
        self.backend = backend
        self.grouped = grouped
        self.reductions = tuple("sum" if left < 0 else "transpose" if right < 0 else "crossprod"
                                for left, right in (finish or program).results[:, 1:3])
        self.stages = 1 if finish is None else 2

    def __call__(self, /, *, outputs=None, **values):
        return self.run(outputs=outputs, **values)


def design_explain(step, outputs=None):
    """Describe a bound step without evaluating expressions or querying a database.

    The returned dictionary reports backend, grouping, stage count, output
    names in requested order and each output's final reduction.
    """
    if not isinstance(step, _BoundStep):
        raise TypeError("Expected a bound step from design_prepare or design_compile(...).bind(...).")
    names, selected = step.select(outputs)
    reductions = {name: step.reductions[index] for name, index in zip(names, selected)}
    return dict(backend=step.backend, grouped=step.grouped, outputs=names,
                reductions=reductions, stages=step.stages)


def _fixed_inputs(fixed):
    if fixed is None:
        return {}
    if not isinstance(fixed, Mapping):
        raise ValueError("Fixed inputs must be a mapping of names to row vectors.")
    return fixed


class _OwnedRows(_LiveBinding):
    """Keep local snapshots or remote references reusable across functions."""

    __slots__ = ("__designs", "__fixed", "__widths", "__unnamed", "__n", "__anchor", "__orders")

    def __init__(self, X, fixed, *, reusable=False, needed=None, needed_fixed=None):
        fixed = _fixed_inputs(fixed)
        keys = _names(tuple(fixed), "Fixed inputs")
        self.__unnamed = X.__unnamed if isinstance(X, _OwnedRows) else not isinstance(X, Mapping)
        if self.__unnamed and needed:
            needed = {"X"}
        if isinstance(X, _OwnedRows):
            X._check_extra(fixed)
            self.__anchor, self.__n = None, X.n
            self.__designs, self.__widths, self.__orders = X.__designs, X.__widths, X.__orders
            if needed is not None and len(needed) < len(self.__designs):
                # Keep the owner's validated handles for live slots. A pure
                # sum needs only the dimensions of its row-count anchor.
                self.__designs = {k: d if k in needed else (self.n, self.__widths[k])
                                  for k, d in self.__designs.items()}
            self.__fixed = {k: v if needed_fixed is None or k in needed_fixed else None
                            for k, v in X.__fixed.items()}
        else:
            sources = {"X": X} if self.__unnamed else X
            names = _names(tuple(sources), "Designs")
            if not names:
                raise ValueError("Supply at least one design.")
            matrices = tuple(unwrap(sources[k]) for k in names)
            if any(isinstance(x, RemoteDesign) for x in matrices):
                if reusable:
                    raise TypeError("design_own requires local designs or numeric matrices.")
                from ._row_sql import validate

                if not all(isinstance(x, RemoteDesign) for x in matrices):
                    raise TypeError("Use all local or all remote designs.")
                validate(matrices)
                self.__anchor, self.__n = matrices[0], None
            else:
                from ._groups import _row_orders

                # Only design_own can be rebound. A direct bind checks the
                # live indexes once and retains neither indexes nor tokens
                # that would certify a mutable index on the next call.
                self.__orders = tuple(order.snapshot() if reusable else order
                                      for x in matrices for order in _row_orders(x))
                copies = {}
                matrices, counts, widths = zip(*(
                    _snapshot(x, copies=copies, active=needed is None or name in needed)
                    for name, x in zip(names, matrices)))
                self.__widths = dict(zip(names, widths))
                if len(set(counts)) != 1:
                    raise ValueError("All designs must have the same number of rows.")
                self.__anchor, self.__n = None, counts[0]
            self.__designs = dict(zip(names, matrices))
            self.__fixed = {}
        if reusable and self.__designs.keys() & fixed.keys():
            raise ValueError("Designs and fixed inputs must have distinct names.")
        for k in keys:
            # Even a dormant declaration must have the right type and length.
            a = _column(fixed[k], self.n, k, self.__anchor)
            if self.__anchor is None:
                a = FixedColumn(_freeze(a)) if needed_fixed is None or k in needed_fixed else None
            self.__fixed[k] = a

    @property
    def n(self):
        return self.__n

    def _bind(self, plan, by, slots, finish):
        names = ("X",) if self.__unnamed and len(plan.designs) == 1 else plan.designs
        if self.__designs.keys() != set(names) or self.__fixed.keys() != set(plan.fixed):
            raise ValueError("Supply exactly the declared design and fixed input names.")
        # Leave alignment snapshots on the reusable owner. Once checked,
        # the evaluator needs only the row count or live database anchor.
        n, anchor = self.n, self.__anchor
        matrices = tuple(self.__designs[k] for k in names)
        frozen = tuple(self.__fixed[k] for k in plan.fixed)
        program = plan.program
        selected_designs = tuple(matrices[-1 - i] for i in program.designs)
        dynamic = plan.coefficients + plan.rows
        grouped = by is not None
        shapes = () if anchor is not None else tuple(
            (n, self.__widths[names[-1 - i]]) for i in program.designs)
        labels = tuple(slots)
        aliases = len(set(slots.values())) < len(labels)
        groups = ()
        if grouped:
            if finish is None and "keys" in labels:
                raise ValueError("The output name 'keys' is reserved for group labels.")
            if anchor is not None:
                from ._row_sql import group_key

                groups = group_key(anchor, by)
            else:
                from ._groups import Groups, _by_codes

                if isinstance(by, Groups):
                    codes, count, levels = by._bind(n, self.__orders, with_labels=finish is None)
                else:
                    if isinstance(by, str):
                        raise ValueError("Supply a grouping vector without missing values.")
                    codes, count, levels = _by_codes(by, self, self.__orders)
                    # Pin one immutable membership for every execution.
                    codes = _freeze(codes)
                groups = (codes, int(count), levels if finish is None else None, tuple(p for _, p in shapes))
        elif anchor is None:
            from ._groups import _check_orders

            _check_orders(self.__orders, n)
        # Only a native term layout can have shared offsets.
        structural = any(isinstance(d, _CoreDesign) for d in selected_designs)
        keys = ("keys",) if grouped and finish is None else ()

        def select(outputs):
            names = labels if outputs is None else _names(outputs, "Outputs")
            if not names or len(set(names)) != len(names) or any(k not in slots for k in names):
                raise ValueError("Select distinct output names from " + ", ".join(labels))
            return names, [slots[k] for k in names]

        def step(*, outputs=None, **values):
            if values.keys() != set(dynamic):
                raise ValueError("Supply each dynamic input once by name: " + ", ".join(dynamic))
            names, selected = select(outputs)
            unique = list(dict.fromkeys(selected)) if aliases else selected
            betas = tuple(_column(values[k], None, k) for k in plan.coefficients)
            inputs = tuple(_column(values[k], n, k, anchor) for k in plan.rows)
            outside = matrices + betas + frozen + inputs + plan.literals
            # All declared row owners must agree, including unused inputs.
            sources = () if anchor is None else matrices + tuple(x._design for x in frozen + inputs)
            result = program.execute(selected_designs, lambda i: outside[-1 - i], n_threads(),
                                     unique, groups, finish, sources=sources, shapes=shapes,
                                     layout_cache=plan._layout_cache() if structural else None)
            if result is None:
                raise ValueError("Prepared evaluation failed: non-finite value, arithmetic domain error "
                                 "or unsupported product range.")
            if len(unique) == len(selected):
                return dict(zip(keys + names, result))
            # Independent names must not alias writable NumPy memory.
            values = dict(zip(unique, result[len(keys):]))
            out = dict(zip(keys, result))
            for label, slot in zip(names, selected):
                value = values[slot]
                out[label] = value.copy() if isinstance(value, np.ndarray) else value
            return out

        return _BoundStep(step, select, "duckdb" if anchor is not None else "memory", grouped, program, finish)

    def _check_extra(self, fixed):
        if self.__fixed.keys() & fixed.keys():
            raise ValueError("Cannot replace a fixed input in an owned snapshot.")

    def _declarations(self, fixed):
        extra = _fixed_inputs(fixed)
        self._check_extra(extra)
        return tuple(self.__designs), (*self.__fixed, *extra)


def design_own(X, fixed=None):
    """Snapshot local designs and fixed columns once for several evaluators.

    Supply a two-dimensional NumPy array, a plain, unscaled local design
    or a mapping of names to them. For a column selection or a combination
    of designs, use ``np.asarray`` to supply its dense matrix.
    Optional fixed inputs map names to numeric vectors of the same length.
    Immutable design columns are shared. Borrowed arrays are copied once per input.
    Fixed columns are converted to doubles when first requested and shared across bindings.
    Pass the result as ``X`` to :func:`design_prepare` or a compiled plan's
    ``bind`` method. Each binding uses all saved inputs and may supply
    additional fixed columns with distinct names. Grouping is set at bind time.

    A snapshot holds validated native buffers and cannot be pickled.
    Save the design and fixed inputs separately and call ``design_own``
    again after loading them.

    For example, with the function in :func:`design_compile`::

        owned = XtX.design_own(np.eye(2), fixed={"y": [1., 3.]})
        step = XtX.design_prepare(objective, owned)
        grouped = XtX.design_compile(objective, fixed="y").bind(owned, by=[0, 1])
    """
    if isinstance(X, _OwnedRows):
        raise TypeError("Expected a local design or numeric matrix to snapshot.")
    return _OwnedRows(X, fixed, reusable=True)


def design_prepare(fun, X, fixed=None, coefficients="b", rows=(), *, by=None, then=None):
    """Bind a function to data and return a reusable evaluator.

    Supply the ordinary function described in :func:`design_compile`.
    For a single design name its argument ``X``. For multiple designs supply
    a mapping from the function's argument names to designs.

    Parameters
    ----------
    fun : function
        A source-defined function returning named reductions.
    X : ndarray, Design, RemoteDesign or mapping
        Two-dimensional numeric arrays, plain unscaled local designs, or DuckDB designs
        with the same connection, source and rows. A design_own snapshot
        can be reused across bindings.
    fixed : mapping, optional
        Argument names mapped to numeric row vectors. Snapshot local fixed
        inputs and designs used by any selectable result. All supplied
        designs must align. For DuckDB, use numeric column names
        or direct column references and keep the source available.
    coefficients, rows : str or sequence of str
        Dynamic coefficient and row arguments. Supply one-dimensional
        vectors by name. Use coefficients=None without projections.
        Remote row inputs follow the same rules as fixed inputs.
    by : Groups, array-like or str, optional
        In memory, a :func:`design_groups` result or one nonmissing key
        per row. A grouping reuses its codes, key order and declared empty
        groups. Multiple keys give tuples. Known row selections and indexes
        must agree. Unlabeled rows align by position. For DuckDB, supply
        a column name.
    then : function, optional
        With by, return named unweighted crossproducts of grouped sums
        or scores. For example, a function taking a grouped score matrix
        can return ``dict(meat=score.T @ score)``.

    Returns
    -------
    callable
        Call with all dynamic inputs as keywords. The result is a dictionary
        of scalars, vectors or matrices. Pass ``outputs=`` with a name or
        sequence of names to select final results in that order. With by
        alone, ``keys`` comes first and each result has a leading group axis.
        A bound evaluator holds a local snapshot or a live database
        connection and cannot be pickled. To reuse the computation in
        another process, save a :func:`design_compile` plan and bind it there.

    Notes
    -----
    With the function in :func:`design_compile`::

        step = XtX.design_prepare(objective, np.eye(2), fixed={"y": [1., 3.]})
        result = step(b=[0., 0.])
    """
    if isinstance(X, _OwnedRows):
        designs, keys = X._declarations(fixed)
    else:
        designs = tuple(X) if isinstance(X, Mapping) else ("X",)
        keys = tuple(_fixed_inputs(fixed))
    plan = design_compile(fun, designs, coefficients, keys, rows)
    return plan.bind(X, fixed, by=by, then=then)
