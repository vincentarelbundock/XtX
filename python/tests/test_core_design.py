"""The design object of the C core: everything about a design is checked when it is made."""

import copy
import pickle

import numpy as np
import pytest

from XtX import _core

N = 4
X = np.asfortranarray(np.arange(8.0).reshape(N, 2))
CODES = np.array([1, 2, 3, 1], dtype=np.int32)
MAP = np.array([-1, 0, 1], dtype=np.int32)
TERMS = [(0, 1, []), (1, 2, [("n", 0, X)]), (3, 2, [("f", 1, CODES, (MAP, 2))])]


def one(*component):
    return (N, 2, [(0, 2, [component])])


@pytest.mark.parametrize("args", [
    (N, 5, None), (N, 5, tuple(TERMS)), (N, 5, [1]), (N, 5, [(0, 1)]), (N, 1, [(0, 1, ())]),
    (N, 6, TERMS), (N, 4, TERMS), (N + 1, 5, TERMS), (-1, 5, TERMS), (N, -1, []), (N, 5, TERMS[::-1]),
    (N, 3, [(0, 3, [])]), (N, 3, [(0, 3, [("n", 0, X)])]), (N, 2, [(0, 2, [("n", 0, X)] * 40)]),
    one("n", 0), one("n", -1, X), one("n", 2**31 - 1, X), one("n", "0", X), one("n", 0, X[:3]), one("n", 0, "x"), one(0, 0, X),
    one("f", 1, CODES[:3], (MAP, 2)), one("f", 1, CODES, (MAP, 1)), one("f", 1, CODES, (MAP + 1, 2)), one("f", 1, CODES, MAP),
    one("f", 1, CODES, (MAP, -1)), one("f", 1, CODES, np.ones((3, 3))), one("f", 1, CODES),
])
def test_a_wrong_design_is_an_error(args):
    with pytest.raises((TypeError, ValueError, OverflowError)):
        _core.Design(*args)


def test_the_kernels_take_a_design_and_operands_of_its_size():
    D = _core.Design(N, 5, TERMS)
    small = _core.Design(3, 1, [(0, 1, [])])
    w, b, V = np.ones(N), np.ones(5), np.eye(5)
    joint = (D, None, None, None, None)
    plan = _core.gop_plan(D, 5, 2)
    ones = np.ones(N, dtype=np.int32)
    calls = {
        "fill": (D, 1), "sparse": (D,), "struct_ok": (D, 1e6),
        "rows_sum": (1, joint, None, ones, 1, 1), "rows_xty": (1, joint, w, None, 1, 1),
        "rows": (0, joint, b, None, 1, 1), "gram_sel": (joint, joint, w, None, 1, 1),
        "rows_selected_quad": (3, (D, None, None, None, [1]), V[:1, :1], None, 1, 1),
        "needed_terms": (joint, 1.0), "gram_many": (joint, w, b, 1),
        "gop_plan": (D, 5, 2), "gop_build": (D, plan, 1, w, b, None, b),
        "rows_quad": (3, joint, V, None, 1, 1),
        "rows_diag": (6, joint, w, None, 1, 1),
    }
    for name, args in calls.items():
        kernel = _core.rows if name.startswith("rows_") else getattr(_core, name)
        kernel(*args)
        for k, a in enumerate(args):
            others = [None, TERMS, "D", small] if a is D else [TERMS, (small, *joint[1:]), (D, w[1:], *joint[2:]), (D, None, small, None, None),
                                                               (D, None, None, w, None), (D, None, D, None, None, w[1:]),
                                                               joint[:4]] if a is joint else []
            if name == "needed_terms" and a is joint:  # (no operand to disagree with)
                others.remove((small, *joint[1:]))
            for other in others:
                if other is None and name in ("gop_plan", "gop_build") or a is D and other is small and name in (
                        "fill", "sparse", "struct_ok"):
                    continue
                with pytest.raises((TypeError, ValueError)):
                    kernel(*args[:k], other, *args[k + 1:])


def test_row_program_requires_a_valid_design_and_matching_input():
    D = _core.Design(N, 5, TERMS)
    ops = np.array([[2, 0, -1]], dtype=np.intc)
    records = np.array([[0, 0, -1, 0]], dtype=np.intc)

    def run(x, n=N):
        return _core.tile_expr((x,), (np.ones(n),), ops, records, 1)

    score, = run(D)
    np.testing.assert_array_equal(score, _core.fill(D, 1).sum(axis=0))
    assert run(D, N - 1) is None
    for invalid in (None, TERMS, "D"):
        with pytest.raises((TypeError, ValueError)):
            run(invalid)


@pytest.mark.parametrize("kind", ["numeric", "contrast"])
def test_row_program_rechecks_live_borrowed_values_even_for_zero_coefficients(kind):
    # Keep the intercept so the numeric case is a structured design. In
    # the contrast case only the table is mutable, not the factor codes.
    codes = np.frombuffer(CODES.tobytes(), dtype=CODES.dtype)
    values = np.full((N if kind == "numeric" else 3, 1), 2.)
    term = ("n", 0, values) if kind == "numeric" else ("f", 0, codes, values)
    D = _core.Design(N, 2, [(0, 1, []), (1, 1, [term])])
    ops = np.array([[1, 0, 0], [2, 1, -1]], dtype=np.intc)
    b = np.zeros(2)

    def run(root=0):
        # Choose sum(D @ b) or the independent sum of ones.
        records = np.array([[0, -1, -1, root]], dtype=np.intc)
        return _core.tile_expr((D,), (b, np.ones(N)), ops, records, 1)

    assert _core.struct_ok(D, _core.TABLE_CAP) == 1
    assert _core.struct_ok(D, 0) == 0
    assert run() == (0.,)
    values[-1, 0] = np.nan
    assert run() is None
    assert run(1) == (N,)
    assert _core.struct_ok(D, _core.TABLE_CAP) == 0
    values[-1, 0] = 3.  # The last factor level occurs exactly once.
    b[1] = 1.
    assert run() == (2 * N + 1,)
    assert _core.struct_ok(D, _core.TABLE_CAP) == 1


def test_grouped_transpose_accepts_implicit_ones_and_checks_membership():
    D = _core.Design(N, 5, TERMS)
    X = _core.fill(D, 1)
    for w in (None, np.array([1., -2., 3., 4.])):
        got = _core.rows(1, D, w, CODES, 4, 1)
        want = np.zeros((4, 5))
        np.add.at(want, CODES - 1, X if w is None else w[:, None] * X)
        np.testing.assert_array_equal(got.T, want)
    np.testing.assert_array_equal(_core.rows(1, D, None, None, 1, 1)[:, 0], X.sum(0))
    for codes, G in ((CODES, 2), (CODES - 1, 3), (CODES[:-1], 3), (CODES, -1)):
        with pytest.raises((ValueError, RuntimeError)):
            _core.rows(1, D, None, codes, G, 1)
    empty = _core.Design(0, 1, [(0, 1, [])])
    assert _core.rows(1, empty, None, CODES[:0], 0, 1).shape == (1, 0)


def test_a_design_keeps_what_it_checked():
    # the arrays outlive the list, and a later change of the index map cannot send a kernel out of its buffers
    codes, columns, terms = CODES.copy(), MAP.copy(), []
    terms.append((0, 2, [("f", 0, codes, (columns, 2))]))
    D = _core.Design(N, 2, terms)
    want = _core.fill(D, 1)
    for E in (copy.copy(D), copy.deepcopy(D), pickle.loads(pickle.dumps(D))):
        np.testing.assert_array_equal(_core.fill(E, 1), want)
    columns[:] = 10**6
    del codes, terms[:]
    np.testing.assert_array_equal(_core.fill(D, 1), want)


def test_a_copy_is_the_design_that_was_checked():
    columns, codes, table = MAP.copy(), CODES.copy(), np.arange(6.0).reshape(3, 2)  # (C order: the design has a copy)
    components = [("f", 0, codes, (columns, 2))]
    terms = [(0, 2, components), (2, 2, [("f", 0, codes, table)]), (4, 2, [("n", 1, X.tolist())])]
    D = _core.Design(N, 6, terms)
    want = _core.fill(D, 1)
    columns[:], table[:] = 0, -1.0
    components.clear()
    del terms[1:]
    D.terms.clear()
    D.terms[0][2].clear()
    for terms in (D.terms, D.__reduce__()[1][2]):
        for _, _, (component,) in terms[:1]:
            given = component[3][0]
            given.setflags(write=True)
            given[:] = 10**6
    assert len(D.terms) == 3
    for E in (D, copy.copy(D), copy.deepcopy(D), pickle.loads(pickle.dumps(D)), _core.Design(N, 6, D.terms)):
        np.testing.assert_array_equal(_core.fill(E, 1), want)


@pytest.mark.parametrize("levels", [4095, 4096, 4097])
def test_row_program_does_not_require_joint_level_table(levels):
    # One active interaction column, even when the joint domain exceeds
    # the table budget. Only the first observation has both factors active.
    def factor(j, codes, size):
        mapping = np.full(size, -1, dtype=np.int32)
        mapping[0] = 0
        return ("f", j, np.array(codes, dtype=np.int32), (mapping, 1))

    terms = [factor(0, [1, 2, 1, 2], 2048), factor(1, [1, 1, 2, 2], levels)]
    design = _core.Design(4, 1, [(0, 1, terms)])
    assert _core.struct_ok(design, _core.TABLE_CAP) == int(levels <= 4096)
    assert _core.rows_ok(design)
    ops = np.array([[2, 0, -1]], dtype=np.intc)
    results = np.array([[0, 0, -1, 0]], dtype=np.intc)
    score, = _core.tile_expr((design,), (np.arange(3., 7.),), ops, results, 1)
    np.testing.assert_array_equal(score, [3.])
    assert _core.struct_ok(design, _core.TABLE_CAP) == int(levels <= 4096)
