"""Small exact and independent checks of crossed maps and weighted diagonals."""
from fractions import Fraction

import numpy as np
import XtX

checks = 0


def same(label, actual, expected):
    global checks
    np.testing.assert_array_equal(actual, expected, err_msg=label)
    checks += 1


def summaries(X, Z, w, b):
    return dict(score=X.T @ (X @ b), gram=X.T @ (w[:, None] * X),
                mixed=X.T @ (w[:, None] * Z), again=X.T @ (X * w[:, None]))


def build(n, terms):
    """Form every dense column by evaluating each indicated row of its table."""
    blocks, dense = [], []
    for nums, *factors in terms:
        axes, data = [], []
        for source, index, table in factors:
            if table.ndim == 1:
                axes.append(dict(codes=source, map=table))
                data.append((table[index, None] == np.arange(table.max()+1)).astype(float))
            else:
                axes.append(dict(codes=source, encoding=table))
                data.append(table[index])
        a = np.column_stack(nums) if nums else np.ones((n, 1))
        for d in data:
            a = np.column_stack([a * col[:, None] for col in d.T])
        block = dict(names=[f"x{len(blocks)}_{j}" for j in range(a.shape[1])], values=nums)
        if axes:
            block["factors"] = axes
        dense.append(a)
        blocks.append(block)
    return XtX.from_blocks(blocks, n=n), np.column_stack(dense)


def exercise(plan, case, X, A, Z, B, by, labels):
    i = np.arange(len(A))
    b = np.arange(X.p) % 7 - 3.
    w = i % 5 - 2.
    tag = case + " "
    same(tag+"design", np.asarray(X), A)
    same(tag+"projection", X @ b, A @ b)
    same(tag+"score", X.T @ w, A.T @ w)
    same(tag+"diagonal", XtX.gram_diagonal(X, weights=w), np.sum(A*A*w[:, None], axis=0))
    for scale in (np.ones(len(A)), i % 3 - 1.):
        start = scale[:, None] * X
        left = scale[:, None] * A
        pick = [X.p-1, 0, 1, X.p-1]
        same(tag+"scaled Gram", start.crossprod(weights=w), left.T @ (w[:, None]*left))
        same(tag+"selected scales", XtX.gram_diagonal(start[:, pick], weights=w),
             np.sum(left[:, pick]**2*w[:, None], axis=0))
    for groups in (None, by):
        if groups is None:
            expect = summaries(A, B, w, b)
        else:
            parts = [summaries(A[labels==k], B[labels==k], w[labels==k], b) for k in range(groups.G)]
            expect = {k:np.stack([q[k] for q in parts]) for k in parts[0]}
        same(tag+"Gram", X.crossprod(weights=w, by=groups), expect["gram"])
        same(tag+"rectangular", X.crossprod(Z, weights=w, by=groups), expect["mixed"])
        step = plan.bind({"X":X, "Z":Z}, by=groups)
        for out in ("score", None, "mixed", "again", None):
            got = step(w=w, b=b, outputs=out)
            for key in expect if out is None else [out]:
                same(tag+"prepared "+key, got[key], expect[key])
        got["again"].fill(-999.)
        same(tag+"alias", got["gram"], expect["gram"])
        same(tag+"repeat", step(w=w, b=b)["again"], expect["again"])
    for bad in (np.nan, np.inf, -np.inf):
        ww = w.copy()
        ww[0] = bad
        bb = b.copy()
        bb[1] = bad
        with np.errstate(invalid="ignore"):
            same(tag+"implicit projection", X @ bb, np.sum(A*bb, axis=1))
            same(tag+"implicit score", X.T @ ww, np.sum(A*ww[:, None], axis=0))
            same(tag+"implicit diagonal", XtX.gram_diagonal(X, weights=ww),
                 np.sum(A*(ww[:, None]*A),axis=0))
            same(tag+"implicit Gram", X.crossprod(weights=ww), A.T @ (ww[:, None]*A))


def exact():
    # The first pair has individual products exceeding binary64 range.
    # The other two groups leave a product residual and a subnormal.
    f = np.array([1, 1, 1, 0, 0, 2])
    h = np.array([0, 0, 0, 1, 1, 0])
    d = 2.**-27
    x = np.array([2.**100, 1., 2.**100, 1+d, 1., 1.])
    w = np.array([2.**900, 1., -2.**900, 1-d, -1., 2.**-1074])
    m = np.array([0, 1, 2])
    a = f, f, m
    b = h, h, m[:2]
    s = f, f, np.array([[1., 0.], [0., 1.], [-1., -1.]])
    X,A = build(len(f), [([],), ([], a, b), ([x], a, b), ([x], s)])
    frac = np.vectorize(Fraction.from_float, otypes=[object])
    E, W = frac(A), frac(w)
    gram = (E.T @ (W[:,None]*E)).astype(float)
    same("exact Gram", X.crossprod(weights=w), gram)
    same("exact diagonal", XtX.gram_diagonal(X, weights=w), np.diag(gram))
    same("exact score", X.T @ w, (E.T @ W).astype(float))


def exceptional_sources():
    i = np.arange(17)
    g, h = i%3, (i//3)%2
    x, w = i%5-2., i%7-3.
    a, b = (g,g,np.array([-1,0,1])), (h,h,np.array([0,1]))
    for bad in (np.inf,-np.inf,np.nan):
        for at in (0,1,2):
            for source in ("numeric","outer"):
                v, scale = x.copy(), np.ones(len(i))
                if source == "numeric":
                    v[at] = bad
                else:
                    scale[at] = bad
                with np.errstate(invalid="ignore"):
                    D, M = build(len(i), [([],),([v], a,b),([],a,b)])
                    D, M = scale[:,None]*D, scale[:,None]*M
                    tag = f"{source} {bad} {at} "
                    same(tag+"values", np.asarray(D), M)
                    same(tag+"score", D.T@w, np.sum(M*w[:,None],axis=0))
                    same(tag+"diagonal", XtX.gram_diagonal(D,weights=w), np.sum(M*(w[:,None]*M),axis=0))
                    same(tag+"Gram", D.crossprod(weights=w), M.T@(w[:,None]*M))


def grouped_retry(plan):
    # Two overflowing terms exactly cancel, leaving row 6's contribution.
    # The grouping fixes the sign of a signed term but only one component
    # of the interaction. Both prepared designs point to the same storage.
    i = np.arange(27)
    g,h = i%3,i%2
    x = np.ones(len(i))
    x[[0,12]] = 2.**99
    w = np.zeros(len(i))
    w[[0,6,12]] = [2.**900,1.,-2.**900]
    G = XtX.design_groups(x[:,None], g, levels={"id":range(4)})
    a = G,g,np.array([1,0,-1,2])
    c = h,h,np.arange(2)
    signed = G,g,np.array([[1.,-1.],[0.,1.],[-1.,1.],[0.,0.]])
    X,A = build(len(x), [([],), ([x],a,c), ([x],signed)])
    v = np.outer(A[6], A[6])
    for by in (None,G):
        expected = v if by is None else np.stack([v]+[np.zeros_like(v)]*3)
        same("grouped retry", X.crossprod(weights=w, by=by), expected)
        step = plan.bind({"X":X,"Z":X}, by=by)
        got = step(w=w, b=np.zeros(X.p))
        for key in ("gram","mixed","again"):
            same("prepared retry "+key, got[key], expected)


def extremes():
    # The level grid cannot fit in a signed 32-bit integer. One map
    # omits every observed level and leaves an empty output column.
    m = np.full(50000, -1, dtype=np.int32)
    m[[1, -1]] = [1, 0]
    f, g = np.array([0, 1, 49999]), np.array([0, 49999, 1])
    x = np.array([1., -1., 2.])
    w = np.array([-1., 2., 1.])
    a = f, f, m
    b = g, g, np.minimum(m,0)
    c = f, f, np.array([-1, -1, 0] + [-1]*49997)
    D, A = build(len(f), [([], a,b), ([x], b,a), ([], c,b)])
    same("grid design", np.asarray(D), A)
    same("grid Gram", D.crossprod(weights=w), A.T@(w[:,None]*A))
    same("grid diagonal", XtX.gram_diagonal(D, weights=w), np.sum(A*A*w[:,None],axis=0))
    same("grid projection", D @ np.ones(D.p), A.sum(axis=1))
    same("grid score", D.T @ w, A.T @ w)


def main():
    plan = XtX.design_compile(summaries, designs=("X", "Z"), rows=("w",))
    for n in (13, 113):
        i = np.arange(n)
        x = i%9 - 4.
        f = i%4
        h = (i//4)%4
        labels = np.where(i == n-1, 1, 0)
        G = XtX.design_groups(x[:,None], f, levels={"id":range(5)})
        H = XtX.design_groups(x[:,None], labels, levels={"id":range(3)})
        a = G, f, np.array([-1, 0, 1, 2, 3])
        c = h, h, np.arange(4)
        alias = G, f, np.array([2, 0, -1, 0, 3])
        t = G, f, np.array([[1., 0.], [0., 1.], [-1., -1.], [1., -1.], [0., 0.]])
        dense = h, h, np.array([[.25, 0.], [1., .5], [0., 0.], [-1., -2.]])
        Z, B = build(n, [([], c, a), ([x], a, c)])
        variants = dict(
            crossed=[([],), ([], a), ([], a, c), ([x], a, c)],
            permuted=[([],), ([], a), ([], a, c), ([x], c, a)],
            alias=[([],), ([], a), ([], a, c), ([x], alias, c)],
            repeated=[([], a, alias), ([x], a, alias), ([], alias, c)],
            signed=[([],), ([], a), ([], a, c), ([x], t)],
            dense=[([x, x], alias, dense), ([], t, c)],
            triple=[([], c, a, alias), ([x], c, a, alias)],
        )
        for key, terms in variants.items():
            X, A = build(n, terms)
            for by, lab in ((G,f), (H,labels)):
                exercise(plan, f"{n} {key} {by.G}", X,A,Z,B,by,lab)
    exact()
    grouped_retry(plan)
    exceptional_sources()
    extremes()
    print(f"{checks} checks passed")


if __name__ == "__main__":
    main()
