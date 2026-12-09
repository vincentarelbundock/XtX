"""Throwaway prototype (Kata xfhj): the remote SQL generator, from the spec alone.

Reads r/inst/remote-golden/specs.jsonl (the neutral description of each design
and the request of its product, written by R) and data.csv, and with only the
`duckdb` module and numpy:
  1. builds the base query and the scan statements (a port of xtx_sql_base(),
     xtx_sql_scan(), xtx_sql_moments(), xtx_sql_colsums()) and checks that the
     text equals the statements R sent (statements.txt);
  2. runs them and assembles X'X, X'y, ... (a port of the client algebra) and
     checks them against products.txt to 1e-10 relative.
Not part of the package. Run: python proto.py [path to r/inst/remote-golden]
"""
import json, math, os, re, sys
import duckdb
import numpy as np

MAX_CELLS = 2 ** 23     # xtx_sql_max_cells


class Spec:
    """The generator: statements and products from (spec, request)."""

    def __init__(self, spec, con):
        self.s, self.con = spec, con
        self.vars = spec["vars"]
        self.parts = spec["parts"]
        self.types = spec["source"]["types"]
        self.levels = [max(1, len(v["levels"] or [])) for v in self.vars]
        self.log = []                                   # statements run
        self.reserved = {r[0] for r in con.execute(
            "SELECT keyword_name FROM duckdb_keywords() WHERE keyword_category = 'reserved'").fetchall()}

    # -- SQL text ---------------------------------------------------------
    def quote(self, name):
        """DBI::dbQuoteIdentifier() of duckdb: quoted unless a plain word."""
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) and name.lower() not in self.reserved:
            return name
        return '"' + name.replace('"', '""') + '"'

    def key(self, v):
        q, ty = "s." + self.quote(v["col"]), self.types[v["col"]]
        if v["kind"] == "logical":
            return q if ty == "logical" else f"CASE WHEN {q} IS NULL THEN NULL WHEN {q} THEN 2 ELSE 1 END"
        return q if ty in ("character", "factor") else f"CAST({q} AS VARCHAR)"

    @staticmethod
    def vnames(j, sql):
        return [f"__xtx_v{j}" if len(sql) == 1 else f"__xtx_v{j}_{u + 1}" for u in range(len(sql))]

    def base(self, extra=(), asis=()):
        items = [(f"({e}) AS {n}" if n in asis else f"CAST(({e}) AS DOUBLE) AS {n}") for n, e in extra]
        for v in self.vars:
            if v["kind"] in ("factor", "logical"):
                items.append(f"{self.key(v)} AS __xtx_c{v['id']}")
            elif v["kind"] == "numeric":
                items += [f"{e} AS {n}" for e, n in zip(v["sql"], self.vnames(v["id"], v["sql"]))]
        if not items:
            items = ["1 AS __xtx_one"]
        return f"SELECT {', '.join(items)} FROM ({self.s['source']['select']}) AS s WHERE {self.s['filter']}"

    @staticmethod
    def prod(M, w=False, y=()):
        f = sorted(M) + list(y) + (["__xtx_w"] if w else [])
        return " * ".join(f) if f else "CAST(1 AS DOUBLE)"

    @staticmethod
    def missing(e):
        return f"CASE WHEN {e} IS NULL OR isnan({e}) THEN 1 ELSE 0 END"

    def cells(self, cap):
        """Keys of the cells of the scan: the factors and, compressed, the numeric columns."""
        if cap is None:
            return [], []
        st = [t for t in self.parts if t["cols"]]
        S = sorted({j for t in st for j in t["S"]})
        by = list(dict.fromkeys(m for t in st for m in t["M"]))
        return S, by

    def limit(self, cap):
        n = self.s["n"]
        return min(cap, n - 1) if n > 1 else cap

    # -- the scan (xtx_sql_scan) -------------------------------------------
    def scan(self, base, by=(), limit=None):
        sc = Scan(self, base, list(by), limit)
        return sc

    # -- running and decoding ----------------------------------------------
    def run(self, sql):
        self.log.append(sql)
        cur = self.con.execute(sql)
        names = [d[0] for d in cur.description]
        rows = cur.fetchall()
        res = {n: [r[i] for r in rows] for i, n in enumerate(names)}
        for n in names:
            m = re.fullmatch(r"__xtx_c(\d+)", n)
            if m:
                v = self.vars[int(m.group(1)) - 1]
                if v["kind"] == "factor":
                    pos = {l: k + 1 for k, l in enumerate(v["levels"])}
                    res[n] = [pos.get(None if x is None else str(x), math.nan) for x in res[n]]
                else:
                    res[n] = [math.nan if x is None else int(x) + (1 if isinstance(x, bool) else 0) for x in res[n]]
        return {n: np.array(c, dtype=object if n == "__xtx_g" else float) for n, c in res.items()}

    @staticmethod
    def level(res, S, strides):
        out = np.zeros(len(next(iter(res.values()))) if res else 0)
        for j, st in zip(S, strides):
            out = out + (res[f"__xtx_c{j}"] - 1) * st
        return out

    @staticmethod
    def fold(a, x, L):
        out = np.zeros(L)
        ok = ~np.isnan(a)
        np.add.at(out, a[ok].astype(int), x[ok])
        return out

    # -- X'WX, X'Wy, y'Wy (xtx_sql_moments) ----------------------------------
    def moments(self, q):
        st, p = self.parts, self.s["p"]
        if self.s["na"] != "omit":
            raise NotImplementedError("na.pass")
        ys, w, wy, cap = list(q["ys"]), q["w"], q["wy"], q["cap"]
        K, hasw = len(ys), w is not None
        wf = " * __xtx_w" if hasw else ""
        ye = [f"__xtx_y{k + 1}" for k in range(K)]
        live = [t for t, part in enumerate(st) if part["cols"]]
        S0, by = self.cells(cap)
        extra = list(zip(ye, ys)) + ([("__xtx_w", w)] if hasw else []) + ([("__xtx_wy", wy)] if wy else [])
        sc = self.scan(self.base(extra), by, cap)
        yprod = (lambda M, y: self.prod(M, hasw, [y])) if wy is None else (lambda M, y: self.prod(M, False, [y, "__xtx_wy"]))
        i_n, i_sw = sc.add(S0, "1"), sc.add(S0, "CAST(1 AS DOUBLE)" + wf)
        i_naw = sc.add(S0, self.missing("__xtx_w")) if hasw else None
        i_nay = [sc.add(S0, self.missing(e)) for e in ye]
        gid, hid = [], {}
        if cap is not None:
            cy = [sc.add(S0, yprod([], e)) for e in ye]
        else:
            if q["gram"]:
                for t in live:
                    for s in [s for s in live if s <= t]:
                        gid.append((s, t, sc.add(st[s]["S"] + st[t]["S"], self.prod(st[s]["M"] + st[t]["M"], hasw))))
            for t in live:
                for k in range(K):
                    hid[t, k] = sc.add(st[t]["S"], yprod(st[t]["M"], ye[k]))
        yid = {}
        if wy is None:
            for k in range(K):
                for l in range(k + 1):
                    yid[k, l] = yid[l, k] = sc.add(S0, f"{ye[l]} * {ye[k]}{wf}")
        sc.run()

        xtx = xty = yty = None
        if cap is not None:
            res = sc.get(i_n)[0]
            G = len(next(iter(res.values())))
            if G == 0 or G > self.limit(cap):
                return self.moments({**q, "cap": None})     # the trial gave up: the plain scan follows
            X = np.zeros((G, p))
            for t in st:
                if t["cols"]:
                    Ct = np.array(t["C"]).reshape(-1, len(t["cols"]))[self.level(res, t["S"], t["strides"]).astype(int)]
                    for m in sorted(t["M"]):
                        Ct = res[m][:, None] * Ct
                    X[:, [c - 1 for c in t["cols"]]] += Ct
            if q["gram"]:
                xtx = X.T @ (sc.get(i_sw)[1][:, None] * X)
            if K:
                xty = X.T @ np.column_stack([sc.get(i)[1] for i in cy])
        if q["gram"] and cap is None:
            xtx = np.zeros((p, p))
            for s, t, i in gid:
                Ts, Tt, (res, m) = st[s], st[t], sc.get(i)
                Cs, Ct = self.C(Ts), self.C(Tt)
                a = self.level(res, Ts["S"], Ts["strides"])
                cs, ct = [c - 1 for c in Ts["cols"]], [c - 1 for c in Tt["cols"]]
                if s == t:
                    xtx[np.ix_(cs, cs)] += Cs.T @ (self.fold(a, m, Ts["Lt"])[:, None] * Cs)
                else:
                    b = self.level(res, Tt["S"], Tt["strides"])
                    Mst = np.zeros((Ts["Lt"], Tt["Lt"]))
                    np.add.at(Mst, (a.astype(int), b.astype(int)), m)
                    blk = Cs.T @ Mst @ Ct
                    xtx[np.ix_(cs, ct)] += blk
                    xtx[np.ix_(ct, cs)] += blk.T
        sumw = sc.total(i_sw)
        if K:
            if cap is None:
                xty = np.zeros((p, K))
                for t in live:
                    for k in range(K):
                        res, m = sc.get(hid[t, k])
                        Tt = st[t]
                        xty[[c - 1 for c in Tt["cols"]], k] += self.C(Tt).T @ self.fold(
                            self.level(res, Tt["S"], Tt["strides"]), m, Tt["Lt"])
            miss = np.array([sc.total(i) > 0 for i in i_nay])
            xty[:, miss] = np.nan
            if wy is None:
                yty = np.array([[sc.total(yid[k, l]) for l in range(K)] for k in range(K)])
                yty[miss, :] = yty[:, miss] = np.nan
        if hasw and sc.total(i_naw) > 0:
            xtx = xtx * np.nan if xtx is not None else None
            xty = xty * np.nan if xty is not None else None
            yty = yty * np.nan if yty is not None else None
            sumw = math.nan
        return {"xtx": xtx, "xty": xty, "yty": yty, "n": sc.total(i_n), "sumw": sumw}

    @staticmethod
    def C(t):
        return np.array(t["C"], dtype=float).reshape(t["Lt"], len(t["cols"]))

    # -- column sums (xtx_sql_colsums), without cap and totals ---------------
    def colsums(self, q):
        st, p = self.parts, self.s["p"]
        if q["cap"] is not None or self.s["na"] != "omit":
            raise NotImplementedError("compressed or na.pass column sums")
        w, grouped, hasw = q["w"], q["group"] is not None, q["w"] is not None
        extra = ([("__xtx_g", q["group"])] if grouped else []) + ([("__xtx_w", w)] if hasw else [])
        sc = self.scan(self.base(extra, asis=["__xtx_g"]), ["__xtx_g"] if grouped else [], None)
        i_n = sc.add([], "1")
        i_w = sc.add([], self.missing("__xtx_w")) if hasw else None
        use = [t for t, part in enumerate(st) if part["cols"]]
        idt = {t: sc.add(st[t]["S"], self.prod(st[t]["M"], hasw)) for t in use}
        sc.run()
        naw = hasw and sc.total(i_w) > 0
        if not grouped:
            out = np.zeros(p)
            for t in use:
                Tt = st[t]
                res, m = sc.get(idt[t])
                out[[c - 1 for c in Tt["cols"]]] += self.C(Tt).T @ self.fold(self.level(res, Tt["S"], Tt["strides"]), m, Tt["Lt"])
            if naw:
                out[:] = np.nan
            return {"sums": out / self.s["n"] if q["mean"] else out}
        res_n, m_n = sc.get(i_n)
        ug = sorted(set(res_n["__xtx_g"]))
        pos = {g: k for k, g in enumerate(ug)}
        out = np.zeros((len(ug), p))
        for t in use:
            Tt = st[t]
            res, m = sc.get(idt[t])
            a = self.level(res, Tt["S"], Tt["strides"])
            A = np.zeros((len(ug), Tt["Lt"]))
            ok = ~np.isnan(a)
            np.add.at(A, ([pos[g] for g in res["__xtx_g"][ok]], a[ok].astype(int)), m[ok])
            out[:, [c - 1 for c in Tt["cols"]]] += A @ self.C(Tt)
        if naw:
            out[:] = np.nan
        if q["mean"]:
            n_by = np.zeros(len(ug))
            np.add.at(n_by, [pos[g] for g in res_n["__xtx_g"]], m_n)
            out = out / n_by[:, None]
        return {"sums": out, "keys": np.array(ug, dtype=float)}


class Scan:
    """One scan of the rows for many sums at once (xtx_sql_scan): items are
    (set of factors U, expression) and come back as the cells and the sums."""

    def __init__(self, g, base, by, limit):
        self.g, self.base, self.by, self.limit = g, base, by, limit
        self.cap = 256 if by else MAX_CELLS
        self.U, self.e, self.out = [], [], None

    def add(self, u, expr, agg=True):
        self.U.append(sorted(set(u)))
        self.e.append(f"SUM({expr})" if agg else expr)
        return len(self.e) - 1

    def cells(self, u):
        return float(np.prod([self.g.levels[j - 1] for j in u])) if u else 1.0

    def kcol(self, u):
        return [f"__xtx_c{j}" for j in u]

    def statement(self, items, sets):
        ge = list(dict.fromkeys(self.e[i] for i in items))
        keys = sorted({j for u in sets for j in u})
        kc = self.by + self.kcol(keys)
        mask = None
        if len(sets) > 1:
            mask = [sum(2 ** (len(keys) - 1 - keys.index(j)) for j in keys if j not in u) for u in sets]
            sel = kc + [f"CAST(GROUPING({', '.join(self.kcol(keys))}) AS INTEGER) AS __xtx_gs"]
            group = " GROUP BY GROUPING SETS (" + ", ".join(
                "(" + ", ".join(self.by + self.kcol(u)) + ")" for u in sets) + ")"
        else:
            sel, group = kc, (" GROUP BY ALL" if kc else "")
        sql = "SELECT " + ", ".join(sel + [f"{e} AS __xtx_m{k + 1}" for k, e in enumerate(ge)]) + f" FROM b{group}"
        if kc and self.limit is not None:
            lim = self.g.limit(self.limit)
            sql = (f"WITH b AS ({self.base}), c AS MATERIALIZED ({sql} LIMIT {lim + 1:.0f}) "
                   f"SELECT * FROM c WHERE (SELECT COUNT(*) FROM c) <= {lim:.0f}")
        else:
            sql = f"WITH b AS ({self.base}) {sql}"
        size = [self.cells(u) for u in sets]
        owner = []
        for i in items:
            ok = [k for k, v in enumerate(sets) if all(j in v for j in self.U[i])]
            owner.append(min(ok, key=lambda k: size[k]))        # (min keeps the first of ties, as which.min)
        return {"items": items, "col": [ge.index(self.e[i]) + 1 for i in items], "sql": sql, "owner": owner, "mask": mask}

    def plan(self):
        if not self.e:
            return []
        sets = []
        for u in self.U:
            if u not in sets:
                sets.append(u)
        top = [a for a in sets if not any(len(b) > len(a) and all(j in b for j in a) for b in sets)]
        every = sorted({j for u in self.U for j in u})
        if len(top) > 1 and self.cells(every) <= sum(self.cells(u) for u in top):
            top = [every]
        if (sum(self.cells(u) for u in top) * len(set(self.e)) <= self.cap and len(every) <= 30
                and (self.limit is None or len(top) == 1)):
            return [self.statement(list(range(len(self.e))), top)]
        key = [",".join(map(str, u)) for u in self.U]
        return [self.statement([i for i in range(len(key)) if key[i] == k], [self.U[key.index(k)]])
                for k in dict.fromkeys(key)]

    def run(self):
        self.out = [None] * len(self.e)
        for g in self.plan():
            res = self.g.run(g["sql"])
            if g["mask"] is None:
                parts = [res]
            else:
                gs = res["__xtx_gs"]
                parts = [{n: c[gs == m] for n, c in res.items()} for m in g["mask"]]
            for k, i in enumerate(g["items"]):
                r = parts[g["owner"][k]]
                m = np.nan_to_num(np.array(r[f"__xtx_m{g['col'][k]}"], dtype=float), nan=0.0)
                self.out[i] = (r, m)

    def get(self, i):
        return self.out[i]

    def total(self, i):
        return float(self.out[i][1].sum())


# -- the check ------------------------------------------------------------
def read_statements(path):
    lines, out, i = open(path).read().split("\n"), {}, 0
    while i < len(lines) and lines[i]:
        _, case, kind, k = lines[i].split(" ")
        out.setdefault(case, {})[kind] = lines[i + 1:i + 1 + int(k)]
        i += int(k) + 1
    return out


def read_products(path):
    lines, out = open(path).read().split("\n"), {}
    for i in range(0, len(lines) - 1, 2):
        _, case, key, nr, nc = lines[i].split(" ")
        v = [float.fromhex(x) for x in lines[i + 1].split()]
        out.setdefault(case, {})[key] = np.array(v).reshape(int(nc), int(nr)).T      # column-major
    return out


def main(d):
    con = duckdb.connect()
    con.execute(f"""CREATE TABLE d AS SELECT * FROM read_csv('{os.path.join(d, 'data.csv')}', header = true,
        columns = {{'y': 'DOUBLE', 'y2': 'DOUBLE', 'x1': 'DOUBLE', 'x2': 'DOUBLE', 'f1': 'VARCHAR', 'f2': 'VARCHAR',
        'f3': 'VARCHAR', 'f4': 'VARCHAR', 'lg': 'BOOLEAN', 'w': 'DOUBLE', 'g': 'INTEGER'}})""")
    stmts, prods = read_statements(os.path.join(d, "statements.txt")), read_products(os.path.join(d, "products.txt"))
    bad = 0
    for line in open(os.path.join(d, "specs.jsonl")):
        case = json.loads(line)
        g, q = Spec(case["spec"], con), case["request"]
        out = g.moments(q) if q["op"] == "moments" else g.colsums(q)
        ok_sql = g.log == stmts[case["name"]]["scan"]
        worst = 0.0
        for key, v in out.items():
            if v is None or key not in prods[case["name"]]:
                continue
            want = prods[case["name"]][key]
            v = np.atleast_2d(np.asarray(v, dtype=float))
            want = want.reshape(v.shape) if want.size == v.size else want
            scale = max(np.nanmax(np.abs(want)), 1e-300)
            worst = max(worst, float(np.nanmax(np.abs(v - want))) / scale)
        ok = ok_sql and worst <= 1e-10
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {case['name']:15s} statements {'equal' if ok_sql else 'DIFFER'}, "
              f"max relative difference of the products {worst:.1e}")
    print(f"{'all cases pass' if not bad else str(bad) + ' failing'}")
    return bad


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    sys.exit(1 if main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "..", "r", "inst", "remote-golden")) else 0)
