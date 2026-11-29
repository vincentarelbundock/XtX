// Diagrams of the site pages (out-of-core.typ, architecture.typ), in the style
// of fit/fit_diagrams.typ: `site-diagram("remote-flow")`, `"crossprod"`,
// `"remote-compress"`.
#import "/fit/fit_diagrams.typ": _diagram, _n as _n0, _sec, _e, _d, _lab

// narrower default nodes than on the fit pages: these diagrams are wider
#let _n(pos, kind, title, width: 106pt, ..args) = _n0(pos, kind, title, width: width, ..args)

#let _remote_flow = _diagram(
  _n((1.5, 0), "op", [`design_matrix(f, data)`, `lm_xtx(f, data)`, `glm_xtx(f, family, data)`], detail: [`data` is a DuckDB connection or Parquet paths], width: 175pt, name: <call>),
  _n((1, 1), "dec", [SQL computes it?], detail: [each variable of the model: columns, factors, arithmetic, `log()`, `exp()`], name: <var>),
  _n((2, 1), "dec", [`engine = "sql"`?], detail: [for a variable SQL cannot compute], name: <eng>),
  _n((3, 1), "op", [Error], name: <err>, width: 80pt),
  _n((0, 2), "op", [SQL expression], detail: [over the source], name: <sql>, width: 105pt),
  _n((2, 2), "op", [Evaluate in R], detail: [batches of `chunk_size` rows, into a temporary table that holds the data columns too; inputs of `poly()`, `ns()`, `scale()` read once], name: <ev>, width: 125pt),
  _n((0, 3), "op", [Read into R], detail: [levels of text columns, 2,000 sample rows, the number of rows], name: <lev>, width: 106pt),
  _n((1, 3), "op", [Remote design], detail: [source, plan, SQL of each variable; no rows], name: <des>),
  _n((2, 3), "dec", [One value per row?], name: <kind>),
  _n((3, 3), "op", [Lazy column], detail: [SQL that the queries reading it compute], name: <lazy>),
  _n((1, 4), "res", [Aggregates in the database], detail: [by factor cell (or pattern); R gets the cells, then the contrasts: $p times p$, a few numbers], name: <agg>, width: 130pt),
  _n((3, 4), "dec", [Values asked for?], detail: [`as.vector()`, `as.data.frame()`], name: <ask>),
  _n((2, 4), "res", [Stays in the database], detail: [a view for `fitted()`, `predict()`; a table with `col_compute()`], name: <stay>),
  _n((3, 5), "res", [Read into R], name: <read>, width: 100pt),
  _e(<call>, (1.5, 0.5), (1, 0.5), <var>),
  _e(<var>, <eng>, label: _lab[no], label-pos: 0.3),
  _e(<var>, (0, 1), <sql>, label: _lab[yes], label-pos: 0.3),
  _e(<eng>, <err>, label: _lab[yes], label-pos: 0.3),
  _e(<eng>, <ev>, label: _lab[no], label-pos: 0.3),
  _e(<ev>, <sql>),
  _e(<sql>, <lev>),
  _e(<lev>, <des>),
  _e(<des>, <kind>),
  _e(<kind>, <lazy>, label: _lab[yes], label-pos: 0.3),
  _e(<kind>, (2, 3.55), (1, 3.55), <agg>, label: _lab[no], label-pos: 0.2),
  _e(<lazy>, <ask>),
  _e(<ask>, <stay>, label: _lab[no], label-pos: 0.3),
  _e(<ask>, <read>, label: _lab[yes], label-pos: 0.3),
)

#let _crossprod = _diagram(
  _n((1.5, 0), "op", [`crossprod(D)`, `crossprod(D, w * D)`], detail: [$X' W X$, a $p times p$ matrix in R], width: 150pt, name: <call>),
  _n((1.5, 1), "dec", [Remote design?], name: <rem>),
  _n((1, 2), "dec", [Structured kernels?], detail: [finite inputs, no overflow, $<= 2^23$ moments], name: <st>),
  _n((0, 2), "res", [Structured kernel], detail: [one pass: $w N_s N_t$ summed by factor cell; contrasts applied to the sums], name: <sk>, width: 110pt),
  _n((1, 3), "dec", [Row kernels?], detail: [design from a formula, $<= 32$ variables in a term], name: <rk>),
  _n((0, 3), "res", [Dense algebra], detail: [on `as.matrix(D)`], name: <dense>, width: 100pt),
  _n((1, 4), "res", [Row kernel], detail: [on the distinct rows if `xtx.dedup` is `TRUE`, or `"auto"` with $>= 4$ entries per row and $<=$ half the rows distinct; else on every row], name: <rw>, width: 160pt),
  _n((2.6, 2), "dec", [Compressed?], detail: [the next diagram], name: <cp>),
  _n((2.1, 3), "res", [One scan], detail: [`GROUP BY` the factors and numeric variables; product in R from the cells], name: <cells>),
  _n((3.1, 3), "res", [One statement], detail: [`GROUP BY GROUPING SETS` over the factor cells of each pair of terms; contrasts in R], name: <gs>),
  _sec((<sk>, <st>, <rk>, <dense>, <rw>), [Memory]),
  _sec((<cp>, <cells>, <gs>), [Database]),
  _e(<call>, <rem>),
  _e(<rem>, <st>, corner: left, label: _lab[no], label-pos: 0.3),
  _e(<rem>, <cp>, corner: right, label: _lab[yes], label-pos: 0.3),
  _e(<st>, <sk>, label: _lab[yes], label-pos: 0.3),
  _e(<st>, <rk>, label: _lab[no], label-side: right, label-pos: 0.3),
  _d(<sk>, (0, 2.55), (1, 2.55), <rk>, label: _lab[not finite], label-side: right, label-pos: 0.45),
  _e(<rk>, <dense>, label: _lab[no], label-pos: 0.3),
  _e(<rk>, <rw>, label: _lab[yes], label-side: right, label-pos: 0.3),
  _e(<cp>, (2.1, 2), <cells>, label: _lab[yes], label-pos: 0.85),
  _e(<cp>, (3.1, 2), <gs>, label: _lab[no], label-pos: 0.85),
)

#let _remote_compress = _diagram(
  _n((0, 0), "op", [`crossprod()`, `colSums()`, `lm_xtx()`, `glm_xtx()`], detail: [an operation on a remote design], width: 105pt, name: <call>),
  _n((1, 0), "dec", [Never?], detail: [`xtx.remote_compress = FALSE` (or `compress = FALSE`), rows kept with `na.pass`, or fewer than 2 rows], width: 125pt, name: <off>),
  _n((2, 0), "dec", [Always?], detail: [`xtx.remote_compress = TRUE` (or `compress = TRUE`): limit is the number of rows], width: 125pt, name: <on>),
  _n((3, 0), "op", [Rule of the operation], detail: [`colSums()`, `colMeans()`: never · `crossprod()`: 8 numeric columns, 1% of the rows · `glm_xtx()`: 20% · `lm_xtx()`: 0.1% · weighted `lm_xtx()`: 8 numeric columns, 0.1%], width: 145pt, name: <rule>),
  _n((2, 1), "op", [Scan by pattern], detail: [`GROUP BY` the factors and numeric variables of the design], width: 125pt, name: <trial>),
  _n((3, 1), "dec", [Rule met?], detail: [enough numeric columns; no `DOUBLE` column with more distinct values than half a sample of rows; `approx_count_distinct()` $<=$ the rule's share of the rows and $<= 10^6$ (limit: half the rows, $<= 10^6$)], width: 145pt, name: <cond>),
  _n((2, 2), "dec", [Too many cells?], detail: [more than the limit, or as many as rows], width: 125pt, name: <lim>),
  _n((1, 2), "op", [Ordinary scan], detail: [`GROUP BY` the factor cells only], width: 125pt, name: <plain>),
  _n((2, 3), "res", [Compressed], detail: [computed in R from the cells], width: 125pt, name: <comp>),
  _e(<call>, <off>),
  _e(<off>, <on>, label: _lab[no], label-pos: 0.3),
  _e(<off>, <plain>, label: _lab[yes], label-pos: 0.2),
  _e(<on>, <trial>, label: _lab[yes], label-pos: 0.3),
  _e(<on>, <rule>, label: _lab[no], label-pos: 0.3),
  _e(<rule>, <cond>),
  _e(<cond>, <trial>, label: _lab[yes], label-pos: 0.3),
  _e(<cond>, (3, 1.55), (1, 1.55), <plain>, label: _lab[no], label-pos: 0.12),
  _e(<trial>, <lim>),
  _e(<lim>, <plain>, label: _lab[yes], label-pos: 0.55),
  _e(<lim>, <comp>, label: _lab[no], label-pos: 0.3),
)

#let _diagrams = (
  remote-flow: _remote_flow,
  crossprod: _crossprod,
  remote-compress: _remote_compress,
)

#let _alt = (
  remote-flow: "Flowchart of what runs in the database and in R for remote data. Each variable of the model is a SQL expression when SQL computes it. Otherwise it is evaluated in R, in batches, into a temporary table (an error with engine = 'sql'); the input columns of a transformation with fitted parameters are read into R once. R reads the levels of the factors, a sample of rows and the number of rows, and holds a remote design without rows. Sums and products are aggregates in the database, by factor cell, and only the cells come back. Results with one value per row are lazy SQL columns: read into R when their values are asked for, otherwise kept in the database as a view or a table.",
  crossprod: "Flowchart of crossprod() of a design. In memory: the structured kernel when it applies and its result is finite; otherwise the row kernel when the design comes from a formula with at most 32 variables in a term, on the distinct rows when the option xtx.dedup finds few of them; otherwise dense algebra. For a remote design: one scan grouped by the factors and numeric variables when the product is compressed, otherwise one statement with GROUP BY GROUPING SETS over the factor cells of each pair of terms, with the contrasts applied in R.",
  remote-compress: "Flowchart of the decision to compress an operation on a remote design. No compression when xtx.remote_compress is FALSE, rows with missing values are kept, or there are fewer than two rows. With TRUE the scan is always tried. With auto, the rule of the operation applies: never for column sums; for crossprod(), at least 8 numeric columns and patterns at most 1% of the rows; 20% for glm_xtx(); 0.1% for lm_xtx(). A DOUBLE column with many distinct values rules compression out, then an estimate of the number of patterns must be within the rule and at most one million. The scan groups by the factors and numeric variables, and falls back to the ordinary scan when it finds more cells than its limit.",
)

#let site-diagram(which) = context {
  let d = _diagrams.at(which)
  if target() == "html" {
    html.elem("div", attrs: (role: "img", aria-label: _alt.at(which), style: "margin: 1.2em 0; text-align: center"), html.frame(d))
  } else {
    align(center, d)
  }
}
