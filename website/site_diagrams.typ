// Diagrams of the Architecture page (architecture.typ), in the style
// of fit/fit_diagrams.typ: `site-diagram("crossprod")`,
// `"remote-compress"`.
#import "/fit/fit_diagrams.typ": _diagram, _n as _n0, _sec, _e, _d, _lab

// narrower default nodes than on the fit pages: these diagrams are wider
#let _n(pos, kind, title, width: 106pt, ..args) = _n0(pos, kind, title, width: width, ..args)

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
  crossprod: _crossprod,
  remote-compress: _remote_compress,
)

#let _alt = (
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
