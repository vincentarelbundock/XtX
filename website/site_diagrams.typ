// Diagrams of the Architecture page (architecture.typ), in the style
// of fit/fit_diagrams.typ: `site-diagram("crossprod")`.
#import "/fit/fit_diagrams.typ": _diagram, _n as _n0, _sec, _e, _d, _lab

// narrower default nodes than on the fit pages: these diagrams are wider
#let _n(pos, kind, title, width: 106pt, ..args) = _n0(pos, kind, title, width: width, ..args)

#let _crossprod = _diagram(
  _n((1.5, 0), "op", [`crossprod(D)`, `crossprod(D, w * D)`], detail: [$X' W X$, a $p times p$ matrix], width: 150pt, name: <call>),
  _n((1.5, 1), "dec", [Remote design?], name: <rem>),
  _n((1, 2), "dec", [Structured kernels?], detail: [finite inputs, no overflow, $<= 2^23$ moments], name: <st>),
  _n((0, 2), "res", [Structured kernel], detail: [one pass: $w N_s N_t$ summed by factor cell; contrasts applied to the sums], name: <sk>, width: 110pt),
  _n((1, 3), "dec", [Row kernels?], detail: [design from a formula, $<= 32$ variables in a term], name: <rk>),
  _n((0, 3), "res", [Dense algebra], detail: [on `as.matrix(D)`], name: <dense>, width: 100pt),
  _n((1, 4), "res", [Row kernel], detail: [in R, on the distinct rows if `xtx.dedup` is `TRUE`, or `"auto"` when finding them costs less than it saves; else on every row], name: <rw>, width: 160pt),
  _n((2.3, 2), "res", [SQL statement], detail: [`GROUP BY` all the factors when they have few cells, else `GROUPING SETS` for the pairs of terms; contrasts applied in memory], name: <gs>),
  _sec((<sk>, <st>, <rk>, <dense>, <rw>), [Memory]),
  _sec((<gs>,), [Database]),
  _e(<call>, <rem>),
  _e(<rem>, <st>, corner: left, label: _lab[no], label-pos: 0.3),
  _e(<rem>, <gs>, corner: right, label: _lab[yes], label-pos: 0.3),
  _e(<st>, <sk>, label: _lab[yes], label-pos: 0.3),
  _e(<st>, <rk>, label: _lab[no], label-side: right, label-pos: 0.3),
  _d(<sk>, (0, 2.55), (1, 2.55), <rk>, label: _lab[not finite], label-side: right, label-pos: 0.45),
  _e(<rk>, <dense>, label: _lab[no], label-pos: 0.3),
  _e(<rk>, <rw>, label: _lab[yes], label-side: right, label-pos: 0.3),
)

#let _diagrams = (
  crossprod: _crossprod,
)

#let _alt = (
  crossprod: "Flowchart of crossprod() of a design. In memory: the structured kernel when it applies and its result is finite; otherwise the row kernel when the design comes from a formula with at most 32 variables in a term, in R on the distinct rows when the option xtx.dedup finds that this saves time; otherwise dense algebra. For a remote design: a SQL statement with GROUP BY over all the factors when they have at most 10,000 cells together, else with GROUPING SETS for the pairs of terms, with the contrasts applied in memory.",
)

#let site-diagram(which) = context {
  let d = _diagrams.at(which)
  if target() == "html" {
    html.elem("div", attrs: (role: "img", aria-label: _alt.at(which), style: "margin: 1.2em 0; text-align: center"), html.frame(d))
  } else {
    align(center, d)
  }
}
