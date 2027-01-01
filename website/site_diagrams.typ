// Diagrams of the Architecture page (architecture.typ), in the style
// of fit/fit_diagrams.typ: `site-diagram("overview")`.
#import "/fit/fit_diagrams.typ": _diagram, _n, _sec, _e

#let _overview = _diagram(
  _n((0, 0), "op", [Design], detail: [Factor codes, numeric variables, rules for the columns], name: <design>, width: 142pt),
  _n((2, 0), "op", [Operation], detail: [A product, or a function that returns several results], name: <call>, width: 142pt),
  _n((1, 1), "dec", [Where are the rows?], name: <where>),
  _n((0, 2), "op", [Plan], detail: [Share repeated work, skip unused results], name: <plan>, width: 142pt),
  _n((0, 3), "sol", [Sum], detail: [BLAS for numeric columns, sums by level for factors, else row by row], name: <sum>, width: 142pt),
  _n((0, 4), "op", [Check], detail: [Recompute cells with doubtful rounding], name: <check>, width: 142pt),
  _n((2, 2), "op", [Write SQL], detail: [For DuckDB, translated for other databases], name: <sql>, width: 142pt),
  _n((2, 3), "sol", [Sum], detail: [The database runs the query. The rows stay there.], name: <db>, width: 142pt),
  _n((2, 4), "op", [Finish], detail: [Apply the contrasts to the sums that come back], name: <finish>, width: 142pt),
  _n((1, 5), "res", [Small result], detail: [$X^top W X$, $X^top y$, sums by group], name: <out>, width: 142pt),
  _n((1, 6), "res", [Your code], detail: [Solve, iterate, report], name: <host>, width: 142pt),
  _sec((<plan>, <sum>, <check>), [Memory]),
  _sec((<sql>, <db>, <finish>), [Database]),
  _e(<design>, <where>, corner: right),
  _e(<call>, <where>, corner: left),
  _e(<where>, <plan>, corner: left),
  _e(<where>, <sql>, corner: right),
  _e(<plan>, <sum>),
  _e(<sum>, <check>),
  _e(<sql>, <db>),
  _e(<db>, <finish>),
  _e(<check>, <out>, corner: left),
  _e(<finish>, <out>, corner: right),
  _e(<out>, <host>),
)

#let _diagrams = (
  overview: _overview,
)

#let _alt = (
  overview: "A design and an operation lead to one question: where are the rows? In memory, the C core plans the work, sums with the method that suits each product, and checks the rounding. In a database, XtX writes SQL, the database sums, and XtX applies the contrasts. Both return a small result to your code.",
)

#let site-diagram(which) = context {
  let d = _diagrams.at(which)
  if target() == "html" {
    html.elem("div", attrs: (role: "img", aria-label: _alt.at(which), style: "margin: 1.2em 0; text-align: center"), html.frame(d))
  } else {
    align(center, d)
  }
}
