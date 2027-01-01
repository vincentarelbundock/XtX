// Diagrams of the Architecture page (architecture.typ), in the style
// of fit/fit_diagrams.typ: `site-diagram("overview")`.
#import "/fit/fit_diagrams.typ": _diagram, _n, _e

// One box per stage, with its examples as text. Only the execution forks.
#let _overview = {
  let wide = 426pt
  let half = 195.6pt
  _diagram(
    _n((0.5, 0), "op", [Formula and data], detail: [`y ~ x * f` in R or Python \ Data frame, local database or database server], width: wide, name: <input>),
    _n((0.5, 1), "op", [Design $X$], detail: [Factor levels, numeric variables, contrasts, column layout \ The matrix is described, not filled], width: wide, name: <design>),
    _n((0.5, 2), "op", [Break the mathematics into primitives], detail: [
      Per row: #h(3pt) $X b$ #h(7pt) $u = g(X b, y, w)$ #h(7pt) $"diag"(X V X^top)$ \
      Totals, overall or by group: #h(3pt) $sum_i u_i$ #h(7pt) $X^top u$ #h(7pt) $X^top "diag"(u) Z$
    ], width: wide, name: <split>),
    _n((0.5, 3), "op", [Plan], detail: [Compute repeated expressions once, skip zeros and unused results, \ share passes over the rows, choose a method for each product], width: wide, name: <plan>),
    _n((0, 4), "sol", [In memory: C], detail: [BLAS for numeric columns, \ sums by level for factors], width: half, name: <c>),
    _n((1, 4), "sol", [In the database: SQL], detail: [DuckDB, SQLite, PostgreSQL, \ MySQL, Spark, …], width: half, name: <sql>),
    _n((0.5, 5), "res", [Small result in R or Python], detail: [Your code solves, iterates and reports], width: wide, name: <out>),
    _e(<input>, <design>),
    _e(<design>, <split>),
    _e(<split>, <plan>),
    _e((<plan.south>, "-|", <c.north>), <c>),
    _e((<plan.south>, "-|", <sql.north>), <sql>),
    _e(<c>, (<out.north>, "-|", <c.south>)),
    _e(<sql>, (<out.north>, "-|", <sql.south>)),
  )
}

#let _diagrams = (
  overview: _overview,
)

#let _alt = (
  overview: "From top to bottom: a formula and data in a data frame or a database; a design that describes the matrix without filling it; the mathematics broken into primitives, which give one value per row or totals; a plan that removes repeated and unused work; execution in memory with C, or in the database with SQL; a small result in R or Python.",
)

#let site-diagram(which) = context {
  let d = _diagrams.at(which)
  if target() == "html" {
    html.elem("div", attrs: (role: "img", aria-label: _alt.at(which), style: "margin: 1.2em 0; text-align: center"), html.frame(d))
  } else {
    align(center, d)
  }
}
