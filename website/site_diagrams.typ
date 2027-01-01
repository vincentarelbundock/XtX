// Diagrams of the Architecture page (architecture.typ), in the style
// of fit/fit_diagrams.typ: `site-diagram("overview")`.
#import "/fit/fit_diagrams.typ": _ink, _muted, _line, _section, _fill, _border, _content

// The overview is a stack of stages, each a shaded panel of cards, joined by
// arrows. Plain grids keep the cards aligned.
#let _card(kind, title, detail) = block(
  width: 100%,
  height: 100%,
  fill: _fill.at(kind),
  stroke: 0.7pt + _border.at(kind),
  radius: 5pt,
  inset: (x: 6pt, y: 7pt),
  align(center + horizon, _content(title, detail)),
)

#let _stage(label, note, columns, ..cards) = block(
  width: 100%,
  fill: _section,
  radius: 8pt,
  inset: 10pt,
  {
    grid(
      columns: (auto, 1fr),
      column-gutter: 8pt,
      align: bottom,
      text(8.6pt, weight: 600, fill: _ink, label),
      text(8.6pt, fill: _muted, note),
    )
    v(7pt)
    grid(columns: (1fr,) * columns, gutter: 7pt, ..cards)
  },
)

#let _down = align(center, block(above: 3pt, below: 3pt, {
  line(angle: 90deg, length: 9pt, stroke: 0.9pt + _line)
  v(0pt, weak: true)
  polygon(fill: _line, (0pt, 0pt), (7pt, 0pt), (3.5pt, 5pt))
}))

#let _overview = block(width: 496pt, {
  set text(font: "Inter", fill: _ink)
  set align(left)
  set block(spacing: 0pt)
  show raw: set text(font: "DejaVu Sans Mono", size: 8pt)
  let row(h, ..c) = c.pos().map(x => block(height: h, width: 100%, x))
  _stage([1. Inputs], [A formula and the rows it refers to], 4, ..row(50pt,
    _card("op", [Formula], [R or Python \ `y ~ x * f`]),
    _card("op", [Data frame], [R, pandas, polars, …]),
    _card("op", [Local database], [DuckDB, SQLite, Parquet files, …]),
    _card("op", [Database server], [PostgreSQL, MySQL, Spark, …]),
  ))
  _down
  _stage([2. Design $X$], [Describes the matrix without filling it], 4, ..row(50pt,
    _card("op", [Factors], [One level per row, not many 0/1 columns]),
    _card("op", [Numeric variables], [Kept once, even if used in several terms]),
    _card("op", [Contrasts], [How levels become columns]),
    _card("op", [Layout], [Which columns belong to which term]),
  ))
  _down
  _stage([3. Your mathematics], [Ordinary matrix code, here for a logistic regression], 3, ..row(50pt,
    _card("dec", [Probabilities], [$p = "expit"(X b)$]),
    _card("dec", [Gradient], [$X^top (p - y)$]),
    _card("dec", [Hessian], [$X^top "diag"(p (1 - p)) X$]),
  ))
  _down
  _stage([4. Break into primitives], [Totals can be for all rows or by group], 3, ..row(50pt,
    _card("sol", [Predict], [$X b$ \ one value per row]),
    _card("sol", [Row arithmetic], [$u = g(X b, y, w)$ \ `+ - * / exp log` …]),
    _card("sol", [Quadratic form], [$"diag"(X V X^top)$ \ one value per row]),
    _card("sol", [Sum], [$sum_i u_i$ \ one total]),
    _card("sol", [Score], [$X^top u$ \ one total per column]),
    _card("sol", [Cross-product], [$X^top "diag"(u) Z$ \ one total per pair of columns]),
  ))
  _down
  _stage([5. Plan], [Find the work that can be avoided], 4, ..row(62pt,
    _card("op", [Deduplicate], [$p$ appears in two results: compute it once]),
    _card("op", [Skip], [Zeros, results not requested, half of a symmetric matrix]),
    _card("op", [Share], [One pass over the rows for several results]),
    _card("op", [Choose], [The method that suits each product]),
  ))
  _down
  _stage([6. Execute], [Where the rows are], 2, ..row(76pt,
    _card("dec", [In memory: C], [Numeric columns: BLAS \ Factors: sums by level \ Otherwise: row by row, without the zeros]),
    _card("dec", [In the database: SQL], [`SELECT SUM(…) … GROUP BY …` \ DuckDB, SQLite, PostgreSQL, MySQL, Spark, … \ The rows stay there]),
  ))
  _down
  _stage([7. Result], [Back in R or Python], 1, ..row(40pt,
    _card("res", [Small arrays], [Apply the contrasts, label the columns. Your code solves, iterates and reports.]),
  ))
})

#let _diagrams = (
  // Fit the text column: a wider frame is shrunk by the browser, with blank space around it
  overview: scale(91%, reflow: true, _overview),
)

#let _alt = (
  overview: "Seven stages from top to bottom. 1, inputs: a formula in R or Python, and rows in a data frame, a local database or a database server. 2, design: factors, numeric variables, contrasts and column layout. 3, your mathematics: for a logistic regression, probabilities, gradient and Hessian. 4, primitives: predict, row arithmetic, quadratic form, sum, score and cross-product. 5, plan: deduplicate, skip, share and choose. 6, execute: in memory with C, or in the database with SQL. 7, small arrays return to R or Python.",
)

#let site-diagram(which) = context {
  let d = _diagrams.at(which)
  if target() == "html" {
    html.elem("div", attrs: (role: "img", aria-label: _alt.at(which), style: "margin: 1.2em 0; text-align: center"), html.frame(d))
  } else {
    align(center, d)
  }
}
