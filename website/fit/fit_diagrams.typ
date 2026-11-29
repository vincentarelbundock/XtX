// Diagrams of the fits: lm_xtx.typ and glm_xtx.typ (`fit-diagram("lm")`,
// `"glm"`) and the fixed-effects solver (fixed_effects.typ, "Solver"):
// `solver-diagram("rows")`, `"sums"`, `"elimination"`, `"reduced"`,
// `"refinement"` and `"output"`. Drawn with fletcher; on the website (HTML)
// each is an inline SVG frame.
//
// Node kinds (fill, border): operations (slate), decisions (amber),
// numerical solvers (blue), results and hand-offs to the next step (green).
// A node has a title and, below it, muted details: conditions, thresholds
// and options. Dashed edges are fallbacks and loops.
#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge

#let _ink = rgb("#1E293B")
#let _muted = rgb("#64748B")
#let _line = rgb("#94A3B8")
#let _section = rgb("#F1F5F9")
#let _fill = (
  op: rgb("#F8FAFC"),
  dec: rgb("#FFFBEB"),
  sol: rgb("#EFF6FF"),
  res: rgb("#ECFDF5"),
)
#let _border = (
  op: rgb("#CBD5E1"),
  dec: rgb("#F5C451"),
  sol: rgb("#93C5FD"),
  res: rgb("#6EE7B7"),
)

#let _content(title, detail) = {
  set par(leading: 0.42em, justify: false)
  set align(center)
  text(10.5pt, weight: 500, fill: _ink, title)
  if detail != none {
    v(3pt, weak: true)
    block(text(8.8pt, fill: _muted, detail))
  }
}

// A node: position, kind, title, details
#let _n(pos, kind, title, detail: none, name: none, width: 121pt) = node(
  pos,
  _content(title, detail),
  name: name,
  fill: _fill.at(kind),
  stroke: 0.7pt + _border.at(kind),
  corner-radius: 5pt,
  inset: 7pt,
  width: width,
)

// A lightly shaded section around some nodes, labelled at its top left
#let _sec(nodes, label) = node(
  enclose: nodes,
  place(top + left, dx: -4pt, dy: -12pt, text(7.4pt, weight: 600, fill: _muted, tracking: 0.08em, upper(label))),
  fill: _section,
  stroke: none,
  corner-radius: 8pt,
  inset: 14pt,
  layer: -1,
)

// Edges: thin, muted, small arrowheads, orthogonal with rounded corners
#let _e(..args) = edge(..args, "-|>", stroke: 0.8pt + _line, label-fill: white)
#let _d(..args) = edge(..args, "-|>", stroke: (paint: _line, thickness: 0.8pt, dash: (2.5pt, 2pt)), label-fill: white)
#let _lab(s) = text(8.4pt, fill: _muted, s)

#let _diagram(..body) = {
  set text(font: "Inter", fill: _ink)
  show raw: set text(font: "DejaVu Sans Mono", size: 8pt)
  diagram(
    spacing: (20pt, 16pt),
    edge-corner-radius: 4pt,
    mark-scale: 70%,
    ..body,
  )
}

#let _rows = _diagram(
  _n((1, 0), "op", [`lm_xtx()`, `glm_xtx()`], name: <call>),
  _n((1, 1), "dec", [Where are the data?], name: <where>),
  _n((0, 2), "op", [Model frame], detail: [rows with a missing value dropped], name: <mf>),
  _n((2, 2), "op", [Remote frame], detail: [design as SQL; missing values filtered], name: <rf>),
  _n((0, 3), "op", [Drop singletons], detail: [repeat until none; GLM: also levels with $y$ all 0 or all 1], name: <ms>),
  _n((2, 3), "op", [Drop singletons], detail: [`GROUP BY … HAVING COUNT(*) = 1`, repeat], name: <ds>),
  _n((1, 4), "op", [Center numeric columns], detail: [variables far from zero ($|macron(x)| > s_x$), for accuracy; skipped unless the coefficients map back exactly · `xtx.fe_center`], width: 150pt, name: <ctr>),
  _n((1, 5), "res", [Sums over rows], name: <out>),
  _sec((<mf>, <ms>), [Memory]),
  _sec((<rf>, <ds>), [Database]),
  _e(<call>, <where>),
  _e(<where>, <mf>, corner: left, label: _lab[data frame], label-pos: 0.3),
  _e(<where>, <rf>, corner: right, label: _lab[DBI or Parquet], label-pos: 0.3),
  _e(<mf>, <ms>, label: _lab[unless `fixef.rm = "none"`], label-side: left),
  _e(<rf>, <ds>),
  _e(<ms>, <ctr>, corner: right),
  _e(<ds>, <ctr>, corner: left),
  _e(<ctr>, <out>),
)

#let _sums = _diagram(
  _n((1.75, 0), "op", [One weighted least squares step], detail: [response $z$, weights $w$ (GLM: working values)], width: 179pt, name: <step>),
  _n((0.5, 1), "op", [Cross-products], detail: [$X^top W X$, $X^top W z$], name: <mx>),
  _n((0.5, 2), "dec", [Structured kernel?], detail: [unless its memory would far exceed the result · `xtx.structured`], name: <st>),
  _n((0, 3), "op", [One pass, all FE], detail: [continuous: $sum w x$ per level; factors: per level and cell, contracted], width: 103pt, name: <one>),
  _n((1, 3), "op", [Row kernels], detail: [one pass per FE], width: 103pt, name: <rk>),
  _n((0.5, 4), "op", [Crosstabs], detail: [largest FE × others, others × others; sparse], name: <ct>),
  _n((3, 1), "op", [Cross-products], detail: [one scan; factor cells contracted in R], name: <dx>),
  _n((3, 2), "op", [Count levels], detail: [`COUNT(DISTINCT)` per FE], name: <cnt>),
  _n((2.5, 3), "op", [Largest FE], detail: [sums of $w$, $w[X z]$ per level: a table that stays in the database], width: 103pt, name: <big>),
  _n((3.5, 3), "op", [Other FE], detail: [the same sums, read into R], width: 103pt, name: <oth>),
  _n((1.75, 5), "res", [Elimination], name: <out>),
  _sec((<mx>, <one>, <rk>, <ct>), [Memory · C]),
  _sec((<dx>, <big>, <oth>), [Database · SQL]),
  _e(<step>, <mx>, corner: left),
  _e(<step>, <dx>, corner: right),
  _e(<mx>, <st>),
  _e(<st>, (0, 2), <one>, label: _lab[yes], label-pos: 0.85),
  _e(<st>, (1, 2), <rk>, label: _lab[no], label-pos: 0.85),
  _e(<one>, (0, 3.6), (0.5, 3.6), <ct>),
  _e(<rk>, (1, 3.6), (0.5, 3.6), <ct>),
  _e(<dx>, <cnt>),
  _e(<cnt>, <big>, corner: left),
  _e(<cnt>, <oth>, corner: right),
  _e(<ct>, (0.5, 4.55), (1.75, 4.55), <out>),
  _e(<big>, (2.5, 4.55), (1.75, 4.55), <out>),
  _e(<oth>, (3.5, 4.55), (1.75, 4.55), <out>),
)

#let _elimination = _diagram(
  _n((1, 0), "dec", [How many fixed effects?], name: <k>),
  _n((0, 1), "op", [Direct solve], detail: [sums divided by the level weights], name: <dir>),
  _n((2, 1), "op", [Eliminate largest FE], detail: [its block of $K$ is diagonal; database: $N$ is a table, read into R sparse], name: <el>),
  _n((2, 2), "op", [Fix references], detail: [one level per connected component set to zero], name: <ref>),
  _n((0, 2), "res", [Coefficients], name: <coef>),
  _n((2, 3), "res", [Reduced system], name: <red>),
  _e(<k>, <dir>, corner: left, label: _lab[one], label-pos: 0.3),
  _e(<k>, <el>, corner: right, label: _lab[several], label-pos: 0.3),
  _e(<dir>, <coef>),
  _e(<el>, <ref>),
  _e(<ref>, <red>),
)

#let _reduced = _diagram(
  _n((1, 0), "op", [Reduced system $R = A - N^top D^(-1) N$],
    detail: [one pass over $N$: $"diag"(R)$ and $P$, the cost of forming $R$; levels with $R_(j j) < 10^(-11) w_j$ set to zero],
    width: 213pt, name: <sys>),
  _n((1, 1), "dec", [Dense?], detail: [$P + m^3 slash 30 <= B = 25 "nnz"(N)$ · `xtx.fe_solver`, `xtx.fe_form_max`], width: 152pt, name: <dense>),
  _n((0, 2), "sol", [Dense Cholesky], detail: [pivoted: numerical rank; negligible pivots set to zero], name: <chol>),
  _n((2, 2), "dec", [Form $R$?], detail: [$P$ and IC(0) cost $<= B$, $"nnz"(R) <= "nnz"(N)$ · `xtx.fe_precond`], name: <form>),
  _n((1.45, 3), "op", [Sparse $R$, IC(0)], detail: [two FE: of $R$; more: of its block diagonal], width: 105pt, name: <ic>),
  _n((2.55, 3), "op", [Matrix-free, Jacobi], detail: [$R v = A v - N^top D^(-1) (N v)$], width: 105pt, name: <jac>),
  _n((2, 4), "sol", [Conjugate gradients], detail: [columns in blocks of four; backward error $<= 10^(-12)$; directions without curvature deflated], width: 152pt, name: <pcg>),
  _n((0, 4), "res", [Fixed-effect values], detail: [largest FE by substitution], name: <sol>),
  _sec((<chol>,), [Direct]),
  _sec((<form>, <ic>, <jac>, <pcg>), [Iterative]),
  _e(<sys>, <dense>),
  _e(<dense>, <chol>, corner: left, label: _lab[yes], label-pos: 0.25),
  _e(<dense>, <form>, corner: right, label: _lab[no], label-pos: 0.25),
  _e(<form>, (1.45, 2), <ic>, label: _lab[yes], label-pos: 0.8),
  _e(<form>, (2.55, 2), <jac>, label: _lab[no], label-pos: 0.8),
  _d(<ic>, <jac>, label: _lab[pivot $<= 0$], label-side: left, label-pos: 0.5),
  _e(<ic>, (1.45, 3.55), (2, 3.55), <pcg>),
  _e(<jac>, (2.55, 3.55), (2, 3.55), <pcg>),
  _e(<chol>, <sol>),
  _e(<pcg>, <sol>, label: _lab[converged], label-side: left),
)

#let _refinement = _diagram(
  _n((0, 0), "sol", [Coefficients], detail: [pivoted Cholesky of $X^top M X$; collinear columns dropped], width: 125pt, name: <coef>),
  _n((1, 0), "op", [Refine], detail: [residuals from the rows, one correction · `xtx.fe_refine`], width: 125pt, name: <ref>),
  _n((2, 0), "dec", [GLM?], width: 78pt, name: <glm>),
  _n((3, 0), "res", [Fit], width: 78pt, name: <fit>),
  _n((2, 1), "op", [Deviance], detail: [step halving if not finite or means invalid], width: 125pt, name: <dev>),
  _n((3, 1), "dec", [Converged?], detail: [$|Delta D| slash (0.1 + |D|) < epsilon$], width: 112pt, name: <conv>),
  _n((3, 2), "res", [Next step], detail: [new working weights: back to the sums], width: 112pt, name: <next>),
  _e(<coef>, <ref>),
  _e(<ref>, <glm>),
  _e(<glm>, <fit>, label: _lab[no], label-pos: 0.35),
  _e(<glm>, <dev>, label: _lab[yes], label-side: right, label-pos: 0.4),
  _e(<dev>, <conv>),
  _e(<conv>, <fit>, label: _lab[yes], label-side: right, label-pos: 0.4),
  _d(<conv>, <next>, label: _lab[no], label-side: right, label-pos: 0.4),
)

#let _output = _diagram(
  _n((1, 0), "res", [Fit], width: 78pt, name: <fit>),
  _n((0, 1), "op", [Cluster scores], detail: [with `vcov = ~cl`: $sum w e X$ per cluster, corrected for FE not nested in it], width: 146pt, name: <cl>),
  _n((2, 1), "dec", [Many levels in a database?], detail: [more than `xtx.fe_levels_max` (5e6)], width: 146pt, name: <big>),
  _n((1.5, 2), "op", [Values stay in a table], detail: [looked up by `fitted()`, `predict()`], width: 116pt, name: <tab>),
  _n((2.5, 2), "op", [Values in R], detail: [`fit$fixef`], width: 90pt, name: <r>),
  _e(<fit>, <cl>, corner: left),
  _e(<fit>, <big>, corner: right),
  _e(<big>, <tab>, corner: left, label: _lab[yes], label-pos: 0.25),
  _e(<big>, <r>, corner: right, label: _lab[no], label-pos: 0.25),
)

// lm_xtx() without fixed effects: the data (left), then least squares (right)
#let _lm = _diagram(
  _n((0.95, 0), "op", [`lm_xtx(y ~ x, data)`, `lm_xtx(D, y = )`], width: 150pt, name: <call>),
  _n((0.95, 1), "dec", [What is the input?], detail: [a formula with `| fe`: see Fixed effects], width: 150pt, name: <in>),
  _n((0, 2), "op", [Design matrix], detail: [$y$, weights, offset as vectors], width: 86pt, name: <pd>),
  _n((0.95, 2), "op", [Model frame], detail: [design built as `lm()` does], width: 86pt, name: <pm>),
  _n((1.9, 2), "op", [Remote design], detail: [response, weights, offset as SQL], width: 86pt, name: <pr>),
  _n((0.95, 3), "op", [Checks], detail: [one pass (one query): response, weights, number of observations], width: 150pt, name: <chk>),
  _n((0.95, 4), "dec", [Patterns or rows?], detail: [rows sharing design patterns are fitted as patterns: their design, weights and mean responses · `compress`], width: 150pt, name: <cmp>),
  _n((3.6, 0), "op", [Moments], detail: [$X^top W X$, $X^top W z$, $z^top W z$ (database: one scan); variables far from zero centered first · `xtx.fe_center`], width: 150pt, name: <mom>),
  _n((3.6, 1), "sol", [Pivoted Cholesky], detail: [a column is aliased when its residual variance is below tol times its variance; near the threshold, judged from the rows], width: 150pt, name: <chol>),
  _n((3.6, 2), "dec", [Well conditioned?], detail: [$kappa^2 <= 10^4$ and $"rss" > 10^(-6) z^top W z$], width: 150pt, name: <cond>),
  _n((3.1, 3), "op", [No pass over the rows], detail: [$"rss" = z^top W z - b^top X^top W z$], width: 88pt, name: <nop>),
  _n((4.1, 3), "op", [Refine], detail: [residuals from the rows, a correction of $b$ · `xtx.fe_refine`], width: 88pt, name: <ref>),
  _n((3.6, 4), "res", [Fit], detail: [coefficients, covariance, rss], width: 150pt, name: <fit>),
  _sec((<pd>, <pm>, <pr>, <chk>, <cmp>), [Data]),
  _sec((<mom>, <chol>, <cond>, <nop>, <ref>), [Least squares]),
  _e(<call>, <in>),
  _e(<in>, (0, 1), <pd>, label: _lab[design], label-pos: 0.3),
  _e(<in>, <pm>, label: _lab[data frame], label-side: left, label-pos: 0.5),
  _e(<in>, (1.9, 1), <pr>, label: _lab[DBI, Parquet], label-pos: 0.3),
  _e(<pd>, (0, 2.6), (0.95, 2.6), <chk>),
  _e(<pm>, <chk>),
  _e(<pr>, (1.9, 2.6), (0.95, 2.6), <chk>),
  _e(<chk>, <cmp>),
  _e(<cmp>, (2.5, 4), (2.5, 0), <mom>),
  _e(<mom>, <chol>),
  _e(<chol>, <cond>),
  _e(<cond>, (3.1, 2), <nop>, label: _lab[yes], label-pos: 0.85),
  _e(<cond>, (4.1, 2), <ref>, label: _lab[no], label-pos: 0.85),
  _e(<nop>, (3.1, 3.55), (3.6, 3.55), <fit>),
  _e(<ref>, (4.1, 3.55), (3.6, 3.55), <fit>),
)

// glm_xtx() without fixed effects: the data (left), then IRLS (right)
#let _glm = _diagram(
  _n((1, 0), "op", [`glm_xtx(y ~ x, family, data)`], detail: [a formula with `| fe`: see Fixed effects], width: 150pt, name: <call>),
  _n((1, 1), "op", [Design, response, weights, offset], detail: [vectors in memory, SQL for remote data], width: 150pt, name: <in>),
  _n((1, 2), "op", [Center numeric columns], detail: [once for the fit, unless `start` is given · `xtx.fe_center`], width: 150pt, name: <ctr>),
  _n((1, 3), "op", [Checks], detail: [one pass (one query): the family, sums of weights and responses], width: 150pt, name: <chk>),
  _n((1, 4), "dec", [Patterns or rows?], detail: [patterns when rows share a design and an offset, the deviance they leave out is finite and their starting values are valid · `compress`], width: 150pt, name: <cmp>),
  _n((3.6, 0), "op", [Working weights and responses], detail: [at the linear predictor; first, the family's starting means or `start`], width: 150pt, name: <work>),
  _n((3.6, 1), "sol", [Weighted least squares], detail: [as `lm_xtx()`: $X^top W X$, $X^top W z$, pivoted Cholesky (tol $10^(-9)$); rows revisited only when badly conditioned], width: 150pt, name: <wls>),
  _n((3.6, 2), "op", [Deviance], detail: [linear predictor and fitted means; step halving if not finite or means invalid], width: 150pt, name: <dev>),
  _n((3.6, 3), "dec", [Converged?], detail: [$|Delta D| slash (0.1 + |D|) < epsilon$, or `maxit`], width: 150pt, name: <conv>),
  _n((3.6, 4), "res", [Fit], detail: [then one pass: Pearson statistic, null deviance, log-likelihood], width: 150pt, name: <fit>),
  _sec((<in>, <ctr>, <chk>, <cmp>), [Data]),
  _sec((<work>, <wls>, <dev>, <conv>), [IRLS]),
  _e(<call>, <in>),
  _e(<in>, <ctr>),
  _e(<ctr>, <chk>),
  _e(<chk>, <cmp>),
  _e(<cmp>, (2.5, 4), (2.5, 0), <work>),
  _e(<work>, <wls>),
  _e(<wls>, <dev>),
  _e(<dev>, <conv>),
  _e(<conv>, <fit>, label: _lab[yes], label-side: left, label-pos: 0.45),
  _d(<conv>, <work>, bend: -55deg, label: _lab[no: next iteration], label-side: right),
)

#let _alt = (
  lm: "Diagram: lm_xtx() takes a design matrix with its response, a formula with a data frame, or a formula with remote data (a formula with fixed effects has its own page). One pass checks the response and weights, and rows that share design patterns are fitted as patterns. The moments X'WX, X'Wz and z'Wz are computed, with numeric variables far from zero centered first, and a pivoted Cholesky drops aliased columns. A well-conditioned fit needs no other pass over the rows; otherwise one refinement step corrects the coefficients from the residuals.",
  glm: "Diagram: glm_xtx() builds the design, response, weights and offset (a formula with fixed effects has its own page), centers numeric variables once, checks the family in one pass, and fits patterns when rows share them. Each IRLS iteration computes working weights and responses, a weighted least squares step as in lm_xtx(), and the deviance, with step halving if needed, until the deviance converges. One last pass computes the Pearson statistic, null deviance and log-likelihood.",
  rows: "Diagram: the fit starts from lm_xtx() or glm_xtx(). Data frames are prepared in memory, DBI connections and Parquet files in the database; on both sides rows with missing values and singletons are dropped. Numeric columns are then centered, and the fit goes on to the sums over rows.",
  sums: "Diagram: one weighted least squares step. In memory, C kernels compute the cross-products, the sums within levels (a structured kernel in one pass, or row kernels) and the crosstabs. In the database, SQL computes the cross-products and the sums within levels; those of the largest fixed effect stay in a table, the others are read into R. Both go on to the elimination.",
  elimination: "Diagram: with one fixed effect, its values are the sums divided by the level weights, and the fit goes on to the coefficients. With several, the largest is eliminated, one reference level per connected component is set to zero, and the fit goes on to the reduced system.",
  reduced: "Diagram: the reduced system R is scanned once for its diagonal and the cost of forming it, and redundant levels are set to zero. A dense pivoted Cholesky is used when cheap enough; otherwise conjugate gradients run on the formed sparse R with an incomplete Cholesky preconditioner, or without forming R with a Jacobi preconditioner, which is also the fallback when the incomplete factorization fails. Directions without curvature are deflated. The result is the values of the fixed effects.",
  refinement: "Diagram: a pivoted Cholesky gives the coefficients, one refinement step corrects them from residuals computed on the rows, and a linear model is done. A GLM computes its deviance, with step halving if needed, and repeats the step with new working weights until the deviance converges.",
  output: "Diagram: after the fit, cluster scores are computed when the covariance is clustered. In a database, the values of a fixed effect with more levels than xtx.fe_levels_max stay in a table; otherwise they are read into R as fit$fixef.",
)

#let _diagrams = (
  lm: _lm,
  glm: _glm,
  rows: _rows,
  sums: _sums,
  elimination: _elimination,
  reduced: _reduced,
  refinement: _refinement,
  output: _output,
)

#let solver-diagram(which) = context {
  let d = _diagrams.at(which)
  if target() == "html" {
    html.elem("div", attrs: (role: "img", aria-label: _alt.at(which), style: "margin: 1.2em 0; text-align: center"), html.frame(d))
  } else {
    align(center, d)
  }
}

// The same, under the name used on the lm_xtx() and glm_xtx() pages
#let fit-diagram = solver-diagram
