// Diagrams of the Architecture page (architecture.typ), in the style
// of fit/fit_diagrams.typ: `site-diagram("crossprod")`.
#import "/fit/fit_diagrams.typ": _diagram, _n, _sec, _e

#let _crossprod = _diagram(
  _n((1, 0), "op", [`crossprod(D, D * w)`], name: <call>, width: 150pt),
  _n((1, 1), "dec", [Where are the rows?], name: <where>),
  _n((0, 2), "op", [Shared C reducer], detail: [Use dense blocks, factor codes or row entries], name: <reduce>, width: 142pt),
  _n((2, 2), "op", [SQL aggregates], detail: [Sum weighted products by factor level], name: <sql>, width: 142pt),
  _n((0, 3), "op", [Check each cell], detail: [Retry uncertain sums with compensation or exact arithmetic], name: <check>, width: 142pt),
  _n((2, 3), "op", [Apply contrasts], detail: [Combine the returned sums in memory], name: <join>, width: 142pt),
  _n((1, 4), "res", [Weighted Gram matrix], detail: [$X' W X$], name: <out>, width: 150pt),
  _sec((<reduce>, <check>), [Memory]),
  _sec((<sql>, <join>), [Database]),
  _e(<call>, <where>),
  _e(<where>, <reduce>, corner: left),
  _e(<where>, <sql>, corner: right),
  _e(<reduce>, <check>),
  _e(<sql>, <join>),
  _e(<check>, <out>, corner: right),
  _e(<join>, <out>, corner: left),
)

#let _diagrams = (
  crossprod: _crossprod,
)

#let _alt = (
  crossprod: "In memory the C reducer checks each weighted sum and retries uncertain cells. For a remote design SQL sums the products and XtX applies the contrasts in memory.",
)

#let site-diagram(which) = context {
  let d = _diagrams.at(which)
  if target() == "html" {
    html.elem("div", attrs: (role: "img", aria-label: _alt.at(which), style: "margin: 1.2em 0; text-align: center"), html.frame(d))
  } else {
    align(center, d)
  }
}
