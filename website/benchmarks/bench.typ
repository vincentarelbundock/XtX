// Show benchmark results saved by `make bench` (website/benchmarks/run.R).
// Building the site never runs a benchmark: it reads results/<name>.csv.

#import "/.calepin/calepin.typ" as calepin

// Display an R script without running it: calepin executes every raw block
// whose language is an engine, so turn that off around this one.
#let bench-code(name) = {
  calepin.setup(fenced-chunks: false)
  raw(read("/benchmarks/" + name + ".R"), lang: "r", block: true)
  calepin.setup(fenced-chunks: true)
}

// Display a Python benchmark script (benchmarks/python/), the same way.
#let bench-code-py(name) = {
  calepin.setup(fenced-chunks: false)
  raw(read("/benchmarks/python/" + name + ".py"), lang: "python", block: true)
  calepin.setup(fenced-chunks: true)
}

#let bench-table(name, code-column: true) = {
  let rows = csv("/benchmarks/results/" + name + ".csv")
  let ncol = rows.at(0).len()
  let first(c) = if code-column { raw(c) } else { [#c] }
  table(
    columns: ncol,
    align: (left,) + (right,) * (ncol - 1),
    table.header(..rows.at(0).map(h => strong(h))),
    ..rows.slice(1).map(r => (first(r.at(0)),) + r.slice(1).map(c => [#c.trim()])).flatten(),
  )
}

// The standard bar chart of a results file, drawn by chart.R: one bar per
// command, xtx in green, time and memory side by side. `xtx` and `labels` are
// R code passed to bench_chart().
#let bench-chart(name, xtx: none, labels: none, alt: none) = {
  let n = csv("/benchmarks/results/" + name + ".csv").len() - 1
  let args = "\"" + name + "\""
  if xtx != none { args += ", xtx = " + xtx }
  if labels != none { args += ", labels = " + labels }
  calepin.chunk(
    echo: false,
    results: "render",
    fig-width: "100%",
    fig-device-width: 10,
    fig-device-height: 1.2 + 0.55 * n,
    fig-alt-text: if alt != none { alt } else { "Bar chart of the median time and the memory allocated by each command of the benchmark " + name + ", xtx in green." },
  )[#raw("source(file.path(if (dir.exists(\"benchmarks\")) \"benchmarks\" else \"../benchmarks\", \"chart.R\"))\nbench_chart(" + args + ")", lang: "r", block: true)]
}

// The benchmark's code, then its chart.
#let bench(name, ..args) = {
  bench-code(name)
  bench-chart(name, ..args)
}
