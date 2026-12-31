(() => {
  "use strict";
  const root = document.getElementById("xtx-explorer");
  root.innerHTML = `
    <form id="controls" hidden aria-label="Benchmark settings">
      <div class="switches">
        <fieldset>
          <legend>Language</legend>
          <div class="tabs">
            <label><input name="lang" type="radio" value="r" checked><span>R</span></label>
            <label><input name="lang" type="radio" value="python"><span>Python</span></label>
          </div>
        </fieldset>
        <fieldset>
          <legend>Model matrix</legend>
          <div class="tabs">
            <label><input name="mode" type="radio" value="ready" checked><span>Pre-built</span></label>
            <label><input name="mode" type="radio" value="build"><span>Build + run</span></label>
          </div>
        </fieldset>
        <fieldset>
          <legend>Measure</legend>
          <div class="tabs">
            <label><input name="unit" type="radio" value="time" checked><span>Time</span></label>
            <label><input name="unit" type="radio" value="speed"><span>Speedup</span></label>
          </div>
        </fieldset>
      </div>
      <div class="filters" id="filters">
        <label>Design<select id="layout" name="layout"></select></label>
        <label>Columns<select id="width" name="width"></select></label>
        <label>Category<select id="family" name="family"></select></label>
        <label>Operation<select id="op" name="op"></select></label>
        <button type="reset">Reset</button>
      </div>
    </form>
    <div class="key">
      <code id="formula"></code>
      <span id="legend"></span>
      <span id="guide"></span>
    </div>
    <span id="summary" role="status"></span>
    <div id="grid"></div>
    <div class="links">
      <details id="setup">
        <summary>How we measured</summary>
        <div id="notes"></div>
        <p class="source"><a href="https://github.com/vincentarelbundock/XtX/tree/c53255dfce0c5d332a577c01e804905caab73005/website/benchmarks/profile">Benchmark code and reproduction instructions ↗</a></p>
      </details>
      <a href="./results.csv" download>Download CSV</a>
    </div>
  `;
  const $ = id => root.querySelector("#" + id);
  const form = $("controls");
  const profile = window.XTX_PROFILE;
  if (!profile?.rows?.length || !profile.operations?.length) {
    $("summary").textContent = "Benchmark data could not be loaded.";
    $("guide").textContent = "Reload the page or use the CSV download.";
    $("setup").hidden = true;
    return;
  }

  const { rows, operations, meta = {} } = profile;
  const layouts = {mixed: "Mixed", interaction: "Factor interaction", continuous: "Continuous"};
  const formulas = {mixed: "~ x + b + f", interaction: "~ x * f", continuous: "~ 0 + Z"};
  const captions = {
    plain: "XᵀX", gram: "XᵀWX", xty: "Xᵀy", rhs: "XᵀY", selected: "X₁ᵀWX₂",
    diagonal: "diag(XᵀWX)", xb: "Xβ", predict: "XB", quadratic: "diag(XVXᵀ)",
    group: "Σ X by group", means: "Mean by group", variance: "Var by group",
    counts: "Count by group", cluster: "Clustered scores",
    prepared: "XᵀWX · prepared", both: "XᵀX\nXᵀWX", joint: "XᵀWX\nXᵀy · joint",
    separate: "XᵀWX\nXᵀy · separate", operator: "XᵀWXβ", repeatop: "XᵀWXβ · repeated",
    logstep: "Logistic step", ols: "OLS", ridge: "Ridge", qr: "QR",
    logistic: "Logistic fit", poisson: "Poisson fit",
    center: "Center X", dense: "Dense X", sparse: "Sparse X"
  };
  const methods = {
    "base-r": ["Base R", "M-4 -4h8v8h-8z", "5 4"],
    "xtx-r": ["XtX R", "M-4.5 0a4.5 4.5 0 1 0 9 0a4.5 4.5 0 1 0-9 0", ""],
    "numpy": ["NumPy", "M0 -5.5l5 9h-10z", "1 4"],
    "xtx-python": ["XtX Python", "M0 -5.5l5.5 5.5-5.5 5.5-5.5-5.5z", ""]
  };
  const comma = new Intl.NumberFormat("en-US").format;
  function rowLabel(n) {
    if (n === 1000000) return "1M";
    return n % 1000 === 0 ? (n / 1000) + "k" : comma(n);
  }
  const unique = values => [...new Set(values)];
  const numeric = values => unique(values).sort((a, b) => a - b);
  const escape = text => String(text ?? "").replaceAll("&", "&amp;").replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;").replaceAll('"', "&quot;");
  function number(x, precision = 3) {
    if (x == null || !Number.isFinite(x)) return "—";
    if (x >= 10000 || (x > 0 && x < 0.001)) return x.toExponential(precision - 1).replace("e+", "e");
    return String(Number(x.toPrecision(precision)));
  }

  function options(field, entries, selected) {
    field.replaceChildren(...entries.map(([value, label]) => new Option(label, value)));
    if (entries.some(([v]) => String(v) === selected)) field.value = selected;
  }

  function label(key) {
    const [name, path] = methods[key];
    return `<span class="method"><svg class="${key}" width="13" height="13" viewBox="-6 -6 12 12" aria-hidden="true">
      <path d="${path}" fill="currentColor"/></svg>${name}</span>`;
  }

  function chart(series, heights, speed, description) {
    const values = series.flatMap(s => s.points.map(p => p.value)).filter(v => v > 0);
    if (!values.length) return "<p>No comparable measurements.</p>";
    const min = Math.log10(Math.min(...values));
    const max = Math.log10(Math.max(...values));
    // Pad very close results to avoid exaggerating small differences.
    const pad = Math.max(0.065 * (max - min), (0.7 - max + min) / 2, 0.035);
    const lo = min - pad, hi = max + pad;
    const y = v => 104 - 94 * (Math.log10(v) - lo) / (hi - lo);
    const x = i => heights.length === 1 ? 135 : 60 + 148 * i / (heights.length - 1);
    const candidates = [];
    for (let d = Math.floor(lo); d <= Math.floor(hi); d++) {
      for (const m of [1, 2, 5, 3, 4, 6, 8, 1.5, 2.5, 7, 9]) {
        const value = m * 10 ** d;
        if (Math.log10(value) >= lo && Math.log10(value) <= hi) {
          candidates.push({value, priority: speed && value === 1 ? 0 : m === 1 ? 1 : [2, 5].includes(m) ? 2 : 3});
        }
      }
    }
    const ticks = [];
    let svg = '<svg class="plot" viewBox="0 0 229 125" role="img" aria-label="' + escape(description) + '">';
    for (const {value} of candidates.sort((a, b) => a.priority - b.priority)) {
      const pos = y(value);
      if (ticks.some(v => Math.abs(pos - v) < 21)) continue;
      ticks.push(pos);
      svg += `<path d="M46 ${pos}H218" class="${speed && value === 1 ? "parity" : "gridline"}"/>
        <text x="41" y="${pos + 4}" text-anchor="end">${value < .001 ? Number(value.toPrecision(2)).toExponential().replace("e+", "e") : Number(value.toPrecision(3))}</text>`;
    }
    heights.forEach((n, i) => {
      svg += `<text x="${x(i)}" y="121" text-anchor="middle">${rowLabel(n)}</text>`;
    });
    const marks = [];
    series.forEach(({key, points}, j) => {
      const [, path, dash] = methods[key];
      let line = "", move = true;
      points.forEach(({value}, i) => {
        if (!(value > 0)) { move = true; return; }
        const px = x(i) + (j - (series.length - 1) / 2) * 4;
        const py = y(value);
        line += (move ? "M" : "L") + px + " " + py;
        move = false;
        marks.push(`<path class="point ${key}" transform="translate(${px} ${py}) scale(.76)"
          d="${path}" fill="currentColor"/>`);
      });
      if (line) svg += `<path class="trace ${key}" d="${line}" stroke="currentColor" stroke-dasharray="${dash || "none"}"/>`;
    });
    return svg + marks.join("") + "</svg>";
  }

  function panel(operation, data, keys, speed) {
    const heights = numeric(data.map(r => r.n));
    const series = keys.map(key => ({
      key,
      points: heights.map(n => {
        const row = data.find(r => r.n === n && r.method === key);
        const base = data.find(r => r.n === n && r.method === "base-r");
        const value = speed ? base?.ms / row?.ms : row?.ms;
        return {value: Number.isFinite(value) && value > 0 ? value : null};
      })
    }));
    const readings = series.map(({key, points}) =>
      methods[key][0] + " " + points.map(p => number(p.value)).join(", "));
    const description = operation.label + ". " + (speed ? "Speedup over base R" : "Median milliseconds")
      + " for " + heights.map(comma).join(", ") + " rows. " + readings.join(". ");
    return `<figure data-op="${escape(operation.id)}">
      <figcaption>${escape(captions[operation.id] ?? operation.label)}</figcaption>
      ${chart(series, heights, speed, description)}
    </figure>`;
  }

  const designs = unique(rows.map(r => r.layout));
  const widths = numeric(rows.map(r => r.p));
  const families = unique(operations.map(op => op.family));
  options($("layout"), Object.entries(layouts).filter(([v]) => designs.includes(v)));
  const defaultWidth = String(widths.at(-1));
  options($("width"), widths.map(p => [p, comma(p)]), defaultWidth);
  const million = new Set(rows.filter(r => r.n === 1000000).map(r => r.op));
  const categories = [["", "All"]];
  if (million.size) categories.push(["million", "Up to 1M rows"]);
  options($("family"), [...categories, ...families.map(v => [v, v])]);

  function inCategory(op, family) {
    return family === "million" ? million.has(op.id) : !family || family === op.family;
  }

  function setOperations(selected) {
    const family = $("family").value;
    const matches = operations.filter(op => inCategory(op, family));
    options($("op"), [["", "All"], ...matches.map(op => [op.id, op.label])], selected);
  }

  function render() {
    const state = new FormData(form);
    const {lang, mode, unit, layout, width, family, op} = Object.fromEntries(state);
    const keys = lang === "python" ? ["base-r", "numpy", "xtx-python"] : ["base-r", "xtx-r"];
    const speed = unit === "speed";
    const data = rows.filter(r => r.layout === layout && Number(r.p) === Number(width) &&
      r.mode === mode && keys.includes(r.method));

    const visible = operations.filter(item => inCategory(item, family) && (!op || op === item.id));
    const count = visible.length === 1 ? "1 operation" : visible.length + " operations";
    $("summary").textContent = count + " · " + layouts[layout] + " · " + width + " columns";
    $("formula").textContent = formulas[layout];
    $("legend").innerHTML = keys.map(label).join("");
    $("guide").textContent = (speed ? "Speedup vs base R (×)" : "Median time (ms)") +
      " by rows · log y-axis";
    $("grid").classList.toggle("single", visible.length === 1);
    $("grid").innerHTML = data.length ? visible.map(item =>
      panel(item, data.filter(r => r.op === item.id), keys, speed)).join("") :
      "<p>No measurements match this selection. Try another design or width.</p>";
    try {
      const current = new URL(location.href);
      current.search = new URLSearchParams(state).toString();
      history.replaceState(null, "", current);
    } catch { /* Local files can disallow history updates. */ }
  }

  const params = new URLSearchParams(location.search);
  for (const input of form.querySelectorAll("input")) {
    if (params.get(input.name) === input.value) input.checked = true;
  }
  for (const id of ["layout", "width", "family"]) {
    if ([...$(id).options].some(o => o.value === params.get(id))) $(id).value = params.get(id);
  }
  setOperations(params.get("op"));
  form.addEventListener("change", event => {
    if (event.target === $("family")) setOperations("");
    render();
  });
  form.addEventListener("reset", event => {
    event.preventDefault();
    for (const input of form.querySelectorAll("input")) input.checked = input.defaultChecked;
    for (const field of form.querySelectorAll("select")) field.selectedIndex = 0;
    $("width").value = defaultWidth;
    setOperations("");
    render();
  });
  form.hidden = false;
  render();

  const run = [
    meta.box, meta.platform,
    meta.date && String(meta.date).slice(0, 10),
    meta.revision && "revision " + String(meta.revision).slice(0, 10),
    meta.seed != null && "seed " + meta.seed
  ].filter(Boolean).join(" · ");
  $("notes").innerHTML = `
    <p><strong>Timing.</strong> Pre-built timings start with the design, groups and any prepared function ready to use.
      Including construction starts with the input data and counts matrix creation, grouping and preparation
      where needed. R calls <code>model.matrix()</code> or <code>design_matrix()</code>. Python uses Formulaic with NumPy or XtX.
      Both modes include operator setup and all iterations of a fit. Sparse conversion uses Matrix in R and SciPy in Python.</p>
    <p><strong>Comparison.</strong> Charts show the median of three timed batches after warm-up.
      If either mode took under 15 ms at the median or the slowest batch took over three times as long as
      the fastest, the chart includes six more batches for both modes.
      Build and pre-built runs are timed independently, so noise can make either one faster.
      Speedup divides the base R median by each method’s median
      for the same design, size and timing mode. A value of 2× means half the elapsed time.</p>
    <p><strong>Designs.</strong> Width counts columns after expanding factors. Mixed combines an intercept,
      a continuous variable, a binary variable and a factor. Factor interaction gives each level its own
      intercept and slope. Continuous uses a matrix of independent normal columns as a single formula term.
      Grouped operations use ${escape(meta.groups ?? 64)} groups. Choose “Up to 1M rows” for the five operations measured at the largest size.</p>
    <p><strong>Environment.</strong> The runner requested ${escape(meta.threads ?? 4)} XtX workers and
      ${escape(meta.blas ?? 1)} BLAS thread${Number(meta.blas ?? 1) === 1 ? "" : "s"}.
      These measurements describe one machine. Results can differ on other systems.
      ${run ? '<br><small>' + escape(run) + '</small>' : ""}</p>
    <p><strong>Accuracy.</strong> The runner compared each warm-up result with base R on identical inputs.
      Across all entries, the largest value of <code>|result − reference| / (1 + |reference|)</code> was ${number(meta.maxError)}.
      The horizontal axis uses equally spaced row counts. The CSV includes the error and all batch timings for each point.</p>
    <p><strong>Full fits.</strong> Logistic and Poisson regression use ordinary products and Newton updates from zero with a unit ridge
      penalty on every coefficient. Both stop when every update is smaller than 10<sup>−8</sup>.</p>`;
})();
