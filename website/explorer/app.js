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
      <fieldset class="topics" aria-label="Topic">
        <label><input name="family" type="radio" value="All" checked><span>All</span></label>
        <label><input name="family" type="radio" value="Products"><span>Products</span></label>
        <label><input name="family" type="radio" value="Matrices"><span>Predictions & matrices</span></label>
        <label><input name="family" type="radio" value="Groups"><span>Groups</span></label>
        <label><input name="family" type="radio" value="Reuse"><span>Reuse</span></label>
        <label><input name="family" type="radio" value="Fits"><span>Fits</span></label>
      </fieldset>
    </form>
    <div class="chart-head">
      <div class="key"><span id="legend"></span><span id="guide"></span></div>
      <div class="facets" id="head"></div>
    </div>
    <span id="summary" role="status"></span>
    <div id="grid"></div>
    <div class="links">
      <details id="setup">
        <summary>How we measured</summary>
        <div id="notes"></div>
        <p class="source"><a href="https://github.com/vincentarelbundock/XtX/tree/d4a5219bc57de9e7fa004a46a8b36769c92c9793/website/benchmarks/profile">Benchmark code and reproduction instructions ↗</a></p>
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
  const layouts = {mixed: "Mixed", interaction: "Interaction", continuous: "Continuous"};
  const formulas = {mixed: "~ x + b + f", interaction: "~ x * f", continuous: "~ 0 + Z"};
  const captions = {
    plain: "XᵀX", gram: "XᵀWX", xty: "Xᵀy", rhs: "XᵀY", selected: "X₁ᵀWX₂",
    diagonal: "diag(XᵀWX)", xb: "Xβ", predict: "XB", quadratic: "diag(XVXᵀ)",
    group: "Σ X by group", means: "Mean by group", variance: "Var by group",
    counts: "Count by group", cluster: "s = Xᵀy by group\nΣ ssᵀ",
    prepared: "XᵀWX · prepared", both: "XᵀX\nXᵀWX", joint: "XᵀWX\nXᵀy · joint",
    separate: "XᵀWX\nXᵀy · separate", operator: "XᵀWXβ", repeatop: "XᵀWXβ · repeated",
    logstep: "Logistic step", ols: "OLS", ridge: "Ridge", qr: "QR",
    logistic: "Logistic fit", poisson: "Poisson fit",
    center: "Center X", dense: "Dense X", sparse: "Sparse X"
  };
  const methods = {
    "base-r": ["Base R", "M-4 -4h8v8h-8z", "5 4"],
    "xtx-r": ["XtX R", "M-4.5 0a4.5 4.5 0 1 0 9 0a4.5 4.5 0 1 0-9 0", ""],
    "numpy": ["NumPy", "M-4 -4h8v8h-8z", "5 4"],
    "xtx-python": ["XtX Python", "M-4.5 0a4.5 4.5 0 1 0 9 0a4.5 4.5 0 1 0-9 0", ""]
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

  function label(key) {
    const [name, path] = methods[key];
    return `<span class="method"><svg class="${key}" width="13" height="13" viewBox="-6 -6 12 12" aria-hidden="true">
      <path d="${path}" fill="currentColor"/></svg>${name}</span>`;
  }

  // Compare both widths and all three designs on the same log scale.
  function axis(values, speed) {
    const min = Math.log10(Math.min(...values));
    const max = Math.log10(Math.max(...values));
    // Pad very close results to avoid exaggerating small differences.
    const pad = Math.max(0.065 * (max - min), (0.7 - max + min) / 2, 0.035);
    const lo = min - pad, hi = max + pad;
    const y = v => 94 - 86 * (Math.log10(v) - lo) / (hi - lo);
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
    let svg = '';
    for (const {value} of candidates.sort((a, b) => a.priority - b.priority)) {
      const pos = y(value);
      if (ticks.some(v => Math.abs(pos - v) < 21)) continue;
      ticks.push(pos);
      svg += `<path d="M46 ${pos}H218" class="${speed && value === 1 ? "parity" : "gridline"}"/>
        <text x="41" y="${pos + 4}" text-anchor="end">${value < .001 ? Number(value.toPrecision(2)).toExponential().replace("e+", "e") : Number(value.toPrecision(3))}</text>`;
    }
    return {y, ticks: svg};
  }

  function chart({key, width, series, description}, heights, scale) {
    const x = i => heights.length === 1 ? 134 : 60 + 148 * i / (heights.length - 1);
    let svg = scale.ticks;
    heights.forEach((n, i) => {
      svg += `<text x="${x(i)}" y="111" text-anchor="middle">${rowLabel(n)}</text>`;
    });
    const marks = [];
    series.forEach(({key, points}, j) => {
      const [, path, dash] = methods[key];
      let line = "", move = true;
      points.forEach(({value}, i) => {
        if (!(value > 0)) { move = true; return; }
        const px = x(i) + (j - (series.length - 1) / 2) * 4;
        const py = scale.y(value);
        line += (move ? "M" : "L") + px + " " + py;
        move = false;
        marks.push(`<path class="point ${key}" transform="translate(${px} ${py}) scale(.76)"
          d="${path}" fill="currentColor"/>`);
      });
      if (line) svg += `<path class="trace ${key}" d="${line}" stroke="currentColor" stroke-dasharray="${dash || "none"}"/>`;
    });
    return `<figure data-layout="${key}" data-width="${width}">
      <figcaption>${layouts[key]} · ${width} cols</figcaption>
      <svg class="plot" viewBox="0 0 229 116" role="img" aria-label="${escape(description)}">
        ${svg}${marks.join("")}
      </svg>
    </figure>`;
  }

  const designs = Object.keys(layouts);
  const widths = numeric(rows.map(row => row.p));
  $("head").innerHTML = '<span>Operation</span><span>Cols</span>' +
    designs.map(key => `<span>${layouts[key]} <code>${formulas[key]}</code></span>`).join("");

  function panels(op, data, keys, speed) {
    const heights = numeric(data.map(r => r.n));
    const values = [];
    const plots = designs.flatMap(key => widths.map(width => {
      const entries = data.filter(r => r.layout === key && r.p === width);
      const times = method => heights.map(n => entries.find(r => r.n === n && r.method === method).ms);
      const baseline = times(keys[0]);
      const series = keys.map(method => ({
        key: method,
        points: times(method).map((ms, i) => {
          const value = speed ? baseline[i] / ms : ms;
          values.push(value);
          return {value};
        })
      }));
      const readings = series.map(({key, points}) =>
        methods[key][0] + " " + points.map(p => number(p.value)).join(", "));
      const metric = speed ? "Speedup over " + methods[keys[0]][0] : "Median milliseconds";
      const description = `${op.label}, ${layouts[key]}, ${width} columns. ${metric} for ${heights.map(comma).join(", ")} rows. ${readings.join(". ")}`;
      return {key, width, series, description};
    }));
    const scale = axis(values, speed);
    return `<div class="facets" data-op="${op.id}">
      <span class="operation" title="${escape(op.description)}">${escape(captions[op.id] ?? op.label)}</span>
      ${widths.map(p => `<span class="width">${p}</span>`).join("")}
      ${plots.map(plot => chart(plot, heights, scale)).join("")}
    </div>`;
  }

  function render() {
    const state = new FormData(form);
    const {lang, mode, unit, family} = Object.fromEntries(state);
    const keys = lang === "python" ? ["numpy", "xtx-python"] : ["base-r", "xtx-r"];
    const baseline = methods[keys[0]][0];
    const speed = unit === "speed";
    const data = rows.filter(r => r.mode === mode && keys.includes(r.method));
    const visible = operations.filter(op => family === "All" || op.family === family ||
      (family === "Matrices" && op.family === "Predictions"));
    $("summary").textContent = visible.length + " operations, " + keys.map(k => methods[k][0]).join(" and ");
    $("legend").innerHTML = keys.map(label).join("");
    $("guide").textContent = (speed ? "Speedup vs " + baseline + " (×)" : "Median time (ms)") +
      " by rows · log y-axis";
    $("grid").innerHTML = visible.map(op => panels(op, data.filter(r => r.op === op.id), keys, speed)).join("");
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
  form.addEventListener("change", render);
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
      the fastest, the median uses nine batches for both modes.
      Build and pre-built runs are timed independently, so noise can make either one faster.
      Speedup divides the reference median (base R or NumPy) by each method’s median
      for the same design, size and timing mode. A value of 2× means half the elapsed time.</p>
    <p><strong>Designs.</strong> Width counts columns after expanding factors. Mixed combines an intercept,
      a continuous variable, a binary variable and a factor. Factor interaction gives each level its own
      intercept and slope. Continuous uses a matrix of independent normal columns as a single formula term.
      Grouped operations use ${escape(meta.groups ?? 64)} groups. Five operations extend to one million rows. Each set of six plots shares a vertical scale.</p>
    <p><strong>Environment.</strong> The runner requested ${escape(meta.threads ?? 4)} XtX workers and
      ${escape(meta.blas ?? 1)} BLAS thread${Number(meta.blas ?? 1) === 1 ? "" : "s"}.
      These measurements describe one machine. Results can differ on other systems.
      ${run ? '<br><small>' + escape(run) + '</small>' : ""}</p>
    <p>The plots use one recorded build. See the <a href="https://github.com/vincentarelbundock/XtX/blob/experiment/architecture/notes/architecture/study/continuous.md">follow-up measurements</a>
      for the later change to the eight-response product and for variation in small R calls.</p>
    <p><strong>Accuracy.</strong> The runner compared each warm-up result with base R on identical inputs.
      Across all entries, the largest value of <code>|result − reference| / (1 + |reference|)</code> was ${number(meta.maxError)}.
      The horizontal axis uses equally spaced row counts. The CSV includes the error and all batch timings for each point.</p>
    <p><strong>Full fits.</strong> Logistic and Poisson regression use ordinary products and Newton updates from zero with a unit ridge
      penalty on every coefficient. Both stop when every update is smaller than 10<sup>−8</sup>.</p>`;
})();
