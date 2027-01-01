(() => {
  "use strict";
  const root = document.getElementById("xtx-explorer");
  root.innerHTML = `
    <form id="controls" hidden aria-label="Benchmark settings">
      <div class="explorer-heading">
        <div class="toolbar">
          <fieldset class="segments" aria-label="Timing mode">
            <label><input name="mode" type="radio" value="build" checked><span>Build + Run</span></label>
            <label><input name="mode" type="radio" value="ready"><span>Run</span></label>
          </fieldset>
          <fieldset class="segments" aria-label="Language">
            <label><input name="lang" type="radio" value="r" checked><span>R</span></label>
            <label><input name="lang" type="radio" value="python"><span>Python</span></label>
          </fieldset>
          <fieldset class="segments" aria-label="Thread budget">
            <label><input name="threads" type="radio" value="1"><span>1 thread</span></label>
            <label><input name="threads" type="radio" value="4" checked><span>4 threads</span></label>
          </fieldset>
          <select name="metric" aria-label="Benchmark metric">
            <option value="speedup">Speedup</option>
            <option value="time">Time</option>
            <option value="memory">Memory</option>
          </select>
        </div>
      </div>
    </form>
    <div class="chart-head">
      <div class="key"><span id="legend"></span><span id="guide"></span></div>
      <div class="facets" id="head"></div>
    </div>
    <span id="summary" role="status"></span>
    <div id="grid"></div>
    <div id="timing" aria-hidden="true" hidden></div>
    <div class="links">
      <details id="setup">
        <summary>How we measured</summary>
        <div id="notes"></div>
        <p class="source"><a href="https://github.com/vincentarelbundock/XtX/tree/46654758a5b8095c78f1bd17724091fb335b38c8/website/benchmarks/profile">Benchmark code and reproduction instructions ↗</a></p>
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

  // Keep the documentation page's title and its original anchor.
  const title = root.parentElement.querySelector("h1");
  if (title) form.querySelector(".explorer-heading").prepend(title);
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
  const reading = new Intl.NumberFormat("en-US", {maximumSignificantDigits: 3}).format;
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

  const metricSelect = form.elements.metric;
  const hasMemory = rows.every(r => Number.isFinite(r.peak_bytes) && r.peak_bytes >= 0);
  metricSelect.querySelector('[value="memory"]').disabled = !hasMemory;

  function bytes(value) {
    if (!Number.isFinite(value)) return "—";
    const units = ["B", "kB", "MB", "GB", "TB"];
    let i = 0;
    while (value >= 1000 && i < units.length - 1) {
      value /= 1000;
      i++;
    }
    return reading(value) + " " + units[i];
  }

  function gridline(pos, label, parity = false) {
    return `<path d="M49 ${pos}H218" class="${parity ? "parity" : "gridline"}"/>
      <text x="45" y="${pos + 4}" text-anchor="end">${label}</text>`;
  }

  // Memory can be exactly zero. Keep the origin and use the same range for all six panels.
  function memoryAxis(values) {
    const max = Math.max(...values);
    const y = value => max ? 94 - 82 * value / max : 94;
    let ticks = gridline(y(0), "0 B");
    if (max > 0) {
      const unit = 10 ** Math.floor(Math.log10(max / 3));
      const step = [1, 2, 2.5, 5, 10].find(m => m * unit >= max / 3) * unit;
      for (let value = step; value <= max; value += step) ticks += gridline(y(value), bytes(value).replace(" ", ""));
    }
    return {y, ticks};
  }

  function logAxis(values, speedup) {
    if (speedup) values.push(1);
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
          candidates.push({value, priority: speedup && value === 1 ? 0 : m === 1 ? 1 : [2, 5].includes(m) ? 2 : 3});
        }
      }
    }
    const ticks = [];
    let svg = '';
    for (const {value} of candidates.sort((a, b) => a.priority - b.priority)) {
      const pos = y(value);
      if (ticks.some(v => Math.abs(pos - v) < 21)) continue;
      ticks.push(pos);
      const tick = value < .01 ? Number(value.toPrecision(2)).toExponential() : Number(value.toPrecision(3));
      svg += gridline(pos, speedup ? tick + "×" : tick, speedup && value === 1);
    }
    return {y, ticks: svg};
  }

  function chart({key, width, points, description}, scale) {
    const x = i => 60 + 148 * i / (points.length - 1);
    const step = (x(1) - x(0)) / 2;
    const trace = (key, style) => {
      const path = points.map((p, i) => x(i) + " " + scale.y(p[key])).join("L");
      return `<path class="trace ${style}" d="M${path}"/>`;
    };
    const lines = (metric === "speedup" ? "" : trace("reference", "comparison")) + trace("value", "series");
    const marks = points.map((p, i) => {
      const {n, base, test, reference, value} = p;
      const left = i ? x(i) - step : 46;
      const right = i === points.length - 1 ? 229 : x(i) + step;
      const detail = row => metric === "memory"
        ? `${bytes(row.peak_bytes)} peak, ${bytes(row.allocated_bytes)} allocated, ${reading(row.ms)} ms`
        : `${reading(row.ms)} ms`;
      const ratio = metric === "speedup" ? `, ${reading(base.ms / test.ms)}×` : "";
      const label = `${comma(n)} rows${ratio}. ${baseline} ${detail(base)}, ${xtx} ${detail(test)}.`;
      const id = samples.push(p) - 1;
      return `<text x="${x(i)}" y="111" text-anchor="middle">${rowLabel(n)}</text>
        <g class="point" role="img" tabindex="${i ? -1 : 0}" aria-label="${label}" data-id="${id}">
          <rect x="${left}" width="${right - left}" height="116" fill="transparent"/>
          ${metric === "speedup" ? "" : `<rect class="square" x="${x(i) - 4}" y="${scale.y(reference) - 4}" width="8" height="8"/>`}
          <circle cx="${x(i)}" cy="${scale.y(value)}" r="3.5"/>
        </g>`;
    });
    return `<figure data-layout="${key}" data-width="${width}">
      <figcaption>${layouts[key]} · ${width} cols</figcaption>
      <svg class="plot" viewBox="0 0 229 116" role="group" aria-label="${escape(description)}">
        ${scale.ticks}${lines}${marks.join("")}
      </svg>
    </figure>`;
  }

  const designs = Object.keys(layouts);
  const widths = numeric(rows.map(row => row.p));
  $("head").innerHTML = '<span>Operation</span><span>Cols</span>' +
    designs.map(key => `<span>${layouts[key]} <code>${formulas[key]}</code></span>`).join("");

  function panels(op, data, referenceKey) {
    const heights = numeric(data.map(r => r.n));
    const plots = designs.flatMap(key => widths.map(width => {
      const entries = data.filter(r => r.layout === key && r.p === width);
      const points = heights.map(n => {
        const base = entries.find(r => r.n === n && r.method === referenceKey);
        const test = entries.find(r => r.n === n && r.method !== referenceKey);
        const field = metric === "memory" ? "peak_bytes" : "ms";
        const value = metric === "speedup" ? base.ms / test.ms : test[field];
        return {n, base, test, reference: base[field], value};
      });
      const description = `${op.label}, ${layouts[key]}, ${width} columns, ${$("guide").textContent}`;
      return {key, width, points, description};
    }));
    const values = plots.flatMap(plot => plot.points.flatMap(p =>
      metric === "speedup" ? [p.value] : [p.value, p.reference]));
    const scale = metric === "memory" ? memoryAxis(values) : logAxis(values, metric === "speedup");
    return `<div class="facets" data-op="${op.id}">
      <span class="operation" title="${escape(op.description)}">${escape(captions[op.id] ?? op.label)}</span>
      ${widths.map(p => `<span class="width">${p}</span>`).join("")}
      ${plots.map(plot => chart(plot, scale)).join("")}
    </div>`;
  }

  const grid = $("grid"), tip = $("timing");
  const samples = [];
  let baseline, xtx, active, metric;
  function hideTiming() {
    active?.classList.remove("highlight");
    active = null;
    tip.hidden = true;
  }

  function showTiming(point) {
    if (point === active) return;
    hideTiming();
    if (!point) return;
    active = point;
    point.classList.add("highlight");
    const {n, base, test} = samples[point.dataset.id];
    const times = `<div>${baseline}<span>${reading(base.ms)} ms</span></div>
      <div>${xtx}<span>${reading(test.ms)} ms</span></div>`;
    const memory = `<table><thead><tr><th></th><th>${baseline}</th><th>${xtx}</th></tr></thead>
      <tbody>
        <tr><th>Peak</th><td>${bytes(base.peak_bytes)}</td><td>${bytes(test.peak_bytes)}</td></tr>
        <tr><th>Allocated</th><td>${bytes(base.allocated_bytes)}</td><td>${bytes(test.allocated_bytes)}</td></tr>
        <tr><th>Time</th><td>${reading(base.ms)} ms</td><td>${reading(test.ms)} ms</td></tr>
      </tbody></table>`;
    tip.innerHTML = metric === "memory" ? `<div>${comma(n)} rows</div>${memory}` :
      `<div>${comma(n)} rows<strong>${reading(base.ms / test.ms)}×</strong></div>${times}`;
    tip.hidden = false;
    const dot = point.querySelector("circle").getBoundingClientRect();
    const bounds = root.getBoundingClientRect();
    const left = dot.left + (dot.width - tip.offsetWidth) / 2;
    const top = dot.top - tip.offsetHeight - 9;
    const header = root.querySelector(".chart-head").getBoundingClientRect();
    tip.style.left = Math.max(0, Math.min(left - bounds.left, bounds.width - tip.offsetWidth)) + "px";
    tip.style.top = ((top > header.bottom ? top : dot.bottom + 9) - bounds.top) + "px";
  }

  // Each row count owns a full vertical strip so the dots are easy to reach.
  grid.addEventListener("pointerover", e => showTiming(e.target.closest(".point")));
  grid.addEventListener("pointerleave", e => { if (e.pointerType !== "touch") hideTiming(); });
  document.addEventListener("pointerdown", e => {
    if (!e.target.closest("#grid .point")) hideTiming();
  });
  grid.addEventListener("focusin", e => showTiming(e.target.closest(".point")));
  grid.addEventListener("focusout", hideTiming);
  grid.addEventListener("keydown", e => {
    const point = e.target.closest(".point");
    if (!point || !["ArrowLeft", "ArrowRight"].includes(e.key)) return;
    e.preventDefault();
    const points = [...point.parentNode.querySelectorAll(".point")];
    const next = points[points.indexOf(point) + (e.key === "ArrowLeft" ? -1 : 1)];
    if (next) {
      point.setAttribute("tabindex", "-1");
      next.setAttribute("tabindex", "0");
      next.focus();
    }
  });
  document.addEventListener("keydown", e => { if (e.key === "Escape") hideTiming(); });
  window.addEventListener("resize", hideTiming);

  function render() {
    hideTiming();
    samples.length = 0;
    metric = metricSelect.value;
    const state = new FormData(form);
    const {lang, mode, threads} = Object.fromEntries(state);
    const referenceKey = lang === "python" ? "numpy" : "base-r";
    baseline = lang === "python" ? "NumPy" : "Base R";
    xtx = lang === "python" ? "XtX Python" : "XtX R";
    const data = rows.filter(r => r.mode === mode && r.threads === Number(threads) &&
      (r.method === referenceKey || r.method === "xtx-" + lang));
    const guide = {
      speedup: "Speedup vs " + baseline + " (×) · log scale",
      time: "Median time (ms) · log scale",
      memory: "Peak extra heap · calling thread"
    };
    $("summary").textContent = `${operations.length} operations, ${metric} for ${xtx} vs ${baseline}` +
      " using " + threads + (threads === "1" ? " thread" : " threads");
    $("legend").innerHTML = `<span class="${metric === "speedup" ? "reference" : "comparison"}">${baseline}</span><span class="series">${xtx}</span>`;
    $("guide").textContent = guide[metric];
    grid.innerHTML = operations.map(op => panels(op, data.filter(r => r.op === op.id), referenceKey)).join("");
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
  const selected = params.get("metric");
  metricSelect.value = [...metricSelect.options].some(o => !o.disabled && o.value === selected)
    ? selected : "speedup";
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
    <p><strong>Timing.</strong> Run starts with the design, groups and any prepared function ready to use.
      Build + Run starts with the input data and counts matrix creation, grouping and preparation
      where needed. R calls <code>model.matrix()</code> or <code>design_matrix()</code>. Python uses Formulaic with NumPy or XtX.
      Both modes include operator setup and all iterations of a fit. Sparse conversion uses Matrix in R and SciPy in Python.</p>
    <p><strong>Comparison.</strong> Time shows the median of three timed batches after warm-up.
      If either mode took under 15 ms at the median or the slowest batch took over three times as long as
      the fastest, the median uses nine batches for both modes.
      The two modes are timed independently, so noise can make either one faster.
      Speedup divides the reference median (base R or NumPy) by the XtX median
      for the same design, size, timing mode and thread budget. In Speedup, the dashed line marks equal times.
      A value of 2× means XtX took half as long. Hover or tap a point to see both medians.
      Use Tab to focus a chart and the left and right arrow keys to move between row counts.</p>
    ${hasMemory ? `<p><strong>Memory.</strong> Peak extra heap on the calling thread in a separate run. Excludes worker allocations and memory the runtime reuses.
      Hover or tap to see total bytes allocated across the call, including any freed before the call ended.
      A zero means the measured heap did not grow. The runtime may have reused existing buffers.
      The scale is linear with decimal units (1 MB = 1,000,000 bytes).</p>` : ""}
    <p><strong>Designs.</strong> Width counts columns after expanding factors. Mixed combines an intercept,
      a continuous variable, a binary variable and a factor. Factor interaction gives each level its own
      intercept and slope. Continuous uses a matrix of independent normal columns as a single formula term.
      Grouped operations use ${escape(meta.groups ?? 64)} groups. Five operations extend to one million rows. Each set of six plots shares a vertical scale.</p>
    <p><strong>Environment.</strong> Each process had access to one or four physical cores.
      XtX, OpenMP and BLAS used the selected thread limit, including BLAS in base R and NumPy.
      Individual operations may use fewer threads.
      These measurements describe one machine. Results can differ on other systems.
      ${run ? '<br><small>' + escape(run) + '</small>' : ""}</p>
    <p>See <a href="../architecture.html#why-it-is-fast">how XtX saves work</a> and <a href="https://github.com/vincentarelbundock/XtX/blob/experiment/architecture/notes/architecture/study/continuous.md">when base R wins on continuous designs</a>
      for paired measurements and the effect of matrix construction.</p>
    <p><strong>Accuracy.</strong> The runner compared each timing warm-up result with pre-built base R on identical inputs with the same thread budget.
      Across all entries, the largest value of <code>|result − reference| / (1 + |reference|)</code> was ${number(meta.maxError)}.
      The horizontal axis uses equally spaced row counts. The CSV includes the error and all batch timings for each point.</p>
    <p><strong>Full fits.</strong> Logistic and Poisson regression use ordinary products and Newton updates from zero with a unit ridge
      penalty on every coefficient. Both stop when every update is smaller than 10<sup>−8</sup>.</p>`;
})();
