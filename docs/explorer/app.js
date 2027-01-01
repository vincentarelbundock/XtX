(() => {
  "use strict";
  const root = document.getElementById("xtx-explorer");
  root.innerHTML = `
    <form id="controls" hidden aria-label="Benchmark settings">
      <div class="explorer-heading">
        <div class="toolbar">
          <span id="matrix-label">Matrix:</span>
          <fieldset class="segments" aria-labelledby="matrix-label">
            <label><input name="mode" type="radio" value="ready"><span>Pre-built</span></label>
            <label><input name="mode" type="radio" value="build" checked><span>Build + Run</span></label>
          </fieldset>
          <fieldset class="segments" aria-label="Language">
            <label><input name="lang" type="radio" value="r" checked><span>R</span></label>
            <label><input name="lang" type="radio" value="python"><span>Python</span></label>
          </fieldset>
        </div>
      </div>
      <div class="topics" role="radiogroup" aria-label="Topic">
        <label><input name="family" type="radio" value="All" checked><span>All</span></label>
        <label><input name="family" type="radio" value="Products"><span>Products</span></label>
        <label><input name="family" type="radio" value="Matrices"><span>Predictions & matrices</span></label>
        <label><input name="family" type="radio" value="Groups"><span>Groups</span></label>
        <label><input name="family" type="radio" value="Reuse"><span>Reuse</span></label>
        <label><input name="family" type="radio" value="Fits"><span>Fits</span></label>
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

  // Compare both widths and all three designs on the same log scale.
  function axis(values) {
    const min = Math.log10(Math.min(1, ...values));
    const max = Math.log10(Math.max(1, ...values));
    // Pad very close results to avoid exaggerating small differences.
    const pad = Math.max(0.065 * (max - min), (0.7 - max + min) / 2, 0.035);
    const lo = min - pad, hi = max + pad;
    const y = v => 94 - 86 * (Math.log10(v) - lo) / (hi - lo);
    const candidates = [];
    for (let d = Math.floor(lo); d <= Math.floor(hi); d++) {
      for (const m of [1, 2, 5, 3, 4, 6, 8, 1.5, 2.5, 7, 9]) {
        const value = m * 10 ** d;
        if (Math.log10(value) >= lo && Math.log10(value) <= hi) {
          candidates.push({value, priority: value === 1 ? 0 : m === 1 ? 1 : [2, 5].includes(m) ? 2 : 3});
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
      svg += `<path d="M46 ${pos}H218" class="${value === 1 ? "parity" : "gridline"}"/>
        <text x="41" y="${pos + 4}" text-anchor="end">${tick}×</text>`;
    }
    return {y, ticks: svg};
  }

  function chart({key, width, points, description}, scale) {
    const x = i => 60 + 148 * i / (points.length - 1);
    const step = (x(1) - x(0)) / 2;
    const line = points.map((p, i) => x(i) + " " + scale.y(p.ratio)).join("L");
    const marks = points.map(({n, ratio, reference, elapsed}, i) => {
      const left = i ? x(i) - step : 46;
      const right = i === points.length - 1 ? 229 : x(i) + step;
      const label = `${comma(n)} rows, ${reading(ratio)}×. ${baseline} ${reading(reference)} ms, ${xtx} ${reading(elapsed)} ms.`;
      return `<text x="${x(i)}" y="111" text-anchor="middle">${rowLabel(n)}</text>
        <g class="point" role="img" tabindex="${i ? -1 : 0}" aria-label="${label}"
           data-n="${n}" data-base="${reference}" data-ms="${elapsed}">
          <rect x="${left}" width="${right - left}" height="116" fill="transparent"/>
          <circle cx="${x(i)}" cy="${scale.y(ratio)}" r="3.5"/>
        </g>`;
    });
    return `<figure data-layout="${key}" data-width="${width}">
      <figcaption>${layouts[key]} · ${width} cols</figcaption>
      <svg class="plot" viewBox="0 0 229 116" role="group" aria-label="${escape(description)}">
        ${scale.ticks}<path class="trace" d="M${line}"/>${marks.join("")}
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
        const reference = entries.find(r => r.n === n && r.method === referenceKey).ms;
        const elapsed = entries.find(r => r.n === n && r.method !== referenceKey).ms;
        return {n, reference, elapsed, ratio: reference / elapsed};
      });
      const description = `${op.label}, ${layouts[key]}, ${width} columns, speedup vs ${baseline}`;
      return {key, width, points, description};
    }));
    const scale = axis(plots.flatMap(plot => plot.points.map(p => p.ratio)));
    return `<div class="facets" data-op="${op.id}">
      <span class="operation" title="${escape(op.description)}">${escape(captions[op.id] ?? op.label)}</span>
      ${widths.map(p => `<span class="width">${p}</span>`).join("")}
      ${plots.map(plot => chart(plot, scale)).join("")}
    </div>`;
  }

  const grid = $("grid"), tip = $("timing");
  let baseline, xtx, active;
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
    const {n, base, ms} = point.dataset;
    tip.innerHTML = `<div>${comma(n)} rows<strong>${reading(base / ms)}×</strong></div>
      <div>${baseline}<span>${reading(base)} ms</span></div>
      <div>${xtx}<span>${reading(ms)} ms</span></div>`;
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
  const topics = form.querySelector(".topics");
  function revealTopic() {
    const tab = topics.querySelector(":checked").parentNode;
    if (tab.offsetLeft < topics.scrollLeft) topics.scrollLeft = tab.offsetLeft;
    if (tab.offsetLeft + tab.offsetWidth > topics.scrollLeft + topics.clientWidth) {
      topics.scrollLeft = tab.offsetLeft + tab.offsetWidth - topics.clientWidth;
    }
  }
  window.addEventListener("resize", () => {
    hideTiming();
    revealTopic();
  });

  function render() {
    hideTiming();
    const state = new FormData(form);
    const {lang, mode, family} = Object.fromEntries(state);
    const referenceKey = lang === "python" ? "numpy" : "base-r";
    baseline = lang === "python" ? "NumPy" : "Base R";
    xtx = lang === "python" ? "XtX Python" : "XtX R";
    const data = rows.filter(r => r.mode === mode && (r.method === referenceKey || r.method === "xtx-" + lang));
    const visible = operations.filter(op => family === "All" || op.family === family ||
      (family === "Matrices" && op.family === "Predictions"));
    $("summary").textContent = visible.length + " operations, " + xtx + " speedup vs " + baseline;
    $("legend").innerHTML = `<span class="reference">${baseline}</span><span class="series">${xtx}</span>`;
    $("guide").textContent = "Speedup vs " + baseline + " (×) · log scale";
    grid.innerHTML = visible.map(op => panels(op, data.filter(r => r.op === op.id), referenceKey)).join("");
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
  topics.addEventListener("change", revealTopic);
  render();
  revealTopic();
  document.fonts.ready.then(revealTopic);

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
      Speedup divides the reference median (base R or NumPy) by the XtX median
      for the same design, size and timing mode. The dashed line marks equal times.
      A value of 2× means XtX took half as long. Hover or tap a point to see both medians.
      Use Tab to focus a chart and the left and right arrow keys to move between row counts.</p>
    <p><strong>Designs.</strong> Width counts columns after expanding factors. Mixed combines an intercept,
      a continuous variable, a binary variable and a factor. Factor interaction gives each level its own
      intercept and slope. Continuous uses a matrix of independent normal columns as a single formula term.
      Grouped operations use ${escape(meta.groups ?? 64)} groups. Five operations extend to one million rows. Each set of six plots shares a vertical scale.</p>
    <p><strong>Environment.</strong> The runner requested ${escape(meta.threads ?? 4)} XtX workers and
      ${escape(meta.blas ?? 1)} BLAS thread${Number(meta.blas ?? 1) === 1 ? "" : "s"}.
      These measurements describe one machine. Results can differ on other systems.
      ${run ? '<br><small>' + escape(run) + '</small>' : ""}</p>
    <p>See <a href="https://github.com/vincentarelbundock/XtX/blob/experiment/architecture/notes/architecture/study/continuous.md">when base R wins on continuous designs</a>
      for paired measurements and the effect of matrix construction.</p>
    <p><strong>Accuracy.</strong> The runner compared each warm-up result with base R on identical inputs.
      Across all entries, the largest value of <code>|result − reference| / (1 + |reference|)</code> was ${number(meta.maxError)}.
      The horizontal axis uses equally spaced row counts. The CSV includes the error and all batch timings for each point.</p>
    <p><strong>Full fits.</strong> Logistic and Poisson regression use ordinary products and Newton updates from zero with a unit ridge
      penalty on every coefficient. Both stop when every update is smaller than 10<sup>−8</sup>.</p>`;
})();
