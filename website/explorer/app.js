(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const form = $("controls");
  const profile = window.XTX_PROFILE;
  if (!document.documentElement.dataset.theme && window.matchMedia?.("(prefers-color-scheme: dark)")?.matches) {
    document.documentElement.dataset.theme = "dark";
  }
  if (!profile?.rows?.length || !profile.operations?.length) {
    $("summary").textContent = "Benchmark data could not be loaded.";
    $("guide").textContent = "Reload the page or use the CSV download.";
    $("setup").hidden = true;
    return;
  }

  const { rows, operations, meta = {} } = profile;
  const layouts = {mixed: "Mixed", interaction: "Factor interaction", continuous: "Continuous"};
  const formulas = {
    mixed: ["~ x + b + f", "A continuous variable x, a binary variable b and a factor f."],
    interaction: ["~ x * f", "Each factor level has its own intercept and slope."],
    continuous: ["~ 0 + Z", "One matrix term Z with independent normal columns. The pre-built case reuses this formula design."]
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

  function chart(series, heights, speed) {
    const values = series.flatMap(s => s.points.map(p => p.value)).filter(v => v > 0);
    if (!values.length) return "<p>No comparable measurements.</p>";
    const min = Math.log10(Math.min(...values));
    const max = Math.log10(Math.max(...values));
    // Pad very close results to avoid exaggerating small differences.
    const pad = Math.max(0.065 * (max - min), (0.7 - max + min) / 2, 0.035);
    const lo = min - pad, hi = max + pad;
    const y = v => 146 - 132 * (Math.log10(v) - lo) / (hi - lo);
    const x = i => heights.length === 1 ? 202 : 80 + 242 * i / (heights.length - 1);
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
    let svg = '<svg class="plot" viewBox="0 0 360 179" aria-hidden="true">';
    for (const {value} of candidates.sort((a, b) => a.priority - b.priority)) {
      const pos = y(value);
      if (ticks.some(v => Math.abs(pos - v) < 26)) continue;
      ticks.push(pos);
      svg += `<path d="M62 ${pos}H341" class="${speed && value === 1 ? "parity" : "gridline"}"/>
        <text x="54" y="${pos + 4}" text-anchor="end">${number(value)}${speed ? "×" : ""}</text>`;
    }
    svg += '<text x="6" y="172">Rows</text>';
    heights.forEach((n, i) => {
      svg += `<text x="${x(i)}" y="172" text-anchor="middle">${rowLabel(n)}</text>`;
    });
    const marks = [];
    series.forEach(({key, points}, j) => {
      const [name, path, dash] = methods[key];
      let line = "", move = true;
      points.forEach(({value, row}, i) => {
        if (!(value > 0)) { move = true; return; }
        const px = x(i) + (j - (series.length - 1) / 2) * 5;
        const py = y(value);
        line += (move ? "M" : "L") + px + " " + py;
        move = false;
        const tooltip = name + " · " + comma(row.n) + " rows · " + number(row.ms, 5) + " ms" +
          (speed ? " · " + number(value) + "×" : "");
        marks.push(`<g class="${key}" transform="translate(${px} ${py})">
          <title>${tooltip}</title><circle fill="transparent" r="9"/>
          <path class="point" d="${path}" fill="currentColor"/></g>`);
      });
      if (line) svg += `<path class="trace ${key}" d="${line}" stroke="currentColor" stroke-dasharray="${dash || "none"}"/>`;
    });
    return svg + marks.join("") + "</svg>";
  }

  function card(operation, data, keys, speed) {
    const heights = numeric(data.map(r => r.n));
    const series = keys.map(key => ({
      key,
      points: heights.map(n => {
        const row = data.find(r => r.n === n && r.method === key);
        const base = data.find(r => r.n === n && r.method === "base-r");
        const value = speed ? base?.ms / row?.ms : row?.ms;
        return {row, value: Number.isFinite(value) && value > 0 ? value : null};
      })
    }));
    const unit = speed ? "Speedup" : "Time (ms)";
    const title = escape(operation.label);
    const headings = heights.map(n => `<th scope="col">${rowLabel(n)}</th>`).join("");
    const body = series.map(s => {
      const cells = s.points.map(({value}) => `<td>${number(value)}${speed && value ? "×" : ""}</td>`).join("");
      return `<tr><th scope="row">${label(s.key)}</th>${cells}</tr>`;
    }).join("");
    const ranges = heights.map((n, i) => series.map(({key, points}) => {
      const row = points[i].row;
      if (!row) return "";
      return `<tr><th scope="row">${methods[key][0]}</th><td>${comma(n)}</td>
        <td>${row.reps}</td><td>${number(row.low, 4)}</td><td>${number(row.ms, 4)}</td><td>${number(row.high, 4)}</td></tr>`;
    }).join("")).join("");
    return `<article>
      <div class="family">${escape(operation.family)}</div>
      <h3>${title}</h3>
      <p>${escape(operation.description)}</p>
      ${chart(series, heights, speed)}
      <div class="values">
        <table aria-label="${title}. ${unit} by number of rows">
          <thead><tr><th scope="col">${unit}</th>${headings}</tr></thead>
          <tbody>${body}</tbody>
        </table>
      </div>
      <details>
        <summary>Timing ranges (ms)</summary>
        <div class="values">
          <table aria-label="${title}. Elapsed milliseconds">
            <thead><tr><th scope="col">Method</th><th scope="col">Rows</th>
              <th scope="col">Batches</th><th scope="col">Min</th><th scope="col">Median</th><th scope="col">Max</th></tr></thead>
            <tbody>${ranges}</tbody>
          </table>
        </div>
      </details>
    </article>`;
  }

  const designs = unique(rows.map(r => r.layout));
  const widths = numeric(rows.map(r => r.p));
  const families = unique(operations.map(op => op.family));
  options($("layout"), Object.entries(layouts).filter(([v]) => designs.includes(v)));
  const defaultWidth = String(widths.at(-1));
  options($("width"), widths.map(p => [p, comma(p) + " columns"]), defaultWidth);
  const million = new Set(rows.filter(r => r.n === 1000000).map(r => r.op));
  const categories = [["", "All categories"]];
  if (million.size) categories.push(["million", "Up to 1M rows"]);
  options($("family"), [...categories, ...families.map(v => [v, v])]);

  function inCategory(op, family) {
    return family === "million" ? million.has(op.id) : !family || family === op.family;
  }

  function setOperations(selected) {
    const family = $("family").value;
    const matches = operations.filter(op => inCategory(op, family));
    options($("op"), [["", "All operations"], ...matches.map(op => [op.id, op.label])], selected);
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
    const [formula, description] = formulas[layout];
    $("formula").innerHTML = "<code>" + escape(formula) + "</code> " + escape(description);
    $("legend").innerHTML = keys.map(label).join("");
    $("guide").textContent = (speed
      ? "Speedup vs base R. Above 1× is faster."
      : "Median time in milliseconds. Lower is faster.") +
      " Each chart has a log scale on the vertical axis. Row counts are equally spaced.";
    $("grid").classList.toggle("single", visible.length === 1);
    $("grid").innerHTML = data.length ? visible.map(item =>
      card(item, data.filter(r => r.op === item.id), keys, speed)).join("") :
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
  const filters = $("show-filters");
  filters.addEventListener("click", () => {
    const open = filters.getAttribute("aria-expanded") === "true";
    filters.setAttribute("aria-expanded", String(!open));
    filters.textContent = open ? "Filter charts" : "Hide filters";
  });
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
      The CSV includes the error and all batch timings for each point.</p>
    <p><strong>Full fits.</strong> Logistic and Poisson regression use ordinary products and Newton updates from zero with a unit ridge
      penalty on every coefficient. Both stop when every update is smaller than 10<sup>−8</sup>.</p>`;
})();
