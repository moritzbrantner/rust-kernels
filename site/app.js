const runtimeStatus = requiredElement("#runtime-status");
const SVG_NS = "http://www.w3.org/2000/svg";

function requiredElement(selector) {
  const element = document.querySelector(selector);
  if (!(element instanceof HTMLElement)) {
    throw new Error(`Missing required element: ${selector}`);
  }
  return element;
}

function requiredInput(selector) {
  const element = document.querySelector(selector);
  if (!(element instanceof HTMLInputElement)) {
    throw new Error(`Missing required input: ${selector}`);
  }
  return element;
}

function htmlElement(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

function svgElement(tag, attributes = {}, text) {
  const element = document.createElementNS(SVG_NS, tag);
  for (const [name, value] of Object.entries(attributes)) {
    element.setAttribute(name, String(value));
  }
  if (text !== undefined) element.textContent = text;
  return element;
}

async function instantiateWasm(url) {
  if (typeof WebAssembly !== "object") {
    throw new Error("This browser does not support WebAssembly, or it is turned off (some private or lockdown modes do that).");
  }

  let response;
  try {
    response = await fetch(url);
  } catch {
    throw new Error("The WebAssembly module could not be downloaded. Check your connection.");
  }
  if (!response.ok) {
    throw new Error(`The WebAssembly module could not be downloaded (HTTP ${response.status}).`);
  }

  if (WebAssembly.instantiateStreaming) {
    try {
      return await WebAssembly.instantiateStreaming(response.clone(), {});
    } catch {
      // Static hosts do not always send application/wasm. The byte fallback keeps Pages portable.
    }
  }

  const bytes = await response.arrayBuffer();
  return WebAssembly.instantiate(bytes, {});
}

function expectFunctions(exports, names) {
  for (const name of names) {
    if (typeof exports[name] !== "function") {
      throw new Error(`WebAssembly module does not expose ${name}.`);
    }
  }
}

function enableWasmControls() {
  for (const fieldset of document.querySelectorAll("[data-wasm-control]")) {
    if (fieldset instanceof HTMLFieldSetElement) {
      fieldset.disabled = false;
    }
  }
}

function formatNumber(value) {
  return Number(value).toLocaleString(undefined, { maximumFractionDigits: 4 });
}

function ordinal(value) {
  const suffix = { one: "st", two: "nd", few: "rd", other: "th" };
  return `${value}${suffix[new Intl.PluralRules("en", { type: "ordinal" }).select(value)]}`;
}

function setMaximum(input, maximum) {
  input.max = String(maximum);
  requiredElement(`[data-range-of="${input.id}"]`).textContent = `${input.min} to ${maximum}`;
}

/** Puts every control of a lab back to its value in the HTML, then renders the lab once. */
function bindReset(selector, inputs, render) {
  requiredElement(selector).addEventListener("click", () => {
    for (const input of inputs) {
      input.value = input.defaultValue;
      input.checked = input.defaultChecked;
    }
    render();
  });
}

function renderBars(container, values, selectedStart, selectedEnd) {
  const top = Math.max(...values, 0);
  const bottom = Math.min(...values, 0);
  const percent = (value) => (value / (top - bottom)) * 100;
  container.replaceChildren(
    ...values.map((value, index) => {
      const wrap = htmlElement("div", "bar-wrap");
      const stage = htmlElement("div", "bar-stage");
      const zero = htmlElement("div", "bar-zero");
      zero.style.bottom = `${percent(-bottom)}%`;

      const bar = htmlElement("div", `bar${index >= selectedStart && index < selectedEnd ? " selected" : ""}`);
      bar.style.height = `${percent(Math.abs(value))}%`;
      bar.style.bottom = `${percent(Math.min(value, 0) - bottom)}%`;
      stage.append(zero, bar);

      wrap.append(stage, htmlElement("strong", "bar-value", String(value)), htmlElement("span", "bar-index", String(index)));
      return wrap;
    }),
  );
  const list = values.map((value, index) => `index ${index}: ${value}`).join(", ");
  const selection = selectedStart === selectedEnd ? "No bar is selected." : `Indices ${selectedStart} to ${selectedEnd - 1} are selected.`;
  container.setAttribute("aria-label", `Bar chart of the stored values. ${list}. ${selection}`);
}

function initializeFenwick(exports) {
  const startInput = requiredInput("#fenwick-start");
  const endInput = requiredInput("#fenwick-end");
  const startLabel = requiredElement("#fenwick-start-label");
  const endLabel = requiredElement("#fenwick-end-label");
  const resultStart = requiredElement("#fenwick-result-start");
  const resultEnd = requiredElement("#fenwick-result-end");
  const result = requiredElement("#fenwick-result");
  const explanation = requiredElement("#fenwick-explanation");
  const bars = requiredElement("#fenwick-bars");

  const length = Number(exports.fenwick_dataset_len());
  const values = Array.from({ length }, (_, index) => Number(exports.fenwick_dataset_value(index)));
  setMaximum(startInput, length);
  setMaximum(endInput, length);

  const render = (changed) => {
    let start = Number(startInput.value);
    let end = Number(endInput.value);
    if (start > end) {
      if (changed === startInput) {
        end = start;
        endInput.value = String(end);
      } else {
        start = end;
        startInput.value = String(start);
      }
    }

    startLabel.textContent = String(start);
    endLabel.textContent = String(end);
    resultStart.textContent = String(start);
    resultEnd.textContent = String(end);
    const sum = String(exports.fenwick_range_sum(start, end));
    result.textContent = sum;
    const terms = values.slice(start, end).map((value) => (value < 0 ? `(${value})` : String(value)));
    explanation.textContent =
      start === end
        ? "Start and End are equal, so the range contains no values and its sum is 0."
        : `The highlighted bars added up: ${terms.join(" + ")} = ${sum}.`;
    renderBars(bars, values, start, end);
  };

  startInput.addEventListener("input", () => render(startInput));
  endInput.addEventListener("input", () => render(endInput));
  bindReset("#fenwick-reset", [startInput, endInput], render);
  render();
}

function initializeUnionFind(exports) {
  const graph = requiredElement("#union-graph");
  const edgesContainer = requiredElement("#union-edges");
  const result = requiredElement("#union-result");
  const explanation = requiredElement("#union-explanation");
  const nodeCount = Number(exports.union_find_node_count());
  const edgeCount = Number(exports.union_find_edge_count());

  // Two rows, the second one right to left, so that consecutive nodes are neighbours.
  const columns = Math.ceil(nodeCount / 2);
  const position = (node) => ({
    x: 50 + 110 * (node < columns ? node : 2 * columns - 1 - node),
    y: node < columns ? 40 : 140,
  });

  const edges = Array.from({ length: edgeCount }, (_, index) => {
    const left = Number(exports.union_find_edge_left(index));
    const right = Number(exports.union_find_edge_right(index));
    const input = document.createElement("input");
    input.type = "checkbox";
    input.defaultChecked = index < 3;
    const label = htmlElement("label", "edge-option");
    label.append(input, htmlElement("span", "", `${left} — ${right}`));

    const from = position(left);
    const to = position(right);
    const line = svgElement("line", { x1: from.x, y1: from.y, x2: to.x, y2: to.y, class: "union-edge" });
    return { input, label, line };
  });
  edgesContainer.replaceChildren(...edges.map((edge) => edge.label));

  const nodes = Array.from({ length: nodeCount }, (_, node) => {
    const { x, y } = position(node);
    const group = svgElement("g", { class: "union-node" });
    group.append(svgElement("circle", { cx: x, cy: y, r: 22 }), svgElement("text", { x, y, dy: "0.35em" }, String(node)));
    return group;
  });
  const svg = svgElement("svg", { viewBox: `0 0 ${110 * columns - 10} 180`, "aria-hidden": "true" });
  svg.append(...edges.map((edge) => edge.line), ...nodes);
  graph.replaceChildren(svg);

  const render = () => {
    let mask = 0;
    let selected = 0;
    for (const [index, { input, line }] of edges.entries()) {
      line.classList.toggle("selected", input.checked);
      if (input.checked) {
        mask |= 1 << index;
        selected += 1;
      }
    }

    const components = new Map();
    for (let node = 0; node < nodeCount; node += 1) {
      const root = Number(exports.union_find_component_root(mask, node));
      nodes[node].dataset.root = String(root % 6);
      components.set(root, [...(components.get(root) ?? []), node]);
    }
    const count = Number(exports.union_find_component_count(mask));
    result.textContent = String(count);

    const groups = [...components.values()].map((members) => `{${members.join(", ")}}`).join("  ");
    const redundant = selected - (nodeCount - count);
    const loops =
      redundant === 0
        ? ""
        : ` ${redundant} of the ${selected} selected edges ${redundant === 1 ? "joins" : "join"} nodes that were already connected, so the count does not drop for ${redundant === 1 ? "it" : "them"}.`;
    explanation.textContent = `Groups: ${groups}.${loops}`;
    graph.setAttribute("aria-label", `Graph of ${nodeCount} nodes with ${selected} selected edges. Groups: ${groups}.`);
  };

  const inputs = edges.map((edge) => edge.input);
  for (const input of inputs) {
    input.addEventListener("change", render);
  }
  bindReset("#union-reset", inputs, render);
  render();
}

function initializeQuickselect(exports) {
  const rankInput = requiredInput("#quickselect-rank");
  const rankLabel = requiredElement("#quickselect-rank-label");
  const resultRank = requiredElement("#quickselect-result-rank");
  const result = requiredElement("#quickselect-result");
  const explanation = requiredElement("#quickselect-explanation");
  const inputContainer = requiredElement("#quickselect-input");
  const valuesContainer = requiredElement("#quickselect-values");
  const length = Number(exports.quickselect_dataset_len());
  setMaximum(rankInput, Math.max(0, length - 1));

  const input = Array.from({ length }, (_, index) => Number(exports.quickselect_dataset_value(index)));
  inputContainer.replaceChildren(...input.map((value) => htmlElement("span", "value-chip", String(value))));
  inputContainer.setAttribute("aria-label", `Input values: ${input.join(", ")}`);

  const render = () => {
    const nth = Number(rankInput.value);
    const selected = Number(exports.quickselect_value(nth));
    const values = Array.from({ length }, (_, index) => Number(exports.quickselect_partition_value(nth, index)));

    rankLabel.textContent = String(nth);
    resultRank.textContent = String(nth);
    result.textContent = String(selected);
    const smallest = nth === 0 ? "smallest" : `${ordinal(nth + 1)} smallest`;
    const sides = [
      nth > 0 ? `values to its left are at most ${selected}` : "",
      nth < length - 1 ? `values to its right are at least ${selected}` : "",
    ].filter(Boolean);
    explanation.textContent = `Rank ${nth} is the ${smallest} value. The ${sides.join(" and the ")}. They do not have to be in order.`;
    valuesContainer.replaceChildren(
      ...values.map((value, index) =>
        htmlElement("span", `value-chip${index === nth ? " selected" : index < nth ? " before" : " after"}`, String(value)),
      ),
    );
    valuesContainer.setAttribute("aria-label", `Values after selection: ${values.join(", ")}. Position ${nth} is selected.`);
  };

  rankInput.addEventListener("input", render);
  bindReset("#quickselect-reset", [rankInput], render);
  render();
}

function initializeMorton(exports) {
  const xInput = requiredInput("#morton-x");
  const yInput = requiredInput("#morton-y");
  const xLabel = requiredElement("#morton-x-label");
  const yLabel = requiredElement("#morton-y-label");
  const resultX = requiredElement("#morton-result-x");
  const resultY = requiredElement("#morton-result-y");
  const result = requiredElement("#morton-result");
  const explanation = requiredElement("#morton-explanation");
  const grid = requiredElement("#morton-grid");
  const size = 8;
  const bits = 3;
  const cells = [];

  const select = (x, y) => {
    xInput.value = String(x);
    yInput.value = String(y);
    render();
  };

  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      const key = Number(exports.morton2_key(x, y));
      const cell = htmlElement("button", "morton-cell", String(key));
      cell.type = "button";
      cell.setAttribute("aria-label", `x ${x}, y ${y}, Morton key ${key}`);
      cell.addEventListener("click", () => select(x, y));
      cells.push({ cell, x, y, key });
    }
  }

  const points = [...cells].sort((a, b) => a.key - b.key).map(({ x, y }) => `${x + 0.5},${y + 0.5}`);
  const path = svgElement("svg", { class: "morton-path", viewBox: `0 0 ${size} ${size}`, preserveAspectRatio: "none", "aria-hidden": "true" });
  const visited = svgElement("polyline", { class: "visited" });
  path.append(svgElement("polyline", { points: points.join(" ") }), visited);
  grid.replaceChildren(...cells.map(({ cell }) => cell), path);

  // One tab stop for the 64 cells; arrow keys move the selection inside the grid.
  grid.addEventListener("keydown", (event) => {
    const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
    if (!step || event.altKey || event.ctrlKey || event.metaKey) return;
    event.preventDefault();
    const clamp = (value) => Math.min(size - 1, Math.max(0, value));
    const x = clamp(Number(xInput.value) + step[0]);
    const y = clamp(Number(yInput.value) + step[1]);
    select(x, y);
    cells[y * size + x].cell.focus();
  });

  const render = () => {
    const x = Number(xInput.value);
    const y = Number(yInput.value);
    const key = Number(exports.morton2_key(x, y));
    xLabel.textContent = String(x);
    yLabel.textContent = String(y);
    resultX.textContent = String(x);
    resultY.textContent = String(y);
    result.textContent = String(key);
    visited.setAttribute("points", points.slice(0, key + 1).join(" "));

    const binary = (value, width) => value.toString(2).padStart(width, "0");
    const interleaved = [...binary(key, 2 * bits)].map((bit, index) => htmlElement(index % 2 ? "u" : "span", "", bit));
    const code = htmlElement("code", "morton-bits");
    code.append(...interleaved);
    const xBits = document.createElement("code");
    xBits.append(htmlElement("u", "", binary(x, bits)));
    explanation.replaceChildren(
      "In binary, x is ", xBits, " and y is ", htmlElement("code", "", binary(y, bits)), ". Alternating their bits gives ", code,
      `, which is ${key}. Underlined bits come from x. The line visits the cells in key order; the thick part ends at your cell.`,
    );

    for (const entry of cells) {
      const active = entry.x === x && entry.y === y;
      entry.cell.classList.toggle("selected", active);
      entry.cell.setAttribute("aria-pressed", String(active));
      entry.cell.tabIndex = active ? 0 : -1;
    }
  };

  xInput.addEventListener("input", render);
  yInput.addEventListener("input", render);
  bindReset("#morton-reset", [xInput, yInput], render);
  render();
}

function renderStatsPlot(container, values, count, mean, deviation) {
  const low = Math.min(...values) - 1;
  const high = Math.max(...values) + 1;
  const width = 360;
  const baseline = 104;
  const scale = (value) => 16 + ((value - low) / (high - low)) * (width - 32);

  const svg = svgElement("svg", { viewBox: `0 0 ${width} 132`, "aria-hidden": "true" });
  svg.append(
    svgElement("rect", { class: "stats-band", x: scale(mean - deviation), y: 24, width: scale(mean + deviation) - scale(mean - deviation), height: baseline - 24 }),
    svgElement("line", { class: "stats-axis", x1: 8, x2: width - 8, y1: baseline, y2: baseline }),
  );
  for (let tick = Math.ceil(low); tick <= high; tick += 1) {
    svg.append(svgElement("text", { class: "stats-tick", x: scale(tick), y: baseline + 18 }, String(tick)));
  }
  const stacked = new Map();
  for (const [index, value] of values.entries()) {
    const level = stacked.get(value) ?? 0;
    stacked.set(value, level + 1);
    svg.append(svgElement("circle", { class: index < count ? "stats-dot arrived" : "stats-dot", cx: scale(value), cy: baseline - 11 - level * 20, r: 8 }));
  }
  svg.append(
    svgElement("line", { class: "stats-mean", x1: scale(mean), x2: scale(mean), y1: 20, y2: baseline }),
    svgElement("text", { class: "stats-mean-label", x: scale(mean), y: 14 }, `mean ${formatNumber(mean)}`),
  );
  container.replaceChildren(svg);
}

function initializeRunningStats(exports) {
  const countInput = requiredInput("#stats-count");
  const countLabel = requiredElement("#stats-count-label");
  const meanOutput = requiredElement("#stats-mean");
  const varianceOutput = requiredElement("#stats-variance");
  const explanation = requiredElement("#stats-explanation");
  const valuesContainer = requiredElement("#stats-values");
  const plot = requiredElement("#stats-plot");
  const length = Number(exports.running_stats_dataset_len());
  const values = Array.from({ length }, (_, index) => Number(exports.running_stats_dataset_value(index)));
  setMaximum(countInput, length);

  const render = () => {
    const count = Number(countInput.value);
    const mean = Number(exports.running_stats_mean(count));
    const variance = Number(exports.running_stats_population_variance(count));
    const deviation = Math.sqrt(variance);
    countLabel.textContent = String(count);
    meanOutput.textContent = formatNumber(mean);
    varianceOutput.textContent = formatNumber(variance);
    explanation.textContent =
      count === 1
        ? "With one sample the mean is that sample and the variance is 0. Move the slider to let more samples arrive."
        : `The shaded band is one standard deviation (the square root of the variance, ${formatNumber(deviation)}) on each side of the mean.${count < length ? " Outlined dots have not arrived yet." : ""}`;
    valuesContainer.replaceChildren(
      ...values.map((value, index) => htmlElement("span", `value-chip${index < count ? " selected" : " muted"}`, formatNumber(value))),
    );
    valuesContainer.setAttribute("aria-label", `Samples in arrival order: ${values.join(", ")}. The first ${count} have arrived.`);
    renderStatsPlot(plot, values, count, mean, deviation);
    plot.setAttribute("aria-label", `Dot plot of the samples. Mean ${formatNumber(mean)}, standard deviation ${formatNumber(deviation)}.`);
  };

  countInput.addEventListener("input", render);
  bindReset("#stats-reset", [countInput], render);
  render();
}

try {
  const { instance } = await instantiateWasm("./pkg/rust_kernels_web_demo.wasm");
  const exports = instance.exports;
  expectFunctions(exports, [
    "fenwick_dataset_len",
    "fenwick_dataset_value",
    "fenwick_range_sum",
    "union_find_node_count",
    "union_find_edge_count",
    "union_find_edge_left",
    "union_find_edge_right",
    "union_find_component_count",
    "union_find_component_root",
    "quickselect_dataset_len",
    "quickselect_dataset_value",
    "quickselect_value",
    "quickselect_partition_value",
    "morton2_key",
    "running_stats_dataset_len",
    "running_stats_dataset_value",
    "running_stats_mean",
    "running_stats_population_variance",
  ]);

  initializeFenwick(exports);
  initializeUnionFind(exports);
  initializeQuickselect(exports);
  initializeMorton(exports);
  initializeRunningStats(exports);
  enableWasmControls();
  document.documentElement.dataset.wasm = "ready";
  runtimeStatus.dataset.state = "ready";
  runtimeStatus.textContent = "Live examples are running the repository's Rust kernels as WebAssembly.";
} catch (error) {
  document.documentElement.dataset.wasm = "error";
  const reason = error instanceof Error ? error.message : "The WebAssembly module could not be started.";
  runtimeStatus.dataset.state = "error";
  runtimeStatus.textContent = `The live examples are not running. ${reason}`;
  for (const note of document.querySelectorAll("[data-lab-note]")) {
    const reload = htmlElement("button", "button", "Reload the page");
    reload.type = "button";
    reload.addEventListener("click", () => location.reload());
    note.replaceChildren(htmlElement("span", "", `This lab is not running. ${reason}`), reload);
  }
}
