// Browser comparison page: rust-kernels through its WASM boundary vs pmndrs/math (npm `math`).
// Query parameters:
//   competitor=<base URL of the `math` package>  (default: pinned jsDelivr URL)
//   suites=noise,shapes   profile=quick|full   filter=<substring>   autorun=1
// The headless runner (benchmarks/browser/run.mjs) reads `window.__benchResult`.

import { DEFAULT_COMPETITOR_BASE, PROFILES, instantiateWasm, loadCompetitor } from "./bench/harness.js";
import { NOISE_EXPORTS, noiseScenarios, runNoiseSuite } from "./bench/noise.js";
import { SHAPE_EXPORTS, runShapesSuite, shapeScenarios } from "./bench/shapes.js";

// `extraRows` counts rows a suite always measures in addition to its scenarios (the noise table setup).
const SUITES = {
  noise: { exports: NOISE_EXPORTS, run: runNoiseSuite, scenarios: noiseScenarios, extraRows: 1 },
  shapes: { exports: SHAPE_EXPORTS, run: runShapesSuite, scenarios: shapeScenarios, extraRows: 0 },
};

/** Two times closer than this factor are reported as about equal in the summary sentence. */
const TIE_FACTOR = 1.1;

const COLUMNS = ["suite", "scenario", "size", "rust kernel", "rust e2e", "pmndrs", "pmndrs/rust", "check"];
const COLUMN_CLASSES = ["col-suite", "col-scenario", "col-size", "col-time num", "col-time num", "col-time num", "col-ratio num", "col-check"];

const params = new URLSearchParams(location.search);
const status = document.querySelector("#bench-status");
const metadata = document.querySelector("#bench-metadata");
const tbody = document.querySelector("#bench-rows");
const sanityList = document.querySelector("#bench-sanity");
const rawOutput = document.querySelector("#bench-json");
const form = document.querySelector("#bench-form");
const inputs = document.querySelector("#bench-inputs");
const runButton = document.querySelector("#bench-run");
const stopButton = document.querySelector("#bench-stop");
const profileSelect = document.querySelector("#bench-profile");
const filterInput = document.querySelector("#bench-filter");
const progress = document.querySelector("#bench-progress");
const progressBar = document.querySelector("#bench-progress-bar");
const progressText = document.querySelector("#bench-progress-text");
const emptyNote = document.querySelector("#bench-empty");
const results = document.querySelector("#bench-results");
const summary = document.querySelector("#bench-summary");
const caveat = document.querySelector("#bench-caveat");
const details = document.querySelector("#bench-details");

class StoppedByVisitor extends Error {}

let stopRequested = false;
let wasHidden = false;

function setStatus(state, text) {
  status.dataset.state = state;
  status.textContent = text;
}

function errorMessage(error) {
  return error instanceof Error ? error.message : String(error);
}

function fmt(value, digits = 1) {
  return value === null || value === undefined ? "—" : value.toFixed(digits);
}

function appendRow(entry) {
  const tr = document.createElement("tr");
  tr.setAttribute("role", "row");
  const cells = [
    entry.suite,
    entry.scenario,
    entry.size,
    fmt(entry.rustKernelNsPerItem),
    fmt(entry.rustEndToEndNsPerItem),
    fmt(entry.jsNsPerItem),
    entry.jsOverRust === null ? "—" : `${entry.jsOverRust.toFixed(2)}×`,
    `${entry.check.ok ? "ok" : "CHECK"} · ${entry.check.detail}`,
  ];
  for (const [index, text] of cells.entries()) {
    const td = document.createElement("td");
    td.setAttribute("role", "cell");
    td.textContent = text;
    td.dataset.label = COLUMNS[index];
    td.className = COLUMN_CLASSES[index];
    if (index === 7 && !entry.check.ok) td.classList.add("warn");
    tr.append(td);
  }
  tbody.append(tr);
}

function renderMetadata(meta) {
  const entries = [
    ["rust-kernels revision", `${meta.rustKernels.revision}${meta.rustKernels.dirty ? " (dirty)" : ""}`],
    ["competitor", `${meta.competitor.name}@${meta.competitor.version} (${meta.competitor.repository ?? "?"})`],
    ["competitor source", meta.competitor.source],
    ["WASM startup", `${(meta.startup.wasmBytes / 1024).toFixed(0)} KiB · fetch ${fmt(meta.startup.fetchMs, 2)} ms · compile ${fmt(meta.startup.compileMs, 2)} ms · instantiate ${fmt(meta.startup.instantiateMs, 2)} ms`],
    ["competitor startup", `fetch + import ${fmt(meta.competitorStartup.importMs, 2)} ms`],
    ["profile", `${meta.profileName} ${JSON.stringify(meta.profile)}`],
    ["user agent", meta.userAgent],
    ["cross-origin isolated", String(meta.crossOriginIsolated)],
  ];
  metadata.replaceChildren(
    ...entries.map(([term, value]) => {
      const wrap = document.createElement("div");
      const dt = document.createElement("dt");
      const dd = document.createElement("dd");
      dt.textContent = term;
      dd.textContent = value;
      wrap.append(dt, dd);
      return wrap;
    }),
  );
}

/** Counts which engine was faster, given pmndrs time over rust time for each measurement. */
function tally(ratios) {
  const rust = ratios.filter((ratio) => ratio > TIE_FACTOR).length;
  const js = ratios.filter((ratio) => ratio < 1 / TIE_FACTOR).length;
  return { rust, js, tied: ratios.length - rust - js };
}

function renderSummary(rows, { stopped, profileName }) {
  const kernel = tally(rows.filter((entry) => entry.jsOverRust !== null).map((entry) => entry.jsOverRust));
  const copied = rows.filter((entry) => entry.rustEndToEndNsPerItem !== null && entry.jsNsPerItem !== null);
  const endToEnd = tally(copied.map((entry) => entry.jsNsPerItem / entry.rustEndToEndNsPerItem));
  const differing = rows.filter((entry) => !entry.check.ok).length;

  const headline = document.createElement("strong");
  headline.textContent = `In ${rows.length} ${rows.length === 1 ? "measurement" : "measurements"}${stopped ? " before you stopped the run" : ""}, rust-kernels was faster in ${kernel.rust}, pmndrs/math in ${kernel.js}, and ${kernel.tied} were within 10%.`;
  const sentences = [];
  if (copied.length > 0) {
    sentences.push(
      `When the time to copy data in and out of WebAssembly is included (${copied.length} measurements), rust-kernels was faster in ${endToEnd.rust}, pmndrs/math in ${endToEnd.js}, and ${endToEnd.tied} were within 10%.`,
    );
  }
  if (differing > 0) {
    sentences.push(`${differing} ${differing === 1 ? "row is" : "rows are"} marked CHECK: the two outputs did not agree as expected.`);
  }
  summary.replaceChildren(headline, ` ${sentences.join(" ")}`);

  const caveats = [];
  if (wasHidden) {
    caveats.push("This tab was in the background for part of the run. Browsers slow such tabs down, so run it again with the tab visible.");
  }
  caveats.push("This is one run in this browser on this device. Other programs, battery saving and the browser's coarse clock change the numbers, so repeat the run before relying on small differences.");
  if (profileName === "quick") {
    caveats.push("The quick profile takes fewer samples than the full one.");
  }
  caveat.textContent = caveats.join(" ");
}

function clearResults() {
  tbody.replaceChildren();
  sanityList.replaceChildren();
  metadata.replaceChildren();
  rawOutput.textContent = "";
  summary.textContent = "";
  caveat.textContent = "";
  results.hidden = true;
  details.hidden = true;
  emptyNote.hidden = false;
}

async function buildInfo() {
  try {
    const response = await fetch("./build-info.json", { cache: "no-store" });
    if (response.ok) return await response.json();
  } catch {
    // A local copy of site/ without the Pages build step has no build-info.json.
  }
  return { revision: "unknown", dirty: null };
}

function matchingRows(name, filter) {
  const suite = SUITES[name];
  if (!suite) throw new Error(`Unknown suite ${name}.`);
  const matching = suite.scenarios().filter((scenario) => scenario.name.includes(filter)).length;
  return { matching, total: matching + suite.extraRows };
}

export async function runBenchmarks({ suites = Object.keys(SUITES), profileName = "full", filter = "" } = {}) {
  const profile = PROFILES[profileName] ?? PROFILES.full;
  const total = suites.reduce((sum, name) => sum + matchingRows(name, filter).total, 0);
  const competitorBase = (params.get("competitor") ?? DEFAULT_COMPETITOR_BASE).replace(/\/$/, "");
  const [{ exports: wasm, startup }, competitor, info] = await Promise.all([
    instantiateWasm("./pkg/rust_kernels_web_demo.wasm").catch((error) => {
      throw new Error(`The rust-kernels WebAssembly module did not load (${errorMessage(error)}). Check your connection, then reload the page.`);
    }),
    loadCompetitor(competitorBase).catch((error) => {
      throw new Error(`pmndrs/math did not load from ${competitorBase} (${errorMessage(error)}). Check your connection or content blocker, then reload the page.`);
    }),
    buildInfo(),
  ]);
  const meta = {
    rustKernels: info,
    competitor: competitor.identity,
    startup,
    competitorStartup: competitor.startup,
    profileName,
    profile,
    userAgent: navigator.userAgent,
    crossOriginIsolated: globalThis.crossOriginIsolated === true,
    startedAt: new Date().toISOString(),
  };
  renderMetadata(meta);
  progressBar.max = total;
  results.hidden = false;
  emptyNote.hidden = true;

  const rows = [];
  const sanity = [];
  let stopped = false;
  try {
    for (const name of suites) {
      const suite = SUITES[name];
      for (const exportName of suite.exports) {
        if (typeof wasm[exportName] !== "function") {
          throw new Error(`WebAssembly module does not expose ${exportName}; rebuild with scripts/build-pages.sh.`);
        }
      }
      const result = await suite.run({
        wasm,
        competitor: competitor.modules,
        profile,
        filter: filter ? (scenario) => scenario.includes(filter) : null,
        onRow: (entry) => {
          rows.push(entry);
          appendRow(entry);
          progressBar.value = rows.length;
          progressText.textContent = `${rows.length} of ${total} measured · last: ${entry.scenario} ${entry.size}`;
          if (stopRequested && rows.length < total) throw new StoppedByVisitor();
        },
      });
      sanity.push(...result.sanity.map((item) => ({ suite: name, ...item })));
    }
  } catch (error) {
    if (!(error instanceof StoppedByVisitor)) throw error;
    stopped = true;
  }
  for (const item of sanity) {
    const li = document.createElement("li");
    li.textContent = `${item.suite}: ${item.check} — rust ${item.rust ? "yes" : "NO"}, pmndrs ${item.js ? "yes" : "NO"}`;
    sanityList.append(li);
  }
  const output = { meta: { ...meta, finishedAt: new Date().toISOString() }, rows, sanity };
  if (stopped) output.meta.stopped = true;
  rawOutput.textContent = JSON.stringify(output, null, 2);
  renderSummary(rows, { stopped, profileName });
  details.hidden = false;
  return output;
}

/** Runs once with the page showing progress; the controls stay locked until it ends. */
async function runWithProgress(options) {
  const noteHidden = () => {
    wasHidden ||= document.hidden;
  };
  stopRequested = false;
  wasHidden = document.hidden;
  document.addEventListener("visibilitychange", noteHidden);
  inputs.disabled = true;
  runButton.disabled = true;
  stopButton.hidden = false;
  if (document.activeElement === document.body || document.activeElement === runButton) stopButton.focus({ preventScroll: true });
  progress.hidden = false;
  progressBar.removeAttribute("value");
  progressText.textContent = "Loading both libraries…";
  clearResults();
  setStatus("loading", "Measuring. Keep this tab visible; the page may respond slowly until the run ends.");
  try {
    const result = await runBenchmarks(options);
    const seconds = Math.max(1, Math.round((Date.parse(result.meta.finishedAt) - Date.parse(result.meta.startedAt)) / 1000));
    setStatus("ready", `${result.meta.stopped ? "Stopped" : "Finished"} after ${seconds} s. The results are below.`);
    return result;
  } catch (error) {
    if (tbody.childElementCount === 0) clearResults();
    setStatus("error", errorMessage(error));
    throw error;
  } finally {
    document.removeEventListener("visibilitychange", noteHidden);
    const hadFocus = document.activeElement === stopButton;
    progress.hidden = true;
    inputs.disabled = false;
    runButton.disabled = false;
    stopButton.hidden = true;
    if (hadFocus) runButton.focus({ preventScroll: true });
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (runButton.disabled) return;
  const suites = [...document.querySelectorAll("[data-suite]:checked")].map((input) => input.value);
  const filter = filterInput.value.trim().toLowerCase();
  if (suites.length === 0) {
    setStatus("error", "No suite is selected. Tick noise, collision & shapes, or both, then press Run.");
    return;
  }
  if (suites.every((name) => matchingRows(name, filter).matching === 0)) {
    setStatus("error", `No scenario in the selected suites contains “${filter}”. Clear the filter or pick a name from its list.`);
    return;
  }
  runWithProgress({ suites, profileName: profileSelect.value, filter }).catch((error) => console.error(error));
});

stopButton.addEventListener("click", () => {
  stopRequested = true;
  progressText.textContent = "Stopping after the current measurement…";
});

const scenarioNames = new Set(Object.values(SUITES).flatMap((suite) => suite.scenarios().map((scenario) => scenario.name)));
document.querySelector("#bench-scenarios").replaceChildren(
  ...[...scenarioNames].map((name) => {
    const option = document.createElement("option");
    option.value = name;
    return option;
  }),
);

if (params.has("profile")) profileSelect.value = params.get("profile");
if (params.has("filter")) filterInput.value = params.get("filter");
if (params.has("suites")) {
  const wanted = new Set(params.get("suites").split(","));
  for (const input of document.querySelectorAll("[data-suite]")) input.checked = wanted.has(input.value);
}

if (params.get("autorun") === "1") {
  const suites = (params.get("suites") ?? Object.keys(SUITES).join(",")).split(",");
  runWithProgress({ suites, profileName: params.get("profile") ?? "full", filter: params.get("filter") ?? "" })
    .then((result) => {
      window.__benchResult = result;
    })
    .catch((error) => {
      window.__benchResult = { error: error instanceof Error ? `${error.message}\n${error.stack}` : String(error) };
    });
} else {
  runButton.disabled = false;
  setStatus("ready", "Choose suites and press Run. Nothing runs until you ask.");
}
