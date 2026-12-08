// Run: node web_v2/tests/paper_viz_fig3_check.cjs
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const elements = Object.fromEntries(
  ["horizon", "scatter", "coefs", "r2", "summary", "notes"].map((name) => [
    "fig3-" + name,
    { value: "12", textContent: "", replaceChildren() {} },
  ])
);
const plots = [];
const requests = [];
const context = vm.createContext({
  document: {
    addEventListener() {},
    getElementById: (id) => elements[id] || null,
  },
  Plotly: {
    newPlot: (el, traces, layout) => plots.push({ el, traces, layout }),
    purge: (el) => assert.ok(el),
  },
  fetch: (url) => new Promise((resolve) => requests.push({ url, resolve })),
});
vm.runInContext(
  fs.readFileSync(path.join(__dirname, "../static/js/components/paper_viz.js"), "utf8"),
  context
);
const settle = () => new Promise((resolve) => setImmediate(resolve));
const response = (horizon) => ({
  ok: true,
  json: async () => ({ horizon_months: horizon, analysis_designation: "secondary descriptive" }),
});

(async () => {
  elements["fig3-horizon"].value = "6";
  context.loadFig3();
  assert.match(requests[0].url, /horizon_months=6$/);
  requests.shift().resolve(response(6));
  await settle();
  assert.equal(plots.length, 3);
  assert.equal(plots[2].layout.xaxis.range[1], 6);
  assert.equal(plots[0].layout.xaxis.range[1], 105);

  // An earlier selection must not overwrite a newer one.
  plots.length = 0;
  context.loadFig3();
  elements["fig3-horizon"].value = "18";
  requests.shift().resolve(response(6));
  await settle();
  assert.equal(plots.length, 0);
  context.loadFig3();
  requests.shift().resolve(response(18));
  await settle();
  assert.equal(plots[2].layout.xaxis.range[1], 18);

  // Error messages survive missing optional plot containers.
  delete elements["fig3-coefs"];
  delete elements["fig3-r2"];
  context.loadFig3();
  requests.shift().resolve({ ok: false, json: async () => ({ detail: "Rerun Step 8" }) });
  await settle();
  assert.equal(elements["fig3-summary"].textContent, "Rerun Step 8");
  assert.equal(elements["fig3-notes"].textContent, "");
  console.log("Fig 3 JavaScript checks passed");
})().catch((err) => { console.error(err); process.exitCode = 1; });
