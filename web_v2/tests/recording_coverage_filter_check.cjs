// Run: node web_v2/tests/recording_coverage_filter_check.cjs
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const context = vm.createContext({
  document: { addEventListener() {}, getElementById: () => null, querySelectorAll: () => [] },
});
vm.runInContext(
  fs.readFileSync(path.join(__dirname, "../static/js/components/recording_coverage.js"), "utf8"),
  context
);
const filterPatients = vm.runInContext("filterPatients", context);

const patient = (id, covered) => ({
  patient_id: id,
  implant_date: "2020-01-01",
  last_day: 600,
  covered: covered.map((day) => ({ start: day, end: day })),
  gaps: [],
});
const ids = (rows) => rows.map((row) => row.patient_id);

// 6 mo target = day 182, window 92..272
assert.deepEqual(ids(filterPatients([patient("in92", [92])], { horizons: [6] })), ["in92"]);
assert.deepEqual(ids(filterPatients([patient("out91", [91])], { horizons: [6] })), []);
assert.deepEqual(ids(filterPatients([patient("in272", [272])], { horizons: [6] })), ["in272"]);
assert.deepEqual(ids(filterPatients([patient("out273", [273])], { horizons: [6] })), []);

// 12 mo target = day 366 (leap year), window 276..456
assert.deepEqual(ids(filterPatients([patient("in276", [276])], { horizons: [12] })), ["in276"]);
assert.deepEqual(ids(filterPatients([patient("out275", [275])], { horizons: [12] })), []);

// first 90 days: clip on day 90 counts, day 91 does not
assert.deepEqual(ids(filterPatients([patient("in90", [90])], { first90: true })), ["in90"]);
assert.deepEqual(ids(filterPatients([patient("out91", [91])], { first90: true })), []);

// AND across checked criteria
const both = [patient("6and12", [182, 366]), patient("6only", [182])];
assert.deepEqual(ids(filterPatients(both, { horizons: [6, 12] })), ["6and12"]);

// no criteria returns everything; empty input returns empty
assert.deepEqual(ids(filterPatients(both, { horizons: [], first90: false })), ["6and12", "6only"]);
assert.deepEqual(filterPatients([], { horizons: [6], first90: true }), []);

console.log("recording_coverage_filter_check: ok");
