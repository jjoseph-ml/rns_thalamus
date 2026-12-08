// Run: node web_v2/tests/daily_plv_moving_average_check.cjs
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const context = vm.createContext({
  document: { addEventListener() {}, getElementById: () => null, querySelectorAll: () => [] },
});
vm.runInContext(
  fs.readFileSync(path.join(__dirname, "../static/js/components/net_reorg_daily_plv.js"), "utf8"),
  context
);
const movingAverage = vm.runInContext("movingAverage", context);

const close = (actual, expected) =>
  actual.forEach((value, i) => {
    assert.equal(value === null, expected[i] === null, `index ${i} null mismatch`);
    if (value !== null) assert.ok(Math.abs(value - expected[i]) < 1e-9, `index ${i}: ${value}`);
  });

// constant series stays constant, including gap-filled days
close(movingAverage([5, null, 5, null, 5], 7), [5, 5, 5, 5, 5]);

// a single observation fills exactly its window (span 4 -> half 2) and nothing beyond
assert.deepEqual(
  movingAverage([null, null, 8, null, null, null, null], 4),
  [8, 8, 8, 8, 8, null, null]
);

// nearer observations dominate: at i=0, 0 (distance 0) outweighs 10 (distance 2)
const w = Math.exp(-2); // span 6 -> tau 1
close(movingAverage([0, null, 10], 6), [(10 * w) / (1 + w), 5, 10 / (1 + w)]);

// all-null window stays null; empty input
assert.deepEqual(movingAverage([null, null, null]), [null, null, null]);
assert.deepEqual(movingAverage([]), []);

// undefined counts as missing
close(movingAverage([4, undefined, 4], 3), [4, 4, 4]);

console.log("daily_plv_moving_average_check: ok");
