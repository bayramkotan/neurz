import { test } from "node:test";
import assert from "node:assert/strict";
import { CNN_CLASSES, run, version } from "./index.js";

test("version comes from package.json", () => {
  assert.match(version, /^\d+\.\d+\.\d+$/);
});

for (const m of ["rnn", "lstm", "gru"]) {
  test(`${m}: trained weights predict every next letter`, () => {
    const r = run(m);
    assert.deepEqual(r.guesses, r.targets);
    assert.ok(r.loss < 0.5);
  });
}

for (const s of CNN_CLASSES) {
  test(`cnn classifies ${s}`, () => {
    const r = run("cnn", { sample: s });
    assert.equal(r.guess, r.target);
    assert.equal(r.steps.filter((x) => x.phase === "cnn_conv").length, 36);
  });
}
