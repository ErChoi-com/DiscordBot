// Unit tests for shared/derivation.js, run by Node's own runner:
//   node --test "tests/js/*.test.mjs"
// The module attaches to `self.AF` in the browser; here `self` is the global.
import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";

globalThis.self = globalThis;
createRequire(import.meta.url)("../../shared/derivation.js");
const D = globalThis.AF.derive;

const opts = (...texts) => texts.map((text) => ({ value: text, text }));

test("normalize keeps letters and digits, lowercased, single-spaced", () => {
  assert.equal(D.normalize("  Bachelor's   Degree (B.Sc.) "), "bachelor s degree b sc");
  assert.equal(D.normalize(null), "");
});

test("tokens drop stopwords and fold every degree spelling together", () => {
  assert.deepEqual(D.tokens("Bachelor of Engineering"), ["bachelors", "engineering"]);
  assert.deepEqual(D.tokens("BSc"), D.tokens("Bachelors"));
  assert.deepEqual(D.tokens("MBA"), ["masters"]);
  assert.deepEqual(D.tokens("PhD"), ["phd"]);
});

test("a decline answer is recognised whatever its wording", () => {
  for (const t of ["I decline to self-identify", "Prefer not to say", "I don't wish to answer"]) {
    assert.ok(D.isDeclineText(t), t);
  }
  assert.ok(!D.isDeclineText("Yes"));
});

test("an exact option beats a longer one that contains it", () => {
  const got = D.fuzzyMatchOption(opts("United States Minor Outlying Islands", "United States", "Canada"), "United States");
  assert.equal(got.text, "United States");
});

test("a value below the threshold, or tied, is left blank", () => {
  assert.equal(D.fuzzyMatchOption(opts("Apple", "Banana"), "Cherry"), null);
  assert.equal(D.fuzzyMatchOption(opts("Toronto North", "Toronto South"), "Toronto"), null);
  assert.equal(D.fuzzyMatchOption(opts("Yes"), ""), null);
});

test("a number picks the bucket it falls in, and nothing when none fits", () => {
  const buckets = opts("Less than 1 year", "1-2 years", "3 to 5 years", "6+ years");
  assert.equal(D.fuzzyMatchOption(buckets, "0").text, "Less than 1 year");
  assert.equal(D.fuzzyMatchOption(buckets, "2").text, "1-2 years");
  assert.equal(D.fuzzyMatchOption(buckets, "5").text, "3 to 5 years");
  assert.equal(D.fuzzyMatchOption(buckets, "6").text, "6+ years");
  assert.equal(D.fuzzyMatchOption(opts("1-2 years"), "9"), null);
});

test("a decline value only ever picks a decline option", () => {
  const eeo = opts("Male", "Female", "I decline to self-identify");
  assert.equal(D.fuzzyMatchOption(eeo, "Prefer not to say").text, "I decline to self-identify");
  assert.equal(D.fuzzyMatchOption(opts("Male", "Female"), "Prefer not to say"), null);
});

test("parseDateLoose reads each format to the first of its month", () => {
  const ymd = (d) => [d.getFullYear(), d.getMonth() + 1, d.getDate()];
  assert.deepEqual(ymd(D.parseDateLoose("2024-05")), [2024, 5, 1]);
  assert.deepEqual(ymd(D.parseDateLoose("05/2024")), [2024, 5, 1]);
  assert.deepEqual(ymd(D.parseDateLoose("Sept. 2023")), [2023, 9, 1]);
  assert.deepEqual(ymd(D.parseDateLoose("2021")), [2021, 1, 1]);
  assert.ok(Math.abs(D.parseDateLoose("Present") - Date.now()) < 5000);
  assert.equal(D.parseDateLoose("soon"), null);
  assert.equal(D.parseDateLoose(""), null);
});
