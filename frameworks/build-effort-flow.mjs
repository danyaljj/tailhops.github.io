// Precompute the small illustration so readers needn't load every explorer record.
import { readFileSync, writeFileSync } from "node:fs";

const decline = /^(?:i(?:'m| am) (?:unable|not able) to\b|i cannot\b|i (?:don't|do not) know\b|unknown\.?$)/i;
function classify([text, correct]) {
  if (correct) return "correct";
  if (text === null) return "unfinished";
  return decline.test(text) ? "declined" : "incorrect";
}

const groups = {};
for (let hops = 2; hops <= 12; hops++) {
  const file = new URL(`../data/q${hops}.json`, import.meta.url);
  for (const {id, d, q, a, r} of JSON.parse(readFileSync(file, "utf8"))) {
    const {medium, xhigh} = r.qwen;
    if (classify(medium) !== "declined") continue;
    const group = groups[d] ??= {incorrect: [], unfinished: [], declined: [], correct: []};
    group[classify(xhigh)].push({id, question:q, reference:a[0], before:medium[0], after:xhigh[0]});
  }
}

// Prefer short examples with complete excerpts, keeping all matches in the counts.
function lengthScore(row) {
  return row.question.length + (row.after ?? "None").length * .4 + (row.before.endsWith("…") ? 14 : 0);
}
for (const group of Object.values(groups)) {
  for (const [key, rows] of Object.entries(group)) {
    rows.sort((a, b) => lengthScore(a) - lengthScore(b));
    group[key] = {count:rows.length, examples:rows.slice(0,4)};
  }
}
writeFileSync(new URL("effort-flow.json", import.meta.url), JSON.stringify(groups, null, 2) + "\n");
