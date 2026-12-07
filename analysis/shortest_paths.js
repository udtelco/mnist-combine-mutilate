const fs = require("node:fs");
const assert = require("node:assert/strict");

function analyze(labels, correct, edges) {
  const n = labels.length;
  const adjacent = Array.from({length: n}, () => []);
  for (const [a, b] of edges) {
    adjacent[a].push(b);
    adjacent[b].push(a);
  }
  const queue = new Int32Array(n);
  const hops = new Int32Array(n);
  const allPaths = new Float64Array(n);
  const digitOnlyPaths = new Float64Array(n);
  const dependency = new Float64Array(n);
  const selectedDependency = new Float64Array(n);
  const betweenness = new Float64Array(n);
  const selectedBetweenness = new Float64Array(n);
  const closeness = new Float64Array(n);
  const cross = {pairs: 0, visits: 0, forced: 0};
  const confidentEndpoints = {pairs: 0, visits: 0, forced: 0};
  const same = {pairs: 0, visits: 0, forced: 0};
  let largestCount = 0;

  for (let source = 0; source < n; source++) {
    hops.fill(-1);
    allPaths.fill(0);
    digitOnlyPaths.fill(0);
    dependency.fill(0);
    selectedDependency.fill(0);
    queue[0] = source;
    hops[source] = 0;
    allPaths[source] = 1;
    digitOnlyPaths[source] = labels[source] < 10 ? 1 : 0;
    let end = 1;
    let hopSum = 0;
    for (let i = 0; i < end; i++) {
      const v = queue[i];
      const next = hops[v] + 1;
      for (const w of adjacent[v]) {
        if (hops[w] === -1) {
          hops[w] = next;
          hopSum += next;
          queue[end++] = w;
        }
        if (hops[w] === next) {
          allPaths[w] += allPaths[v];
          if (labels[w] < 10) digitOnlyPaths[w] += digitOnlyPaths[v];
        }
      }
    }
    assert.equal(end, n, "The analysis expects a connected input graph");
    closeness[source] = (n - 1) / hopSum;

    const startIsDigit = labels[source] < 10;
    for (let i = end - 1; i > 0; i--) {
      const dest = queue[i];
      const oppositeClass = startIsDigit && labels[dest] < 10 && labels[source] !== labels[dest];
      const factor = (1 + dependency[dest]) / allPaths[dest];
      const selected = (Number(oppositeClass) + selectedDependency[dest]) / allPaths[dest];
      for (const predecessor of adjacent[dest]) {
        if (hops[predecessor] + 1 === hops[dest]) {
          dependency[predecessor] += allPaths[predecessor] * factor;
          selectedDependency[predecessor] += allPaths[predecessor] * selected;
        }
      }
      betweenness[dest] += dependency[dest];
      selectedBetweenness[dest] += selectedDependency[dest];
      largestCount = Math.max(largestCount, allPaths[dest]);

      if (!startIsDigit || labels[dest] === 10 || dest < source) continue;
      const ratio = 1 - digitOnlyPaths[dest] / allPaths[dest];
      const forced = Number(digitOnlyPaths[dest] === 0);
      const group = oppositeClass ? cross : same;
      group.pairs++;
      group.visits += ratio;
      group.forced += forced;
      if (oppositeClass && correct[source] && correct[dest]) {
        confidentEndpoints.pairs++;
        confidentEndpoints.visits += ratio;
        confidentEndpoints.forced += forced;
      }
    }
  }
  assert.ok(largestCount <= Number.MAX_SAFE_INTEGER);
  const split = (metric, denominator = 1) => {
    const groups = [[], []];
    for (let i = 0; i < n; i++) groups[Number(labels[i] !== 10)].push(metric[i] / denominator);
    return groups.map(values => values.reduce((sum, v) => sum + v, 0) / values.length);
  };
  const rate = total => ({
    pairs: total.pairs,
    visitShare: total.visits / total.pairs,
    forcedShare: total.forced / total.pairs,
  });
  const normalizer = (n - 1) * (n - 2);
  return {
    edges: edges.length,
    degree: split(adjacent.map(v => v.length)),
    closeness: split(closeness),
    betweenness: split(betweenness, normalizer),
    crossDigitBetweenness: split(selectedBetweenness, 2 * cross.pairs),
    crossDigitPath: rate(cross),
    crossDigitCorrectEndpoints: rate(confidentEndpoints),
    sameDigitPath: rate(same),
    largestCount,
  };
}

const diamond = analyze([0, 10, 10, 1], [1, 1, 1, 1], [[0,1], [1,3], [0,2], [2,3]]);
assert.deepEqual(diamond.crossDigitPath, {pairs: 1, visitShare: 1, forcedShare: 1});
const withAlternative = analyze([0, 10, 0, 1], [1, 1, 1, 1], [[0,1], [1,3], [0,2], [2,3]]);
assert.deepEqual(withAlternative.crossDigitPath, {pairs: 2, visitShare: 0.25, forcedShare: 0});

const {labels, correct, graphs} = JSON.parse(fs.readFileSync(process.argv[2], "utf-8"));
const findings = {};
for (const [name, edges] of Object.entries(graphs)) {
  findings[name] = analyze(labels, correct, edges);
  assert.equal(findings[name].crossDigitPath.pairs, 1800000);
  process.stdout.write(name + " " + JSON.stringify(findings[name]) + "\n");
}
fs.writeFileSync(process.argv[3], JSON.stringify(findings, null, 2), "utf-8");
