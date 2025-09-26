import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";

const ROOT = process.cwd();
const readJsonl = (p) => fs.readFileSync(p, "utf8").trim().split(/\r?\n/).filter(Boolean).map(JSON.parse);
const nowIso = () => new Date().toISOString();

// --- Load inputs
const chunks = readJsonl(path.join(ROOT, "docs", "chunks.jsonl"));
const dataset = readJsonl(path.join(ROOT, "evals", "dataset.jsonl"));
const labelsArr = readJsonl(path.join(ROOT, "evals", "labels.jsonl"));
const retrievalCfg = JSON.parse(fs.readFileSync(path.join(ROOT, "config", "retrieval.json"), "utf8"));
const budgets = JSON.parse(fs.readFileSync(path.join(ROOT, "config", "budgets.json"), "utf8"));
const baseline = JSON.parse(fs.readFileSync(path.join(ROOT, "evals", "baseline.json"), "utf8"));

const labels = new Map(labelsArr.map(x => [x.query_id, new Set(x.relevant_top5)]));

const DOC_BY_ID = new Map(chunks.map(d => [d.id, d]));

// --- Simple analyzer
const STOP = new Set(retrievalCfg.retrieve.stopwords || []);
const tokenize = (s) => s.toLowerCase().replace(/[^a-z0-9]+/g, " ").split(" ").filter(t => t && !STOP.has(t));

// --- Build BM25 index over the *candidate pool per query* (cheap & clean for toy eval)
function rankBM25(query, candidateIds, k=20) {
  const docs = candidateIds.map(id => DOC_BY_ID.get(id)).filter(Boolean);
  const N = docs.length;
  const k1 = 1.5, b = 0.75;

  // term frequency and doc length
  const tf = new Map(); // docId -> Map(term -> freq)
  const dl = new Map(); // docId -> length
  const df = new Map(); // term -> doc freq

  for (const d of docs) {
    const terms = tokenize(`${d.title} ${d.text}`);
    dl.set(d.id, terms.length);
    const m = new Map();
    for (const t of terms) m.set(t, (m.get(t) || 0) + 1);
    tf.set(d.id, m);
    for (const t of new Set(terms)) df.set(t, (df.get(t) || 0) + 1);
  }
  const avgdl = [...dl.values()].reduce((a,b)=>a+b,0) / Math.max(1, dl.size);
  const qterms = tokenize(query);
  const uniqQ = [...new Set(qterms)];

  const scores = new Map();
  for (const d of docs) {
    let score = 0;
    const m = tf.get(d.id);
    const dlen = dl.get(d.id);
    for (const t of uniqQ) {
      const ni = df.get(t) || 0;
      if (ni === 0) continue;
      const idf = Math.log(1 + (N - ni + 0.5)/(ni + 0.5));
      const f = m.get(t) || 0;
      const denom = f + k1 * (1 - b + b * (dlen / avgdl));
      score += idf * ((f * (k1 + 1)) / (denom || 1));
    }
    scores.set(d.id, score);
  }
  const ranked = candidateIds
    .map(id => ({ id, score: scores.get(id) ?? -Infinity }))
    .sort((a,b) => b.score - a.score)
    .slice(0, k);
  return ranked;
}

// --- Cost model (no LLM here)
const estimateCostUSD = (/*ranked*/) => 0;

// --- Run eval
const timings = [];
let totalCost = 0;
let sumPrec5 = 0;

for (const item of dataset) {
  const start = performance.now();
  const candidates = rankBM25(item.query, item.candidate_doc_ids, retrievalCfg.retrieve.k || 20);
  const top5 = candidates.slice(0,5).map(x => x.id);

  const gold = labels.get(item.query_id) || new Set();
  const rel = top5.filter(id => gold.has(id)).length;
  sumPrec5 += rel / 5;

  totalCost += estimateCostUSD(candidates);

  const end = performance.now();
  timings.push(end - start);
}

// --- Aggregate metrics
timings.sort((a,b)=>a-b);
const p = (arr, q) => {
  if (arr.length === 0) return 0;
  const idx = Math.floor((q/100) * (arr.length - 1));
  return arr[idx];
};
const meanPAt5 = sumPrec5 / dataset.length;
const p50 = p(timings, 50);
const p95 = p(timings, 95);
const usd = totalCost / dataset.length;

// --- Compare to baseline and budgets
const drop = (baseline.metrics?.p_at_5 ?? 0) - meanPAt5;
const pass = (p95 <= (budgets.p95_ms_max ?? 1e9))
          && (usd <= (budgets.usd_per_query_max ?? 1e9))
          && (drop <= (budgets.p_at_5_drop_max ?? 0));

const run = {
  run_id: `${nowIso()}#bm25@k=${retrievalCfg.retrieve.k}`,
  ts: nowIso(),
  dataset_version: "v0.1",
  seed: 42,
  pipeline: retrievalCfg,
  metrics: { p_at_5: round(meanPAt5), p50_ms: Math.round(p50), p95_ms: Math.round(p95), usd_per_query: Number(usd.toFixed(4)) },
  budgets,
  delta_vs: "baseline/v0.1",
  pass,
  notes: pass ? "ok" : `FAIL: p95>${budgets.p95_ms_max} or P@5 drop>${budgets.p_at_5_drop_max}`
};

function round(x){ return Math.round(x*100)/100; }

// --- Append to results.json
const resultsPath = path.join(ROOT, "evals", "results.json");
const existing = fs.existsSync(resultsPath) ? JSON.parse(fs.readFileSync(resultsPath, "utf8") || "[]") : [];
existing.push(run);
fs.writeFileSync(resultsPath, JSON.stringify(existing, null, 2));

// --- Emit summary + exit code
console.log("P@5:", run.metrics.p_at_5, "p50(ms):", run.metrics.p50_ms, "p95(ms):", run.metrics.p95_ms, "cost($):", run.metrics.usd_per_query);
if (!pass) {
  console.error("CI gate failed:", run.notes);
  process.exit(1);
}
