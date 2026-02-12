import { computeQueryWeights } from "./tfidf.js";

let models = [];
let benchmarks = {};
let useCases = {};
let precomputed = {};

const EXCLUDED_BENCHMARKS = new Set(["arena_votes"]);

async function loadData() {
  const [modelsRes, benchmarksRes, useCasesRes, precomputedRes] =
    await Promise.all([
      fetch("data/models.json"),
      fetch("data/benchmarks.json"),
      fetch("data/use_cases.json"),
      fetch("data/precomputed.json"),
    ]);
  models = await modelsRes.json();
  benchmarks = await benchmarksRes.json();
  useCases = await useCasesRes.json();
  precomputed = await precomputedRes.json();
}

/**
 * Normalize benchmark values across all models using min-max scaling to 0-100.
 * @returns {Object<string, {min: number, max: number}>}
 */
function computeBenchmarkRanges() {
  const ranges = {};
  for (const model of models) {
    for (const [key, value] of Object.entries(model.benchmarks)) {
      if (EXCLUDED_BENCHMARKS.has(key)) continue;
      if (!(key in ranges)) {
        ranges[key] = { min: value, max: value };
      } else {
        ranges[key].min = Math.min(ranges[key].min, value);
        ranges[key].max = Math.max(ranges[key].max, value);
      }
    }
  }
  return ranges;
}

/**
 * Normalize a raw benchmark value to 0-100.
 */
function normalize(value, min, max) {
  if (max === min) return 50;
  return ((value - min) / (max - min)) * 100;
}

/**
 * Rank models by weighted benchmark scores.
 * @param {Object<string, number>} weights - benchmark_id → weight
 * @returns {Array<{model: Object, score: number, breakdown: Array}>}
 */
function rankModels(weights) {
  const ranges = computeBenchmarkRanges();
  const results = [];

  for (const model of models) {
    let weightedSum = 0;
    let totalWeight = 0;
    const breakdown = [];

    for (const [bid, weight] of Object.entries(weights)) {
      if (EXCLUDED_BENCHMARKS.has(bid)) continue;
      if (!(bid in model.benchmarks)) continue;
      if (!(bid in ranges)) continue;

      const raw = model.benchmarks[bid];
      const { min, max } = ranges[bid];
      const norm = normalize(raw, min, max);

      weightedSum += weight * norm;
      totalWeight += weight;
      breakdown.push({ bid, weight, raw, norm });
    }

    if (totalWeight === 0) continue;

    const score = weightedSum / totalWeight;
    breakdown.sort((a, b) => b.weight * b.norm - a.weight * a.norm);
    results.push({ model, score, breakdown });
  }

  results.sort((a, b) => b.score - a.score);
  return results;
}

/**
 * Get weights for a query: use precomputed for known use cases, otherwise compute.
 */
function getWeights(queryText) {
  // Check if it matches a predefined use case title
  for (const title of Object.keys(useCases)) {
    if (queryText.trim() === useCases[title]) {
      return precomputed.weights[title] || {};
    }
  }
  // Custom query: compute via TF-IDF
  return computeQueryWeights(
    queryText,
    precomputed.idf,
    precomputed.benchmark_vectors
  );
}

function formatModelName(id) {
  const parts = id.split("/");
  return parts.length > 1 ? parts[1] : id;
}

function formatParams(b) {
  if (b == null) return "?";
  return b >= 1 ? `${b}B` : `${(b * 1000).toFixed(0)}M`;
}

function getBenchmarkName(bid) {
  const desc = benchmarks[bid] || bid;
  // Extract just the first sentence/name part before the period
  const dot = desc.indexOf(".");
  return dot > 0 ? desc.substring(0, dot) : desc;
}

function renderResults(results) {
  const container = document.getElementById("results");

  if (results.length === 0) {
    container.innerHTML =
      '<p class="no-results">No models matched the given criteria.</p>';
    return;
  }

  const topScore = results[0].score;

  container.innerHTML = results
    .map((r, i) => {
      const barWidth = topScore > 0 ? (r.score / topScore) * 100 : 0;
      const breakdownHtml = r.breakdown
        .map(
          (b) =>
            `<tr>
          <td class="bench-name" title="${benchmarks[b.bid] || b.bid}">${getBenchmarkName(b.bid)}</td>
          <td class="bench-weight">${b.weight.toFixed(3)}</td>
          <td class="bench-raw">${b.raw}</td>
          <td class="bench-norm">${b.norm.toFixed(1)}</td>
          <td class="bench-contrib">${(b.weight * b.norm).toFixed(1)}</td>
        </tr>`
        )
        .join("");

      return `
      <div class="model-card">
        <div class="model-header" onclick="this.parentElement.classList.toggle('expanded')">
          <span class="rank">#${i + 1}</span>
          <div class="model-info">
            <span class="model-name">${formatModelName(r.model.id)}</span>
            <span class="model-meta">${formatParams(r.model.parameters_b)} params${r.model.is_moe ? " (MoE)" : ""}${r.model.context_length ? " | " + (r.model.context_length / 1024).toFixed(0) + "K ctx" : ""}</span>
          </div>
          <div class="score-area">
            <div class="score-bar-bg"><div class="score-bar" style="width:${barWidth}%"></div></div>
            <span class="score-value">${r.score.toFixed(1)}</span>
          </div>
        </div>
        <div class="breakdown">
          <table>
            <thead><tr><th>Benchmark</th><th>Weight</th><th>Raw</th><th>Norm</th><th>Contrib</th></tr></thead>
            <tbody>${breakdownHtml}</tbody>
          </table>
        </div>
      </div>`;
    })
    .join("");
}

function renderUseCaseChips() {
  const container = document.getElementById("use-case-chips");
  const input = document.getElementById("query-input");

  for (const [title, description] of Object.entries(useCases)) {
    const chip = document.createElement("button");
    chip.className = "chip";
    chip.textContent = title;
    chip.title = description;
    chip.addEventListener("click", () => {
      input.value = description;
      document
        .querySelectorAll(".chip")
        .forEach((c) => c.classList.remove("active"));
      chip.classList.add("active");
      handleSubmit();
    });
    container.appendChild(chip);
  }
}

function handleSubmit() {
  const input = document.getElementById("query-input");
  const query = input.value.trim();
  if (!query) return;

  const weights = getWeights(query);
  const results = rankModels(weights);
  renderResults(results);
}

async function init() {
  await loadData();
  renderUseCaseChips();

  document.getElementById("submit-btn").addEventListener("click", handleSubmit);
  document.getElementById("query-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  });
}

init();
