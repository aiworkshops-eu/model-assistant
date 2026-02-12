/**
 * Lightweight TF-IDF engine for computing use-case to benchmark similarity.
 * No dependencies.
 */

const STOPWORDS = new Set(
  "a an the and or but in on at to for of is it by as with from that this " +
  "are was were be been being have has had do does did will would shall should " +
  "may might can could not no nor so if then than too very just about above " +
  "after again all also am any because before between both but each few more " +
  "most other over own same she he him his her its our they them their what " +
  "which who whom how when where why how much many such through during up down " +
  "out off into under these those".split(" ")
);

const SUFFIX_RULES = [
  ["ically", "ic"],
  ["iness", "i"],
  ["ness", ""],
  ["ment", ""],
  ["able", ""],
  ["ible", ""],
  ["ical", "ic"],
  ["ful", ""],
  ["ous", ""],
  ["ive", ""],
  ["ting", "t"],
  ["ing", ""],
  ["ies", "i"],
  ["ity", ""],
  ["ion", ""],
  ["ism", ""],
  ["ist", ""],
  ["ed", ""],
  ["ly", ""],
  ["er", ""],
  ["es", ""],
  ["al", ""],
  ["s", ""],
];

/**
 * Simple suffix-stripping stemmer matching the Python implementation.
 * @param {string} word
 * @returns {string}
 */
function stem(word) {
  if (word.length <= 3) return word;
  for (const [suffix, replacement] of SUFFIX_RULES) {
    if (word.endsWith(suffix) && (word.length - suffix.length + replacement.length) >= 3) {
      word = word.slice(0, -suffix.length) + replacement;
      break;
    }
  }
  if (word.endsWith("e") && word.length > 3) {
    word = word.slice(0, -1);
  }
  return word;
}

/**
 * Tokenize text: lowercase, split on non-alphanumeric, remove stopwords, stem.
 * @param {string} text
 * @returns {string[]}
 */
function tokenize(text) {
  return text
    .toLowerCase()
    .match(/[a-z0-9]+/g)
    ?.filter(t => !STOPWORDS.has(t) && t.length > 1)
    .map(stem) || [];
}

/**
 * Compute cosine similarity between two sparse vectors (plain objects).
 * @param {Object<string, number>} vecA
 * @param {Object<string, number>} vecB
 * @returns {number}
 */
function cosineSimilarity(vecA, vecB) {
  let dot = 0;
  let magA = 0;
  let magB = 0;
  for (const term in vecA) {
    magA += vecA[term] * vecA[term];
    if (term in vecB) {
      dot += vecA[term] * vecB[term];
    }
  }
  for (const term in vecB) {
    magB += vecB[term] * vecB[term];
  }
  if (magA === 0 || magB === 0) return 0;
  return dot / (Math.sqrt(magA) * Math.sqrt(magB));
}

/**
 * Compute benchmark weights for a custom query using pre-built IDF and benchmark vectors.
 * @param {string} queryText
 * @param {Object<string, number>} idf - term → IDF value
 * @param {Object<string, Object<string, number>>} benchmarkVectors - benchmark_id → {term: tfidf}
 * @returns {Object<string, number>} benchmark_id → similarity score
 */
function computeQueryWeights(queryText, idf, benchmarkVectors) {
  const tokens = tokenize(queryText);
  if (tokens.length === 0) return {};

  // Build TF
  const counts = {};
  for (const t of tokens) {
    counts[t] = (counts[t] || 0) + 1;
  }

  // Build TF-IDF vector using shared IDF
  const queryVec = {};
  for (const term in counts) {
    if (term in idf) {
      queryVec[term] = (counts[term] / tokens.length) * idf[term];
    }
  }

  // Compute similarity to each benchmark
  const weights = {};
  for (const bid in benchmarkVectors) {
    const sim = cosineSimilarity(queryVec, benchmarkVectors[bid]);
    if (sim > 0) {
      weights[bid] = sim;
    }
  }
  return weights;
}

export { tokenize, cosineSimilarity, computeQueryWeights };
