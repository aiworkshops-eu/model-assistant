"""Generate app/data/ files from data/ for the model recommender web app."""

import json
import math
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
APP_DATA_DIR = PROJECT_ROOT / "app" / "data"

STOPWORDS = frozenset(
    "a an the and or but in on at to for of is it by as with from that this "
    "are was were be been being have has had do does did will would shall should "
    "may might can could not no nor so if then than too very just about above "
    "after again all also am any because before between both but each few more "
    "most other over own same she he him his her its our they them their what "
    "which who whom how when where why how much many such through during up down "
    "out off into under these those".split()
)


SUFFIX_RULES = [
    ("ically", "ic"),
    ("iness", "i"),
    ("ness", ""),
    ("ment", ""),
    ("able", ""),
    ("ible", ""),
    ("ical", "ic"),
    ("ful", ""),
    ("ous", ""),
    ("ive", ""),
    ("ting", "t"),
    ("ing", ""),
    ("ies", "i"),
    ("ity", ""),
    ("ion", ""),
    ("ism", ""),
    ("ist", ""),
    ("ed", ""),
    ("ly", ""),
    ("er", ""),
    ("es", ""),
    ("al", ""),
    ("s", ""),
]


def stem(word: str) -> str:
    """Simple suffix-stripping stemmer for better token matching."""
    if len(word) <= 3:
        return word
    for suffix, replacement in SUFFIX_RULES:
        if word.endswith(suffix) and (len(word) - len(suffix) + len(replacement)) >= 3:
            word = word[: -len(suffix)] + replacement
            break
    # Strip trailing 'e' to unify write/writing→writ, code/coding→cod
    if word.endswith("e") and len(word) > 3:
        word = word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    """Lowercase, split on non-alphanumeric, remove stopwords, stem."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [stem(t) for t in tokens if t not in STOPWORDS and len(t) > 1]


def build_tf(tokens: list[str]) -> dict[str, float]:
    """Compute term frequency (normalized by document length)."""
    counts: dict[str, int] = {}
    for t in tokens:
        counts[t] = counts.get(t, 0) + 1
    length = len(tokens) or 1
    return {t: c / length for t, c in counts.items()}


def build_idf(documents: list[list[str]]) -> dict[str, float]:
    """Compute inverse document frequency across all documents."""
    n = len(documents)
    df: dict[str, int] = {}
    for doc in documents:
        for term in set(doc):
            df[term] = df.get(term, 0) + 1
    return {term: math.log((n + 1) / (count + 1)) + 1 for term, count in df.items()}


def build_tfidf_vector(
    tf: dict[str, float], idf: dict[str, float]
) -> dict[str, float]:
    """Compute TF-IDF vector as sparse dict."""
    return {term: tf_val * idf.get(term, 0) for term, tf_val in tf.items()}


def cosine_similarity(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    """Compute cosine similarity between two sparse vectors."""
    dot = sum(vec_a[t] * vec_b[t] for t in vec_a if t in vec_b)
    mag_a = math.sqrt(sum(v * v for v in vec_a.values()))
    mag_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)


def prepare_models(model_list: list[dict]) -> list[dict]:
    """Filter to models with benchmarks, strip non-essential fields."""
    filtered = []
    for model in model_list:
        benchmarks = model.get("benchmarks", {})
        if not benchmarks:
            continue
        filtered.append(
            {
                "id": model["id"],
                "parameters_b": model.get("parameters_b"),
                "is_moe": model.get("is_moe", False),
                "context_length": model.get("context_length"),
                "benchmarks": benchmarks,
            }
        )
    return filtered


def main() -> None:
    APP_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Load source data
    with open(DATA_DIR / "benchmarks.json") as f:
        benchmarks: dict[str, str] = json.load(f)
    with open(DATA_DIR / "use_cases.json") as f:
        use_cases: dict[str, str] = json.load(f)
    with open(DATA_DIR / "model_list.json") as f:
        model_list: list[dict] = json.load(f)

    # Copy benchmarks and use_cases
    with open(APP_DATA_DIR / "benchmarks.json", "w") as f:
        json.dump(benchmarks, f, indent=2)
    with open(APP_DATA_DIR / "use_cases.json", "w") as f:
        json.dump(use_cases, f, indent=2)

    # Filter models
    models = prepare_models(model_list)
    with open(APP_DATA_DIR / "models.json", "w") as f:
        json.dump(models, f, indent=2)
    print(f"Wrote {len(models)} models (filtered from {len(model_list)})")

    # Build TF-IDF from all descriptions (shared vocabulary)
    all_descriptions: dict[str, str] = {}
    for bid, desc in benchmarks.items():
        all_descriptions[f"bench_{bid}"] = desc
    for title, desc in use_cases.items():
        all_descriptions[f"uc_{title}"] = desc

    # Tokenize all documents
    tokenized: dict[str, list[str]] = {
        key: tokenize(text) for key, text in all_descriptions.items()
    }
    all_docs = list(tokenized.values())

    # Build IDF
    idf = build_idf(all_docs)

    # Build TF-IDF vectors for benchmarks
    benchmark_vectors: dict[str, dict[str, float]] = {}
    for bid in benchmarks:
        key = f"bench_{bid}"
        tf = build_tf(tokenized[key])
        benchmark_vectors[bid] = build_tfidf_vector(tf, idf)

    # Build TF-IDF vectors for use cases and compute similarity weights
    weights: dict[str, dict[str, float]] = {}
    for title in use_cases:
        key = f"uc_{title}"
        tf = build_tf(tokenized[key])
        uc_vector = build_tfidf_vector(tf, idf)

        use_case_weights: dict[str, float] = {}
        for bid, bvec in benchmark_vectors.items():
            sim = cosine_similarity(uc_vector, bvec)
            if sim > 0:
                use_case_weights[bid] = round(sim, 6)
        weights[title] = use_case_weights

    # Round IDF and benchmark vectors for compact JSON
    idf_rounded = {term: round(val, 6) for term, val in idf.items()}
    bvec_rounded = {
        bid: {term: round(val, 6) for term, val in vec.items()}
        for bid, vec in benchmark_vectors.items()
    }

    precomputed = {
        "weights": weights,
        "idf": idf_rounded,
        "benchmark_vectors": bvec_rounded,
    }
    with open(APP_DATA_DIR / "precomputed.json", "w") as f:
        json.dump(precomputed, f)
    print(f"Wrote precomputed.json ({len(weights)} use cases, {len(idf)} terms)")

    # Print sample weights for verification
    for title, w in weights.items():
        top = sorted(w.items(), key=lambda x: -x[1])[:3]
        top_str = ", ".join(f"{bid}: {score:.3f}" for bid, score in top)
        print(f"  {title}: {top_str}")


if __name__ == "__main__":
    main()
