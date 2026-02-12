"""Fetch benchmark scores from public leaderboards and merge into model_list.json.

Reads data/model_list.json, fetches scores from multiple sources,
and writes an enriched version back.

Sources:
    1. Open LLM Leaderboard v2 (HF dataset, archived)
    2. LMArena / Chatbot Arena (CSV from GitHub)
    3. LiveCodeBench (JSON from website)
    4. LiveBench (CSV from livebench.ai)
    5. EvalPlus (JSON from website)
    6. BigCodeBench (HF dataset)

Usage:
    uv run scripts/fetch_benchmarks.py
    uv run scripts/fetch_benchmarks.py --input data/model_list.json
"""

import argparse
import csv
import io
import json
import logging
import re
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = PROJECT_ROOT / "data" / "model_list.json"


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def hf_id_from_url(url: str) -> str | None:
    """Extract a HuggingFace model ID from a URL like https://huggingface.co/org/model."""
    m = re.match(r"https?://huggingface\.co/([^/]+/[^/]+?)(?:/|$)", url)
    return m.group(1) if m else None


def normalize_name(name: str) -> str:
    """Normalize a model name for fuzzy matching.

    Strips org prefixes, lowercases, removes common suffixes and separators.
    """
    # Remove org prefix if present (e.g., "Qwen/" or "meta-llama/")
    if "/" in name:
        name = name.split("/")[-1]
    name = name.lower()
    # Normalize separators
    name = name.replace("_", "-")
    # Remove common suffixes that vary across sources
    for suffix in ["-hf", "-chat", "-turbo", "-bf16"]:
        name = name.removesuffix(suffix)
    # Strip leading org-style prefixes (e.g., "NVIDIA-" in "NVIDIA-Nemotron-...")
    name = re.sub(r"^nvidia-", "", name)
    return name


def best_match(
    target_id: str, candidates: dict[str, dict], threshold: float = 0.0
) -> dict | None:
    """Find the best matching candidate for a HuggingFace model ID.

    Tries exact HF ID match first, then normalized name matching,
    then case-insensitive name matching.
    """
    # 1. Exact HF model ID match (from link URLs)
    if target_id in candidates:
        return candidates[target_id]

    # 2. Case-insensitive exact HF ID match
    target_lower = target_id.lower()
    for key, value in candidates.items():
        if key.lower() == target_lower:
            return value

    # 3. Match by normalized name
    target_norm = normalize_name(target_id)
    for key, value in candidates.items():
        if normalize_name(key) == target_norm:
            return value

    # 4. Case-insensitive model name match (strip org prefix)
    target_name = target_id.split("/")[-1].lower() if "/" in target_id else target_id.lower()
    for key, value in candidates.items():
        candidate_name = key.split("/")[-1].lower() if "/" in key else key.lower()
        if target_name == candidate_name:
            return value

    return None


# ---------------------------------------------------------------------------
# Source fetchers — each returns {match_key: scores_dict}
# ---------------------------------------------------------------------------


def fetch_open_llm_leaderboard() -> dict[str, dict]:
    """Fetch scores from the archived Open LLM Leaderboard v2."""
    log.info("Fetching Open LLM Leaderboard v2...")
    from datasets import load_dataset

    ds = load_dataset("open-llm-leaderboard/contents", split="train")
    df = ds.to_pandas()

    results: dict[str, dict] = {}
    for _, row in df.iterrows():
        model_id = row.get("fullname", "")
        if not model_id:
            continue
        scores: dict = {}
        for col, key in [
            ("IFEval", "ifeval"),
            ("BBH", "bbh"),
            ("MATH Lvl 5", "math_lvl5"),
            ("GPQA", "gpqa"),
            ("MUSR", "musr"),
            ("MMLU-PRO", "mmlu_pro"),
            ("Average ⬆️", "open_llm_avg"),
        ]:
            val = row.get(col)
            if val is not None and val == val:  # not NaN
                scores[col if key == col else key] = round(float(val), 2)
        if scores:
            results[model_id] = scores

    log.info("Open LLM Leaderboard: %d models with scores", len(results))
    return results


def fetch_lmarena() -> dict[str, dict]:
    """Fetch arena scores from the LMArena CSV on GitHub.

    Auto-detects the latest release from the fboulnois/llm-leaderboard-csv repo.
    """
    log.info("Fetching LMArena leaderboard CSV...")
    repo_api = "https://api.github.com/repos/fboulnois/llm-leaderboard-csv/releases"

    # Find the latest release with a text CSV asset
    try:
        req = urllib.request.Request(
            f"{repo_api}?per_page=5",
            headers={"Accept": "application/vnd.github+json"},
        )
        releases = json.loads(urllib.request.urlopen(req).read())
        csv_url = None
        for release in releases:
            for asset in release.get("assets", []):
                if asset["name"] == "lmarena_text.csv":
                    csv_url = asset["browser_download_url"]
                    break
            if csv_url:
                log.info("Using LMArena release %s", release["tag_name"])
                break
    except Exception:
        csv_url = None

    if not csv_url:
        log.warning("Could not detect latest LMArena release, using fallback")
        csv_url = (
            "https://github.com/fboulnois/llm-leaderboard-csv"
            "/releases/download/2025.09.02/lmarena_text.csv"
        )

    response = urllib.request.urlopen(csv_url)
    text = response.read().decode("utf-8")
    reader = csv.DictReader(io.StringIO(text))

    results: dict[str, dict] = {}
    for row in reader:
        model_name = row.get("model", "").strip()
        if not model_name:
            continue
        arena_score = row.get("arena_score", "").strip()
        votes = row.get("votes", "").strip()
        if not arena_score:
            continue
        results[model_name] = {
            "arena_overall": int(arena_score),
            "arena_votes": int(votes) if votes else None,
        }

    log.info("LMArena: %d models with scores", len(results))
    return results


def fetch_livecodebench() -> dict[str, dict]:
    """Fetch scores from LiveCodeBench JSON."""
    log.info("Fetching LiveCodeBench leaderboard...")
    url = "https://livecodebench.github.io/performances_generation.json"
    response = urllib.request.urlopen(url)
    data = json.loads(response.read())

    # Build model metadata lookup
    model_meta: dict[str, dict] = {}
    for m in data.get("models", []):
        model_meta[m["model_repr"]] = m

    # Aggregate pass@1 per model, overall and by difficulty
    scores_by_model: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for p in data.get("performances", []):
        model_name = p["model"]
        scores_by_model[model_name]["all"].append(p["pass@1"])
        scores_by_model[model_name][p["difficulty"]].append(p["pass@1"])

    results: dict[str, dict] = {}
    for model_name, buckets in scores_by_model.items():
        avg = lambda lst: round(sum(lst) / len(lst), 2) if lst else None
        scores = {
            "livecodebench_overall": avg(buckets["all"]),
            "livecodebench_easy": avg(buckets.get("easy", [])),
            "livecodebench_medium": avg(buckets.get("medium", [])),
            "livecodebench_hard": avg(buckets.get("hard", [])),
        }
        # Use HF link as key if available, otherwise model name
        meta = model_meta.get(model_name, {})
        hf_id = hf_id_from_url(meta.get("link", ""))
        key = hf_id if hf_id else model_name
        results[key] = scores

    log.info("LiveCodeBench: %d models with scores", len(results))
    return results


def _livebench_latest_date() -> str:
    """Detect the latest LiveBench version date from the website JS."""
    # The JS bundle embeds a slider mapping dates; the latest is the default.
    # We try to extract it, falling back to a known recent version.
    try:
        req = urllib.request.Request(
            "https://livebench.ai/",
            headers={"User-Agent": "model-assistant/1.0"},
        )
        html = urllib.request.urlopen(req, timeout=15).read().decode("utf-8")
        # Look for the default date in useState, e.g. useState("2026-01-08")
        m = re.search(r'useState\("(\d{4}-\d{2}-\d{2})"\)', html)
        if m:
            return m.group(1)
        # Try to find it in a script src
        script_match = re.search(r'/static/js/main\.[a-f0-9]+\.js', html)
        if script_match:
            js_url = f"https://livebench.ai{script_match.group()}"
            js = urllib.request.urlopen(js_url, timeout=30).read().decode("utf-8")
            m = re.search(r'useState\("(\d{4}-\d{2}-\d{2})"\)', js)
            if m:
                return m.group(1)
    except Exception as e:
        log.warning("Could not detect LiveBench latest date: %s", e)
    return "2026-01-08"  # fallback


def fetch_livebench() -> dict[str, dict]:
    """Fetch scores from the LiveBench leaderboard CSV.

    LiveBench serves per-task scores as CSV files at livebench.ai.
    Category groupings come from a companion JSON file.
    """
    log.info("Fetching LiveBench leaderboard...")
    date_str = _livebench_latest_date()
    date_slug = date_str.replace("-", "_")
    log.info("LiveBench version: %s", date_str)

    # Fetch per-task scores CSV
    csv_url = f"https://livebench.ai/table_{date_slug}.csv"
    response = urllib.request.urlopen(csv_url, timeout=30)
    text = response.read().decode("utf-8")
    reader = csv.DictReader(io.StringIO(text))
    rows = list(reader)
    task_cols = [c for c in rows[0].keys() if c != "model"] if rows else []

    # Fetch category mapping
    cat_url = f"https://livebench.ai/categories_{date_slug}.json"
    try:
        cat_data = json.loads(urllib.request.urlopen(cat_url, timeout=15).read())
    except Exception:
        cat_data = {}

    # Build reverse mapping: task -> category
    task_to_cat: dict[str, str] = {}
    for cat, tasks in cat_data.items():
        for task in tasks:
            task_to_cat[task] = cat

    results: dict[str, dict] = {}
    for row in rows:
        model_name = row.get("model", "").strip()
        if not model_name:
            continue

        # Parse task scores
        task_scores: dict[str, float] = {}
        for col in task_cols:
            val = row.get(col, "").strip()
            if val:
                try:
                    task_scores[col] = float(val)
                except ValueError:
                    pass

        if not task_scores:
            continue

        # Overall average
        overall = round(sum(task_scores.values()) / len(task_scores), 2)
        scores: dict[str, float] = {"livebench_overall": overall}

        # Category averages
        cat_scores: dict[str, list[float]] = defaultdict(list)
        for task, val in task_scores.items():
            cat = task_to_cat.get(task)
            if cat:
                cat_scores[cat].append(val)
        for cat, vals in cat_scores.items():
            key = f"livebench_{cat.lower().replace(' ', '_')}"
            scores[key] = round(sum(vals) / len(vals), 2)

        results[model_name] = scores

    # Try to add HF ID keys for open-weight models from JS metadata
    results_with_hf = _livebench_add_hf_keys(results)

    log.info("LiveBench: %d models with scores", len(results_with_hf))
    return results_with_hf


def _livebench_add_hf_keys(results: dict[str, dict]) -> dict[str, dict]:
    """Add HuggingFace model ID keys to LiveBench results where possible.

    The LiveBench JS embeds model metadata including HF URLs for open-weight models.
    We extract these and add them as additional keys for better matching.
    """
    try:
        req = urllib.request.Request(
            "https://livebench.ai/",
            headers={"User-Agent": "model-assistant/1.0"},
        )
        html = urllib.request.urlopen(req, timeout=15).read().decode("utf-8")
        script_match = re.search(r'/static/js/main\.[a-f0-9]+\.js', html)
        if not script_match:
            return results
        js_url = f"https://livebench.ai{script_match.group()}"
        js = urllib.request.urlopen(js_url, timeout=30).read().decode("utf-8")
    except Exception:
        return results

    # Extract model entries like: "model-key":{url:"https://huggingface.co/...",openweight:!0}
    enriched = dict(results)
    for api_name, scores in list(results.items()):
        # Find this model in the JS metadata
        pattern = r'"' + re.escape(api_name) + r'"\s*:\s*\{([^}]+)\}'
        m = re.search(pattern, js)
        if not m:
            continue
        meta = m.group(1)
        url_match = re.search(r'url\s*:\s*"(https://huggingface\.co/[^"]+)"', meta)
        if url_match:
            hf_id = hf_id_from_url(url_match.group(1))
            if hf_id and hf_id not in enriched:
                enriched[hf_id] = scores

    return enriched


def fetch_evalplus() -> dict[str, dict]:
    """Fetch scores from the EvalPlus leaderboard JSON."""
    log.info("Fetching EvalPlus leaderboard...")
    url = "https://evalplus.github.io/results.json"
    response = urllib.request.urlopen(url)
    data = json.loads(response.read())

    results: dict[str, dict] = {}
    for model_name, info in data.items():
        pass_at_1 = info.get("pass@1", {})
        scores = {
            "humaneval_plus": pass_at_1.get("humaneval+"),
            "mbpp_plus": pass_at_1.get("mbpp+"),
        }
        scores = {k: v for k, v in scores.items() if v is not None}
        if not scores:
            continue
        # Use HF link as key if available
        hf_id = hf_id_from_url(info.get("link", ""))
        key = hf_id if hf_id else model_name
        results[key] = scores

    log.info("EvalPlus: %d models with scores", len(results))
    return results


def fetch_bigcodebench() -> dict[str, dict]:
    """Fetch scores from the BigCodeBench results dataset."""
    log.info("Fetching BigCodeBench leaderboard...")
    from datasets import load_dataset

    ds = load_dataset(
        "bigcode/bigcodebench-results",
        "default",
        split="train",
        verification_mode="no_checks",
    )
    df = ds.to_pandas()

    results: dict[str, dict] = {}
    for _, row in df.iterrows():
        model_name = row.get("model", "")
        if not model_name:
            continue
        scores: dict = {}
        complete = row.get("complete")
        instruct = row.get("instruct")
        if complete is not None and complete == complete:
            scores["bigcodebench_complete"] = round(float(complete), 1)
        if instruct is not None and instruct == instruct:
            scores["bigcodebench_instruct"] = round(float(instruct), 1)
        if not scores:
            continue

        # Use HF link as key if available
        hf_id = hf_id_from_url(row.get("link", ""))
        key = hf_id if hf_id else model_name
        results[key] = scores

    log.info("BigCodeBench: %d models with scores", len(results))
    return results


# ---------------------------------------------------------------------------
# Matching & merging
# ---------------------------------------------------------------------------


def merge_benchmarks(
    models: list[dict], sources: dict[str, dict[str, dict]]
) -> list[dict]:
    """Match and merge benchmark scores into the model list."""
    for model in models:
        model_id = model["id"]
        benchmarks: dict = {}

        for source_name, source_data in sources.items():
            match = best_match(model_id, source_data)
            if match:
                benchmarks.update(match)
                log.debug("  %s matched in %s", model_id, source_name)
            else:
                log.debug("  %s: no match in %s", model_id, source_name)

        model["benchmarks"] = benchmarks

    return models


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Path to model_list.json",
    )
    args = parser.parse_args()

    # Load model list
    with open(args.input) as f:
        models = json.load(f)
    log.info("Loaded %d models from %s", len(models), args.input)

    # Fetch all benchmark sources
    sources = {
        "open_llm_leaderboard": fetch_open_llm_leaderboard(),
        "lmarena": fetch_lmarena(),
        "livecodebench": fetch_livecodebench(),
        "livebench": fetch_livebench(),
        "evalplus": fetch_evalplus(),
        "bigcodebench": fetch_bigcodebench(),
    }

    # Merge benchmarks into models
    models = merge_benchmarks(models, sources)

    # Report matches
    print(f"\n{'=' * 80}")
    print("Benchmark matching results")
    print(f"{'=' * 80}")
    for m in models:
        bench = m.get("benchmarks", {})
        n_scores = len(bench)
        sources_hit = []
        if any(k in bench for k in ["ifeval", "bbh", "gpqa", "mmlu_pro"]):
            sources_hit.append("OpenLLM")
        if "arena_overall" in bench:
            sources_hit.append("Arena")
        if "livecodebench_overall" in bench:
            sources_hit.append("LCB")
        if "livebench_overall" in bench:
            sources_hit.append("LiveB")
        if "humaneval_plus" in bench:
            sources_hit.append("Eval+")
        if "bigcodebench_complete" in bench:
            sources_hit.append("BCB")

        sources_str = ", ".join(sources_hit) if sources_hit else "none"
        print(f"  {m['id']:<55s}  {n_scores:>2} scores  [{sources_str}]")

    # Write back
    with open(args.input, "w") as f:
        json.dump(models, f, indent=2)
        f.write("\n")
    log.info("Wrote enriched data back to %s", args.input)


if __name__ == "__main__":
    sys.exit(main() or 0)
