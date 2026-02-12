"""Extract benchmark scores from model card markdown tables.

Reads data/model_list.json to get the model list, parses markdown tables
from each model's card in data/model_cards/, identifies the column
corresponding to the card's own model, extracts numeric scores, and
merges results into model_list.json under benchmarks with mc_* keys.

Usage:
    uv run scripts/extract_model_card_benchmarks.py
    uv run scripts/extract_model_card_benchmarks.py --input data/model_list.json
"""

import argparse
import json
import logging
import re
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = PROJECT_ROOT / "data" / "model_list.json"
MODEL_CARDS_DIR = PROJECT_ROOT / "data" / "model_cards"

# ---------------------------------------------------------------------------
# Benchmark name mapping
# ---------------------------------------------------------------------------

# Maps (regex pattern, optional setting filter) -> standardized key.
# Patterns are matched case-insensitively against the first-column text.
BENCHMARK_MAP: list[tuple[str, str]] = [
    (r"^MMLU[- ]?Pro$", "mc_mmlu_pro"),
    (r"^MMLU[- ]?Redux$", "mc_mmlu_redux"),
    (r"^GPQA(?:[- ]?D(?:iamond)?)?$", "mc_gpqa"),
    (r"^SuperGPQA$", "mc_supergpqa"),
    (r"^AIME\s*2?5$", "mc_aime25"),
    (r"^AIME\s*2?4$", "mc_aime24"),
    (r"^HMMT\s*2?5$", "mc_hmmt25"),
    (r"^LiveCodeBench.*$", "mc_livecodebench"),
    (r"^LCB\s*v?\d*.*$", "mc_livecodebench"),
    (r"^HumanEval\+?(?:Plus)?$", "mc_humaneval_plus"),
    (r"^Human[- ]?eval$", "mc_humaneval"),
    (r"^IFEval(?:\s+Strict)?$", "mc_ifeval"),
    (r"^IFBench.*$", "mc_ifbench"),
    (r"^SWE[- ]?bench\s*(?:Verified)?(?:\s*\(OpenHands\))?$", "mc_swe_bench_verified"),
    (r"^LiveBench.*$", "mc_livebench"),
    (r"^Arena[- ]?Hard.*$", "mc_arena_hard"),
    (r"^Aider[- ]?Polyglot$", "mc_aider_polyglot"),
    (r"^HLE(?:\s*\(Text[- ]only\))?$", "mc_hle"),
    (r"^MATH(?:\s+Lvl\s*5)?$", "mc_math"),
    (r"^GSM8K$", "mc_gsm8k"),
    (r"^BBH$", "mc_bbh"),
    (r"^BIG[- ]Bench\s+Hard$", "mc_bbh"),
    (r"^OmniMath$", "mc_omnimath"),
    (r"^MMLU$", "mc_mmlu"),
    (r"^MMLU[- ]?ProX.*$", "mc_mmlu_prox"),
    (r"^MultiPL[- ]E$", "mc_multiple"),
    (r"^BFCL[- ]?v?\d*$", "mc_bfcl"),
    (r"^WritingBench$", "mc_writingbench"),
    (r"^Creative\s+Writing.*$", "mc_creative_writing"),
    (r"^ZebraLogic$", "mc_zebralogic"),
    (r"^SciCode.*$", "mc_scicode"),
    (r"^MiniF2F\s+pass@1$", "mc_minif2f"),
    (r"^MBPP\s*\+?(?:Plus)?$", "mc_mbpp_plus"),
    (r"^BigCodeBench.*$", "mc_bigcodebench"),
    (r"^HealthBench$", "mc_healthbench"),
    (r"^BrowseComp$", "mc_browsecomp"),
    (r"^Terminal[- ]?Bench.*$", "mc_terminalbench"),
    (r"^Frames$", "mc_frames"),
    (r"^MultiIF$", "mc_multiif"),
    (r"^INCLUDE$", "mc_include"),
    (r"^PolyMATH$", "mc_polymath"),
]

# Compiled patterns for performance
_BENCHMARK_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(pat, re.IGNORECASE), key) for pat, key in BENCHMARK_MAP
]


def _extract_setting(raw_name: str) -> tuple[str, str]:
    """Split a benchmark name into (name, setting).

    Handles parenthetical settings like "AIME25 (no tools)" -> ("AIME25", "no tools").
    """
    m = re.match(r"^(.+?)\s*\(([^)]+)\)\s*$", raw_name)
    if m:
        return m.group(1).strip(), m.group(2).strip().lower()
    return raw_name, ""


def normalize_benchmark_name(raw_name: str) -> str | None:
    """Map a raw benchmark name from a model card to a standardized mc_* key."""
    cleaned = strip_markdown(raw_name).strip()
    # Strip parenthetical setting for matching purposes
    base_name, _ = _extract_setting(cleaned)
    for pattern, key in _BENCHMARK_PATTERNS:
        if pattern.match(base_name):
            return key
    return None


# ---------------------------------------------------------------------------
# Markdown parsing utilities
# ---------------------------------------------------------------------------


def strip_markdown(text: str) -> str:
    """Remove markdown bold, links, and other formatting from text."""
    # Remove bold
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    # Remove links [text](url)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    # Remove <br> and <small> tags
    text = re.sub(r"</?(?:br|small|sub|sup)[^>]*>", " ", text)
    return text.strip()


def parse_cell_value(cell: str) -> float | None:
    """Parse a table cell into a numeric value, or None if not a number."""
    cell = cell.strip()
    if not cell:
        return None

    # Remove markdown bold
    cell = re.sub(r"\*\*(.+?)\*\*", r"\1", cell)
    # Remove trailing footnote markers (*, #, &, etc.)
    cell = re.sub(r"[*#&†‡]+$", "", cell)
    # Handle escaped dashes and em-dashes
    cell = cell.replace(r"\-", "").replace("—", "").replace("–", "")
    cell = cell.strip()

    if not cell or cell == "-":
        return None

    try:
        return float(cell)
    except ValueError:
        return None


def split_table_row(line: str) -> list[str]:
    """Split a markdown table row into cells."""
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [cell.strip() for cell in line.split("|")]


def is_separator_row(line: str) -> bool:
    """Check if a line is a markdown table separator (e.g., |---|---|)."""
    return bool(re.match(r"^\|[\s:]*-+[\s:]*(\|[\s:]*-*[\s:]*)*\|?\s*$", line))


def is_category_row(cells: list[str]) -> bool:
    """Check if a row is a category separator (e.g., | **Knowledge** | | | |)."""
    non_empty = [c for c in cells if c.strip()]
    if len(non_empty) != 1:
        return False
    # The single non-empty cell should be bold text with no numbers
    text = strip_markdown(non_empty[0])
    return bool(text) and not any(ch.isdigit() for ch in text)


def extract_tables(markdown: str) -> list[dict]:
    """Extract all markdown tables from text.

    Returns a list of dicts with keys:
        - headers: list[str] - column headers
        - rows: list[list[str]] - data rows (each row is a list of cells)
    """
    tables: list[dict] = []
    lines = markdown.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        # Look for a table header row (starts with |)
        if not line.startswith("|"):
            i += 1
            continue

        # Check if next line is a separator
        if i + 1 >= len(lines) or not is_separator_row(lines[i + 1]):
            i += 1
            continue

        headers = split_table_row(line)
        i += 2  # skip header and separator

        rows: list[list[str]] = []
        while i < len(lines) and lines[i].strip().startswith("|"):
            if is_separator_row(lines[i]):
                i += 1
                continue
            cells = split_table_row(lines[i])
            rows.append(cells)
            i += 1

        if rows:
            tables.append({"headers": headers, "rows": rows})

    return tables


# ---------------------------------------------------------------------------
# Model column identification
# ---------------------------------------------------------------------------


def _normalize_col_name(name: str) -> str:
    """Normalize a column header for matching."""
    name = strip_markdown(name)
    name = name.lower().strip()
    # Remove common separators
    name = name.replace("-", "").replace("_", "").replace(" ", "")
    return name


def find_model_column(
    headers: list[str], model_id: str, card_filename: str
) -> int | None:
    """Find the column index that corresponds to the card's own model.

    Tries several matching strategies against column headers.
    """
    # Extract model name from filename (e.g., "Qwen--Qwen3-32B.md" -> "Qwen3-32B")
    stem = Path(card_filename).stem  # "Qwen--Qwen3-32B"
    parts = stem.split("--")
    short_name = parts[-1] if len(parts) > 1 else parts[0]

    # Also try the full HF ID (e.g., "Qwen/Qwen3-32B")
    org = parts[0] if len(parts) > 1 else ""
    full_name = f"{org}/{short_name}" if org else short_name

    # Build candidate names to match
    candidates = [
        _normalize_col_name(short_name),
        _normalize_col_name(full_name),
        _normalize_col_name(model_id),
        _normalize_col_name(model_id.split("/")[-1]),
    ]
    # Remove duplicates while preserving order
    seen: set[str] = set()
    unique_candidates: list[str] = []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            unique_candidates.append(c)

    for col_idx, header in enumerate(headers):
        normalized = _normalize_col_name(header)
        if not normalized:
            continue
        for candidate in unique_candidates:
            if normalized == candidate:
                return col_idx

    # Fuzzy: check if candidate is a substring of the header or vice versa
    for col_idx, header in enumerate(headers):
        normalized = _normalize_col_name(header)
        if not normalized or len(normalized) < 3:
            continue
        for candidate in unique_candidates:
            if candidate in normalized or normalized in candidate:
                return col_idx

    return None


# ---------------------------------------------------------------------------
# Score extraction from a single model card
# ---------------------------------------------------------------------------


def _has_setting_column(headers: list[str]) -> int | None:
    """Return the index of a 'Setting' column, or None."""
    for i, h in enumerate(headers):
        if strip_markdown(h).strip().lower() == "setting":
            return i
    return None


def _find_model_row(
    rows: list[list[str]], model_id: str, card_filename: str
) -> int | None:
    """Find the row index where the first cell matches the model name.

    Used for models-as-rows tables where benchmarks are column headers.
    Tries exact match first, then substring match (longest match wins).
    """
    stem = Path(card_filename).stem
    parts = stem.split("--")
    short_name = parts[-1] if len(parts) > 1 else parts[0]

    candidates = [
        _normalize_col_name(short_name),
        _normalize_col_name(model_id),
        _normalize_col_name(model_id.split("/")[-1]),
    ]
    seen: set[str] = set()
    unique: list[str] = []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            unique.append(c)

    # Pass 1: exact match
    for row_idx, row in enumerate(rows):
        if not row:
            continue
        normalized = _normalize_col_name(row[0])
        if not normalized:
            continue
        for candidate in unique:
            if normalized == candidate:
                return row_idx

    # Pass 2: substring match — prefer longest match to avoid partial hits
    best_idx: int | None = None
    best_len = 0
    for row_idx, row in enumerate(rows):
        if not row:
            continue
        normalized = _normalize_col_name(row[0])
        if not normalized:
            continue
        for candidate in unique:
            if candidate in normalized or normalized in candidate:
                match_len = min(len(candidate), len(normalized))
                if match_len > best_len:
                    best_len = match_len
                    best_idx = row_idx
    return best_idx


def _is_models_as_rows(headers: list[str]) -> bool:
    """Detect if a table has benchmarks as columns (models-as-rows format).

    Returns True if most non-empty headers match known benchmark names.
    """
    non_empty = [h for h in headers if strip_markdown(h).strip()]
    if len(non_empty) < 2:
        return False
    matches = sum(1 for h in non_empty if normalize_benchmark_name(h) is not None)
    return matches >= len(non_empty) * 0.5


def extract_scores_from_card(
    markdown: str, model_id: str, card_filename: str
) -> dict[str, float]:
    """Extract benchmark scores from a single model card's markdown."""
    tables = extract_tables(markdown)
    scores: dict[str, float] = {}

    for table in tables:
        headers = table["headers"]
        rows = table["rows"]

        # Try models-as-rows format first (benchmarks in headers)
        if _is_models_as_rows(headers):
            model_row_idx = _find_model_row(rows, model_id, card_filename)
            if model_row_idx is not None:
                row = rows[model_row_idx]
                for col_idx, header in enumerate(headers):
                    if col_idx >= len(row):
                        break
                    bench_key = normalize_benchmark_name(header)
                    if bench_key is None:
                        continue
                    _, inline_setting = _extract_setting(strip_markdown(header).strip())
                    value = parse_cell_value(row[col_idx])
                    if value is None:
                        continue
                    if not inline_setting or "no tool" in inline_setting:
                        scores[bench_key] = value
                    elif "tool" in inline_setting or "python" in inline_setting:
                        scores.setdefault(bench_key + "_tools", value)
                    elif "average" in inline_setting:
                        scores[bench_key] = value
                    else:
                        scores.setdefault(bench_key, value)
                continue

        # Standard models-as-columns format
        model_col = find_model_column(headers, model_id, card_filename)
        if model_col is None:
            continue

        setting_col = _has_setting_column(headers)

        # Track the current benchmark name (for rows where col 0 is a setting)
        current_benchmark: str | None = None

        for row in rows:
            if is_category_row(row):
                current_benchmark = None
                continue

            # Pad row to match headers length
            while len(row) < len(headers):
                row.append("")

            first_cell = strip_markdown(row[0]).strip()

            if setting_col is not None:
                # Table has a Setting column
                setting_value = strip_markdown(row[setting_col]).strip().lower()
                if first_cell:
                    current_benchmark = first_cell

                if current_benchmark is None:
                    continue

                bench_key = normalize_benchmark_name(current_benchmark)
                if bench_key is None:
                    continue

                # Prefer "no tools" setting for the base key
                if setting_value in ("no tools", ""):
                    value = parse_cell_value(row[model_col])
                    if value is not None:
                        scores[bench_key] = value
                elif "tools" in setting_value or "python" in setting_value:
                    # Store tool-assisted variant only if we don't have a no-tools score
                    value = parse_cell_value(row[model_col])
                    if value is not None:
                        tool_key = bench_key + "_tools"
                        scores.setdefault(tool_key, value)
                elif setting_value == "heavy":
                    # Skip "heavy" settings — non-standard evaluation
                    pass
                else:
                    # Unknown setting - use as base if no base exists
                    value = parse_cell_value(row[model_col])
                    if value is not None:
                        scores.setdefault(bench_key, value)
            else:
                # No Setting column — standard row
                if not first_cell:
                    continue

                bench_key = normalize_benchmark_name(first_cell)
                if bench_key is None:
                    continue

                # Check for parenthetical setting in the name
                _, inline_setting = _extract_setting(first_cell)
                value = parse_cell_value(row[model_col])
                if value is None:
                    continue

                if not inline_setting or "no tool" in inline_setting:
                    scores[bench_key] = value
                elif "tool" in inline_setting or "python" in inline_setting:
                    tool_key = bench_key + "_tools"
                    scores.setdefault(tool_key, value)
                elif "average" in inline_setting:
                    # Prefer average over sub-category scores
                    scores[bench_key] = value
                else:
                    # Other parenthetical info (e.g., subcategory) — use as base
                    scores.setdefault(bench_key, value)

    return scores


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

    with open(args.input) as f:
        models = json.load(f)
    log.info("Loaded %d models from %s", len(models), args.input)

    total_extracted = 0

    for model in models:
        model_id = model["id"]
        card_rel_path = model.get("model_card_path", "")
        if not card_rel_path:
            continue

        card_path = PROJECT_ROOT / "data" / card_rel_path
        if not card_path.exists():
            log.debug("No card file for %s", model_id)
            continue

        markdown = card_path.read_text(encoding="utf-8")
        card_filename = card_path.name

        scores = extract_scores_from_card(markdown, model_id, card_filename)
        if scores:
            benchmarks = model.get("benchmarks", {})
            benchmarks.update(scores)
            model["benchmarks"] = benchmarks
            total_extracted += 1
            log.info(
                "  %s: extracted %d scores (%s)",
                model_id,
                len(scores),
                ", ".join(sorted(scores.keys())),
            )
        else:
            log.debug("  %s: no benchmark tables found", model_id)

    # Summary
    print(f"\n{'=' * 80}")
    print("Model card benchmark extraction results")
    print(f"{'=' * 80}")
    for m in models:
        bench = m.get("benchmarks", {})
        mc_keys = [k for k in bench if k.startswith("mc_")]
        if mc_keys:
            print(f"  {m['id']:<55s}  {len(mc_keys):>2} mc scores")
    print(f"\nExtracted model card benchmarks for {total_extracted} models")

    with open(args.input, "w") as f:
        json.dump(models, f, indent=2)
        f.write("\n")
    log.info("Wrote enriched data back to %s", args.input)


if __name__ == "__main__":
    sys.exit(main() or 0)
