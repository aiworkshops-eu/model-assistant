# Model Assistant

Curated dataset of open-weight LLMs with benchmark scores from public
leaderboards and model cards.

## Prerequisites

Install dependencies with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

## Data pipeline

Run the scripts in order. Each reads and writes `data/model_list.json`.

```bash
# 1. Discover models from HuggingFace (downloads model cards too)
uv run scripts/discover_models.py

# 2. Fetch benchmark scores from public leaderboards
uv run scripts/fetch_benchmarks.py

# 3. Extract self-reported benchmarks from model card tables
uv run scripts/extract_model_card_benchmarks.py
```

## Output

- `data/model_list.json` — model metadata, architecture info, and benchmark scores
- `data/model_cards/` — downloaded markdown model cards
- `data/benchmarks.json` — benchmark ID to description mapping
