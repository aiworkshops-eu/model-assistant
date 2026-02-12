# Model Assistant

Curated dataset of open-weight LLMs with benchmark scores from public
leaderboards and model cards. Not all models have benchmarks, and benchmarks
might be different across models, so the final result will not be complete. It
will show you the models for the given use case based on available benchmarks.
We are working to extend the dataset to include more benchmark sources. Models
will be update regularly.

The list of models that are available in the app is in `data/model_list.json`.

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

## Web app

A static single-page app that ranks models by relevance to a use case.

```bash
# Generate app data (run after the data pipeline)
uv run scripts/prepare_app_data.py

# Serve locally
python -m http.server -d app 8000
```

### How scoring works

1. **Use case → benchmark weights.** Each use case description is compared to
   every benchmark description using TF-IDF cosine similarity. The similarity
   score becomes that benchmark's weight. Predefined use cases have pre-computed
   weights; custom text queries compute weights at runtime in the browser using
   the same IDF vocabulary.

2. **Benchmark normalization.** Raw scores are min-max normalized to 0–100
   across all models per benchmark. `arena_votes` is excluded (it is a count,
   not a quality metric).

3. **Weighted average.** A model's final score is the weighted mean of its
   normalized benchmark values:

   ```
   score = Σ(weight_i × normalized_i) / Σ(weight_i)
   ```

   Only benchmarks the model actually has data for are included in the sum.

4. **Ranking.** Models are sorted by descending score.

### Breakdown columns

Clicking a model card expands a per-benchmark breakdown table:

| Column      | Meaning                                                                                   |
| ----------- | ----------------------------------------------------------------------------------------- |
| **Weight**  | TF-IDF cosine similarity between the use case and this benchmark (higher = more relevant) |
| **Raw**     | The model's original benchmark score                                                      |
| **Norm**    | Raw score min-max normalized to 0–100 across all models for this benchmark                |
| **Contrib** | Weight × Norm — this benchmark's contribution to the weighted sum                         |

## Output

- `data/model_list.json` — model metadata, architecture info, and benchmark
  scores
- `data/model_cards/` — downloaded markdown model cards
- `data/benchmarks.json` — benchmark ID to description mapping
- `data/use_cases.json` — use case titles and descriptions
- `app/data/` — generated web app data (models, precomputed TF-IDF weights)
