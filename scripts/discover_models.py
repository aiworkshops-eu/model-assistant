"""Discover and list open models from HuggingFace that fit within 128GB VRAM.

Queries the HuggingFace Hub API for popular text-generation models,
filters by organization, download count, and parameter size, then
fetches architecture details from config.json.

Usage:
    uv run scripts/discover_models.py
    uv run scripts/discover_models.py --config config/models.yaml
    uv run scripts/discover_models.py --output data/model_list.json
"""

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from fnmatch import fnmatch
from pathlib import Path

import yaml
from huggingface_hub import HfApi, hf_hub_download

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "models.yaml"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "model_list.json"

# How many models to fetch per HF API call (max page size).
HF_PAGE_LIMIT = 200

# Substrings in model name that indicate a base (non-chat) model.
BASE_MODEL_INDICATORS = ["-Base", "-base"]


def load_config(path: Path) -> dict:
    """Load the YAML configuration file."""
    with open(path) as f:
        return yaml.safe_load(f)


def is_excluded(model_id: str, config: dict) -> bool:
    """Check if a model matches any exclusion pattern."""
    for pattern in config.get("exclude", []):
        if fnmatch(model_id, pattern):
            return True
    return False


def is_quant_variant(model_id: str, config: dict) -> bool:
    """Check if a model ID looks like a quantized re-upload."""
    # Only check the model name part (after the org/)
    name_part = model_id.split("/")[-1]
    name_upper = name_part.upper()
    for pattern in config.get("quant_patterns", []):
        if pattern.upper() in name_upper:
            return True
    return False


def is_base_model(model_id: str) -> bool:
    """Check if a model is a base (non-instruct/chat) variant."""
    name_part = model_id.split("/")[-1]
    return any(indicator in name_part for indicator in BASE_MODEL_INDICATORS)


def is_too_old(created_at: datetime | None, max_age_days: int) -> bool:
    """Check if a model was created more than max_age_days ago."""
    if created_at is None:
        return False
    age = datetime.now(timezone.utc) - created_at
    return age.days > max_age_days


def discover_from_hf(api: HfApi, config: dict) -> list[dict]:
    """Query HuggingFace for popular conversational text-generation models."""
    known_orgs = set(config.get("known_orgs", []))
    min_downloads = config.get("min_downloads", 100_000)
    max_age_days = config.get("max_age_days", 365)

    log.info(
        "Querying HuggingFace for text-generation+conversational models "
        "(limit=%d)...",
        HF_PAGE_LIMIT,
    )

    models = list(
        api.list_models(
            pipeline_tag="text-generation",
            filter=["conversational"],
            sort="downloads",
            limit=HF_PAGE_LIMIT,
        )
    )
    log.info("Received %d models from HuggingFace", len(models))

    discovered: list[dict] = []
    for m in models:
        model_id: str = m.id
        org = model_id.split("/")[0] if "/" in model_id else ""

        if org not in known_orgs:
            continue

        if m.downloads < min_downloads:
            continue

        if is_excluded(model_id, config):
            continue

        if is_quant_variant(model_id, config):
            continue

        if is_base_model(model_id):
            log.debug("Skipping base model: %s", model_id)
            continue

        if is_too_old(m.created_at, max_age_days):
            log.debug("Skipping old model: %s (created %s)", model_id, m.created_at)
            continue

        discovered.append(
            {
                "id": model_id,
                "downloads_30d": m.downloads,
                "likes": m.likes,
                "created_at": m.created_at.isoformat() if m.created_at else None,
                "tags": m.tags or [],
                "source": "auto",
            }
        )

    log.info("After filtering: %d models from known orgs", len(discovered))
    return discovered


def add_pinned_models(
    api: HfApi, config: dict, existing_ids: set[str]
) -> list[dict]:
    """Fetch info for manually pinned models not already discovered."""
    pinned: list[dict] = []
    for model_id in config.get("pin", []):
        if model_id in existing_ids:
            continue
        log.info("Fetching pinned model: %s", model_id)
        try:
            m = api.model_info(model_id)
        except Exception:
            log.warning("Could not fetch pinned model: %s", model_id)
            continue

        pinned.append(
            {
                "id": m.id,
                "downloads_30d": m.downloads,
                "likes": m.likes,
                "created_at": m.created_at.isoformat() if m.created_at else None,
                "tags": m.tags or [],
                "source": "pinned",
            }
        )
    return pinned


def fetch_config_json(model_id: str) -> dict | None:
    """Download and parse config.json for a model."""
    try:
        path = hf_hub_download(model_id, "config.json")
        with open(path) as f:
            return json.load(f)
    except Exception:
        log.warning("No config.json for %s", model_id)
        return None


def fetch_model_card(model_id: str) -> str | None:
    """Download the model card (README.md) for a model."""
    try:
        path = hf_hub_download(model_id, "README.md")
        with open(path) as f:
            return f.read()
    except Exception:
        log.warning("No README.md for %s", model_id)
        return None


def save_model_card(model_id: str, content: str, cards_dir: Path) -> Path:
    """Save a model card to disk. Returns the path to the saved file."""
    # Turn "org/model-name" into "org--model-name.md"
    filename = model_id.replace("/", "--") + ".md"
    dest = cards_dir / filename
    with open(dest, "w") as f:
        f.write(content)
    return dest


def fetch_param_count(api: HfApi, model_id: str) -> int:
    """Fetch the total parameter count via model_info safetensors metadata."""
    try:
        info = api.model_info(model_id)
        if info.safetensors:
            return getattr(info.safetensors, "total", 0) or 0
    except Exception:
        log.warning("Could not fetch param count for %s", model_id)
    return 0


def extract_architecture(config: dict | None) -> dict:
    """Extract architecture fields from a model's config.json."""
    if config is None:
        return {}

    arch: dict = {}

    if architectures := config.get("architectures"):
        arch["architecture"] = architectures[0] if architectures else None

    for key in [
        "max_position_embeddings",
        "num_hidden_layers",
        "hidden_size",
        "num_key_value_heads",
        "num_attention_heads",
        "vocab_size",
        "intermediate_size",
    ]:
        if (val := config.get(key)) is not None:
            arch[key] = val

    # MoE fields
    if (experts := config.get("num_local_experts")) is not None:
        arch["num_local_experts"] = experts
        arch["num_experts_per_tok"] = config.get("num_experts_per_tok")

    # Sliding window (some models use this instead of max_position_embeddings)
    if (sw := config.get("sliding_window")) is not None:
        arch["sliding_window"] = sw

    return arch


def enrich_model(api: HfApi, model: dict, cards_dir: Path) -> dict:
    """Add architecture details, model card, and derived fields."""
    model_id = model["id"]

    cfg = fetch_config_json(model_id)
    arch = extract_architecture(cfg)
    model["architecture"] = arch

    # Fetch param count from model_info (more reliable than list_models)
    params_total = fetch_param_count(api, model_id)
    model["params_total"] = params_total
    params_b = params_total / 1e9 if params_total else None
    model["parameters_b"] = round(params_b, 2) if params_b else None

    # Detect capabilities from tags
    tags = set(model.get("tags", []))
    model["is_moe"] = arch.get("num_local_experts") is not None
    model["supports_vision"] = "vision" in tags or "image-text-to-text" in tags

    # Context length: prefer max_position_embeddings, fall back to sliding_window
    model["context_length"] = arch.get(
        "max_position_embeddings", arch.get("sliding_window")
    )

    # Fetch and save model card
    card_content = fetch_model_card(model_id)
    if card_content:
        card_path = save_model_card(model_id, card_content, cards_dir)
        model["model_card_path"] = str(card_path.relative_to(cards_dir.parent))
    else:
        model["model_card_path"] = None

    # Clean up: remove raw tags from output (bulky)
    del model["tags"]

    return model


def filter_by_params(models: list[dict], max_b: float) -> list[dict]:
    """Remove models that exceed the parameter budget."""
    filtered = []
    for m in models:
        params_b = m.get("parameters_b")
        if params_b is None:
            # Keep models where we can't determine size (will check manually)
            filtered.append(m)
        elif params_b <= max_b:
            filtered.append(m)
        else:
            log.info(
                "Excluding %s: %.1fB params exceeds %.0fB limit",
                m["id"],
                params_b,
                max_b,
            )
    return filtered


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Path to models.yaml config file",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path to output JSON file",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    api = HfApi()

    # Step 1: Discover models from HuggingFace
    models = discover_from_hf(api, config)

    # Step 2: Add pinned models
    existing_ids = {m["id"] for m in models}
    pinned = add_pinned_models(api, config, existing_ids)
    models.extend(pinned)

    # Step 3: Enrich with architecture details and download model cards
    cards_dir = args.output.parent / "model_cards"
    cards_dir.mkdir(parents=True, exist_ok=True)
    for i, model in enumerate(models):
        log.info("[%d/%d] Enriching %s", i + 1, len(models), model["id"])
        enrich_model(api, model, cards_dir)

    # Step 4: Filter by parameter count
    max_params = config.get("max_parameters_b", 200)
    models = filter_by_params(models, max_params)

    # Step 5: Clean up orphaned model cards
    kept_cards = {m["model_card_path"] for m in models if m.get("model_card_path")}
    for card_file in cards_dir.glob("*.md"):
        relative = str(card_file.relative_to(cards_dir.parent))
        if relative not in kept_cards:
            card_file.unlink()
            log.info("Removed orphaned card: %s", card_file.name)

    # Sort by downloads descending
    models.sort(key=lambda m: m.get("downloads_30d", 0), reverse=True)

    # Write output
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(models, f, indent=2)

    log.info("Wrote %d models to %s", len(models), args.output)

    # Print summary
    print(f"\n{'=' * 80}")
    print(f"Discovered {len(models)} models")
    print(f"{'=' * 80}")
    for m in models:
        params = f"{m['parameters_b']:.1f}B" if m.get("parameters_b") else "???"
        ctx = (
            f"{m.get('context_length', '???'):,}"
            if m.get("context_length")
            else "???"
        )
        moe = " [MoE]" if m.get("is_moe") else ""
        vis = " [Vision]" if m.get("supports_vision") else ""
        src = " (pinned)" if m.get("source") == "pinned" else ""
        print(
            f"  {m['downloads_30d']:>12,} dl  {params:>8s}  ctx={ctx:>9s}"
            f"  {m['id']}{moe}{vis}{src}"
        )


if __name__ == "__main__":
    sys.exit(main() or 0)
