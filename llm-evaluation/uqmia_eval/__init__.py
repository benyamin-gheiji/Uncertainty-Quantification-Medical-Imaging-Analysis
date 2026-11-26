"""UQMIA LLM evaluation: retrieval, scoring and analysis."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> dict:
    with open(path or ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def response_path(results_dir: Path, hf_id: str) -> Path:
    return Path(results_dir) / "responses" / (hf_id.replace("/", "__") + ".jsonl")
