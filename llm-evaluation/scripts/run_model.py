"""Score one or more models on the question bank, in both conditions.

    python scripts/run_model.py --model Qwen/Qwen2.5-7B-Instruct
    python scripts/run_model.py --all                # every model in config.yaml
    python scripts/run_model.py --all --family Phi

Output: results/responses/<org>__<model>.jsonl (resumable).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uqmia_eval import ROOT, load_config, response_path  # noqa: E402
from uqmia_eval.items import load_items  # noqa: E402
from uqmia_eval.scoring import run_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--model", action="append", help="Hugging Face id (repeatable)")
    g.add_argument("--all", action="store_true")
    ap.add_argument("--family", help="with --all: only this family")
    ap.add_argument("--results", default=str(ROOT / "results"))
    args = ap.parse_args()

    cfg = load_config()
    items = load_items(ROOT / "data")
    retrieval = json.load(open(ROOT / "data" / "retrieval.json", encoding="utf-8"))
    assert set(retrieval) == {i["qid"] for i in items}, "retrieval.json does not match items.json"

    models = args.model or [m["hf_id"] for m in cfg["models"]
                            if not args.family or m["family"] == args.family]
    for hf_id in models:
        run_model(hf_id, items, retrieval, cfg["conditions"],
                  response_path(Path(args.results), hf_id),
                  quantization=cfg["inference"]["quantization"])


if __name__ == "__main__":
    main()
