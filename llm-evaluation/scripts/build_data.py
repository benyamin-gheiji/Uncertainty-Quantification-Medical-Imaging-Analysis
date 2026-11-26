"""Rebuild data/items.json and (optionally) data/retrieval.json.

    python scripts/build_data.py                     # items only (checks against the shipped file)
    python scripts/build_data.py --tutorial ..       # also rebuild retrieval from a tutorial checkout

items.json is fully determined by data/question_bank.json and the seed in
config.yaml. retrieval.json depends on the tutorial notebooks as they were
when the evaluation was run; the shipped file is the record of the exact
passages every model received, so a rebuild against a later version of the
tutorial is written to a separate file and not used unless you rename it.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uqmia_eval import ROOT, load_config  # noqa: E402
from uqmia_eval.items import shuffle_items  # noqa: E402
from uqmia_eval import retrieval as R  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tutorial", help="path to a checkout of the tutorial repository")
    args = ap.parse_args()
    cfg = load_config()
    data = ROOT / "data"

    raw = json.load(open(data / "question_bank.json", encoding="utf-8"))
    items = shuffle_items(raw, cfg["items"]["shuffle_seed"])
    shipped = data / "items.json"
    if shipped.exists():
        same = json.load(open(shipped, encoding="utf-8")) == items
        print("items.json reproduced exactly" if same else "WARNING: items differ from shipped items.json")
    else:
        json.dump(items, open(shipped, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    if args.tutorial:
        rc = cfg["retrieval"]
        docs = R.load_tutorial(Path(args.tutorial))
        chunks = R.build_chunks(docs, rc["embed_model"], rc["chunk_tokens"], rc["chunk_overlap_units"])
        print(f"{len(docs)} notebooks, {len(chunks)} chunks")
        ret = R.build_retrieval(items, chunks, rc["embed_model"], rc["query_prefix"], rc["top_k"])
        out = data / "retrieval.rebuilt.json"
        json.dump(ret, open(out, "w", encoding="utf-8"))
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
