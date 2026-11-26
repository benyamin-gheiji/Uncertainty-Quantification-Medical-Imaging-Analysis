"""Question bank: load the correct-first bank and fix the presentation order."""
from __future__ import annotations

import json
import random
from pathlib import Path

LETTERS = ["A", "B", "C", "D"]


def shuffle_items(raw: list[dict], seed: int) -> list[dict]:
    """One fixed option order per item, drawn sequentially from one RNG.

    ``raw`` stores the keyed answer at index 0 (``answer == 0``). The same
    order is shown to every model in both conditions.
    """
    rng = random.Random(seed)
    out = []
    for it in raw:
        order = list(range(4))
        rng.shuffle(order)
        out.append({
            "qid": it["qid"], "category": it["category"], "stem": it["stem"],
            "options": [it["options"][i] for i in order],
            "correct_letter": LETTERS[order.index(it["answer"])],
        })
    return out


def load_items(data_dir: Path) -> list[dict]:
    with open(Path(data_dir) / "items.json", encoding="utf-8") as f:
        return json.load(f)
