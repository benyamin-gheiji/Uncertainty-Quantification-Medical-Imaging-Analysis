"""Prompting and logit-based answer scoring.

A model's answer is read from a single forward pass: the logits at the first
generated position for the tokens "A", "B", "C", "D" (taking the larger of the
with- and without-leading-space variants), softmaxed over those four. Nothing
is sampled, so the result is deterministic for a given model, prompt and
hardware/precision.
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path

LETTERS = ["A", "B", "C", "D"]

SYSTEM = ("You are answering multiple-choice questions about uncertainty "
          "quantification in machine learning for medical imaging. "
          "Reply with a single letter.")


def build_prompt(item: dict, condition: str, retrieval: dict | None = None) -> str:
    block = "\n".join(f"{L}. {o}" for L, o in zip(LETTERS, item["options"]))
    if condition == "tutorial":
        ctx = "\n\n---\n\n".join(h["text"] for h in retrieval[item["qid"]])
        return (f"Use the following excerpts from a tutorial to answer.\n\n"
                f"--- EXCERPTS ---\n{ctx}\n--- END EXCERPTS ---\n\n"
                f"Question: {item['stem']}\n\n{block}\n\n"
                f"Answer with one letter only.")
    if condition == "no_context":
        return f"Question: {item['stem']}\n\n{block}\n\nAnswer with one letter only."
    raise ValueError(condition)


# ---------------------------------------------------------------- model
def load_model(hf_id: str, quantization: str = "bitsandbytes-nf4"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    cc = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    dtype = torch.bfloat16 if cc[0] >= 8 else torch.float16
    kw = {"device_map": "auto", "torch_dtype": dtype}
    if quantization == "bitsandbytes-nf4":
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=dtype,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    elif quantization not in (None, "none"):
        raise ValueError(quantization)
    tok = AutoTokenizer.from_pretrained(hf_id)
    model = AutoModelForCausalLM.from_pretrained(hf_id, **kw).eval()
    return tok, model, str(dtype).replace("torch.", "")


def letter_token_ids(tok) -> dict[str, list[int]]:
    """First token of "A" and " A" (etc.); tokenizers differ in which a reply starts with."""
    ids = {}
    for L in LETTERS:
        cand = {tok.encode(f, add_special_tokens=False)[0] for f in (L, " " + L)
                if tok.encode(f, add_special_tokens=False)}
        ids[L] = sorted(cand)
    return ids


def _messages(body: str, system_ok: bool):
    if system_ok:
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": body}]
    return [{"role": "user", "content": SYSTEM + "\n\n" + body}]


def supports_system_role(tok) -> bool:
    try:
        tok.apply_chat_template(_messages("test", True), tokenize=False, add_generation_prompt=True)
        return True
    except Exception:
        return False


def score(tok, model, lids, body: str, system_ok: bool):
    import torch
    with torch.no_grad():
        text = tok.apply_chat_template(_messages(body, system_ok), tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        inp = tok(text, return_tensors="pt").to(model.device)
        logits = model(**inp).logits[0, -1].float()
        raw = torch.tensor([max(logits[i].item() for i in lids[L]) for L in LETTERS])
        probs = torch.softmax(raw, dim=-1).tolist()
    return LETTERS[max(range(4), key=probs.__getitem__)], dict(zip(LETTERS, probs))


# ------------------------------------------------------------------- run
def _done(path: Path) -> set:
    """Completed (condition, qid) pairs; drops a partial last line left by a crash."""
    if not path.exists():
        return set()
    lines = [l for l in path.read_bytes().split(b"\n") if l.strip()]
    try:
        json.loads(lines[-1]) if lines else None
    except ValueError:
        lines.pop()
        path.write_bytes(b"".join(l + b"\n" for l in lines))
    return {(r["condition"], r["qid"]) for r in map(json.loads, lines)}


def run_model(hf_id: str, items: list[dict], retrieval: dict, conditions: list[str],
              out_path: Path, quantization: str = "bitsandbytes-nf4", log=print):
    """Score every (condition, item) for one model, appending to a JSONL file.
    Resumes after interruption; completed pairs are skipped."""
    import torch

    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = _done(out_path)
    todo = [(c, it) for c in conditions for it in items if (c, it["qid"]) not in done]
    if not todo:
        log(f"[skip] {hf_id}: complete")
        return
    tok, model, dtype = load_model(hf_id, quantization)
    lids = letter_token_ids(tok)
    sys_ok = supports_system_role(tok)
    log(f"{hf_id}: {len(todo)} to score | dtype={dtype} | system role={'yes' if sys_ok else 'folded into user turn'}")

    # pre-flight: uniform letter probabilities mean the letter tokens are wrong
    _, p = score(tok, model, lids, build_prompt(items[0], "no_context"), sys_ok)
    if max(p.values()) - min(p.values()) < 1e-3:
        raise RuntimeError(f"{hf_id}: uniform letter probabilities, check letter tokens {lids}")

    with open(out_path, "a", encoding="utf-8") as f:
        for n, (cond, it) in enumerate(todo, 1):
            pred, probs = score(tok, model, lids, build_prompt(it, cond, retrieval), sys_ok)
            f.write(json.dumps({
                "model": hf_id, "condition": cond, "qid": it["qid"], "category": it["category"],
                "correct_letter": it["correct_letter"], "pred_letter": pred,
                "is_correct": int(pred == it["correct_letter"]),
                "p_pred": probs[pred], "p_correct": probs[it["correct_letter"]], "probs": probs,
            }) + "\n")
            f.flush()
            os.fsync(f.fileno())
            if n % 50 == 0 or n == len(todo):
                log(f"  {n}/{len(todo)}")
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
