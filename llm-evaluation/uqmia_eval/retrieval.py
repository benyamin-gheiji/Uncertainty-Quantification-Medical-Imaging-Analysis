"""Tutorial corpus, heading-aware chunking, embedding and top-k retrieval.

Retrieval is computed once for all items and cached in ``data/retrieval.json``
so every model receives identical context. The published results use the
cached file shipped in this repository.
"""
from __future__ import annotations

import re
from pathlib import Path


# ------------------------------------------------------------------ corpus
def notebook_to_text(path: Path) -> str:
    """Markdown cells verbatim (images removed); code cells as fenced blocks."""
    import nbformat
    nb = nbformat.read(str(path), as_version=4)
    parts = []
    for cell in nb.cells:
        src = (cell.get("source") or "").strip()
        if not src:
            continue
        if cell.cell_type == "markdown":
            src = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", src)
            src = re.sub(r"<img[^>]*>", "", src)
            parts.append(src)
        elif cell.cell_type == "code":
            parts.append("```python\n" + src + "\n```")
    return "\n\n".join(parts)


def session_number(path: Path) -> int:
    m = re.search(r"session\s*0*(\d+)", str(path), flags=re.I)
    return int(m.group(1)) if m else -1


def load_tutorial(tutorial_dir: Path) -> list[dict]:
    docs = []
    paths = [p for p in Path(tutorial_dir).rglob("*.ipynb")
             if ".ipynb_checkpoints" not in str(p) and session_number(p) > 0]
    for p in sorted(paths, key=lambda p: (session_number(p), p.name)):
        text = notebook_to_text(p)
        if len(text) >= 200:
            docs.append({"session": session_number(p), "file": p.name, "text": text})
    return docs


# --------------------------------------------------------------- chunking
def split_structural(text: str) -> list[str]:
    """Split at Markdown headings (levels 1-4) so no chunk straddles sections."""
    parts, buf = [], []
    for line in text.split("\n"):
        if re.match(r"^#{1,4}\s", line) and buf:
            parts.append("\n".join(buf))
            buf = []
        buf.append(line)
    if buf:
        parts.append("\n".join(buf))
    return [p for p in parts if p.strip()]


def pack(units: list[str], ntok, size: int, overlap_units: int = 1, min_tokens: int = 50) -> list[str]:
    """Greedily pack structural units into chunks of about ``size`` tokens.

    Units larger than ``size`` are split at sentence boundaries. The last
    ``overlap_units`` units of each chunk are repeated at the start of the next.
    """
    out, cur, cur_n = [], [], 0

    def flush():
        nonlocal cur, cur_n
        if cur:
            out.append("\n".join(cur))
            cur = cur[-overlap_units:] if overlap_units else []
            cur_n = sum(ntok(x) for x in cur)

    for u in units:
        n = ntok(u)
        pieces = re.split(r"(?<=[.!?])\s+", u) if n > size else [u]
        for s in pieces:
            sn = ntok(s) if len(pieces) > 1 else n
            if cur_n + sn > size and cur:
                flush()
            cur.append(s)
            cur_n += sn
    if cur:
        out.append("\n".join(cur))
    return [c for c in out if ntok(c) >= min_tokens]


def build_chunks(docs: list[dict], embed_model: str, size: int, overlap_units: int) -> list[dict]:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(embed_model)

    def ntok(t):
        return len(tok.encode(t, add_special_tokens=False))

    chunks = []
    for d in docs:
        for i, c in enumerate(pack(split_structural(d["text"]), ntok, size, overlap_units)):
            chunks.append({"chunk_id": f"s{d['session']}_c{i}", "session": d["session"],
                           "file": d["file"], "text": c})
    return chunks


# -------------------------------------------------------------- retrieval
def build_retrieval(items: list[dict], chunks: list[dict], embed_model: str,
                    query_prefix: str, top_k: int) -> dict:
    """Top-k chunks per item. Inner product on L2-normalised embeddings (cosine).
    The BGE instruction prefix is applied to queries only, not to passages."""
    import faiss
    import torch
    from sentence_transformers import SentenceTransformer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    emb = SentenceTransformer(embed_model, device=dev)
    pv = emb.encode([c["text"] for c in chunks], batch_size=32,
                    normalize_embeddings=True, show_progress_bar=True).astype("float32")
    index = faiss.IndexFlatIP(pv.shape[1])
    index.add(pv)

    out = {}
    for it in items:
        q = query_prefix + it["stem"] + " " + " ".join(it["options"])
        qv = emb.encode([q], normalize_embeddings=True).astype("float32")
        sc, ix = index.search(qv, top_k)
        out[it["qid"]] = [{"chunk_id": chunks[int(i)]["chunk_id"], "session": chunks[int(i)]["session"],
                           "score": float(s), "text": chunks[int(i)]["text"]}
                          for s, i in zip(sc[0], ix[0])]
    return out
