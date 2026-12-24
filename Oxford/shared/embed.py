"""
Dense embeddings for the Oxford experiments (run with the TogAI conda environment:
torch 2.5 CPU, transformers 4.45, faiss 1.9).

Model: BAAI/bge-small-en-v1.5 (33M parameters, 384 dimensions, MIT licence), CLS pooling, L2-normalised.
Queries get the model's retrieval instruction; passages do not. Nothing is fine-tuned.
Vectors are cached on disk so each text is embedded once.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DEVICE = os.environ.get("MPCS_DEVICE", "cpu")  # "cuda" on the HPC; reported latencies are CPU only
_tok = _mod = None


def _load(threads: int = 8):
    global _tok, _mod
    if _mod is None:
        import torch
        from transformers import AutoModel, AutoTokenizer
        torch.set_num_threads(threads)
        _tok = AutoTokenizer.from_pretrained(MODEL)
        _mod = AutoModel.from_pretrained(MODEL).eval().to(DEVICE)
    return _tok, _mod


def embed(texts: list[str], query: bool = False, batch: int = 64, max_len: int = 256, threads: int = 8,
          log_every: int = 0) -> np.ndarray:
    import torch
    tok, mod = _load(threads)
    if query:
        texts = [QUERY_PREFIX + t for t in texts]
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), mod.config.hidden_size), dtype=np.float32)
    t0 = time.time()
    with torch.inference_mode():
        for bi, s in enumerate(range(0, len(texts), batch)):
            idx = order[s:s + batch]
            enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(DEVICE)
            v = mod(**enc).last_hidden_state[:, 0]
            v = torch.nn.functional.normalize(v, dim=-1)
            out[idx] = v.cpu().numpy()
            if log_every and bi % log_every == 0:
                print(f"  embedded {min(s + batch, len(texts))}/{len(texts)} in {time.time() - t0:.0f}s", flush=True)
    return out


def chunk_text(turns: list[str], max_words: int = 170, max_chunks: int = 12) -> list[str]:
    """Greedy chunks of whole turns of about max_words words; a long turn is split by words."""
    chunks, cur, n = [], [], 0
    for t in turns:
        w = t.split()
        while len(w) > max_words:
            if cur:
                chunks.append(" ".join(cur)); cur, n = [], 0
            chunks.append(" ".join(w[:max_words])); w = w[max_words:]
        if n + len(w) > max_words and cur:
            chunks.append(" ".join(cur)); cur, n = [], 0
        cur.append(" ".join(w)); n += len(w)
    if cur:
        chunks.append(" ".join(cur))
    return chunks[:max_chunks]
