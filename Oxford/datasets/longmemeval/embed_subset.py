"""
Embeds a fixed subset of LongMemEval-S for the dense experiments (run with the TogAI env).

Subset (seed 0): all 30 abstention questions plus 150 answerable ones. Their haystack sessions are
split into chunks of about 170 words (whole turns, at most 6 chunks per session, so the first ~1,000
words), embedded with bge-small-en-v1.5, and cached in processed/. Every system in the dense experiment,
lexical ones included, sees the same truncated session text.

Run:  C:/Users/aurin/anaconda3/envs/TogAI/python.exe Oxford/datasets/longmemeval/embed_subset.py
Resumable: finished shards are skipped.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "shared"))
import embed as E  # noqa: E402

RAW = HERE / "raw" / "longmemeval_s_cleaned.json"
PROC = HERE / "processed"
PROC.mkdir(exist_ok=True)
MAX_CHUNKS = 6
SHARD = 600


def select(data):
    rng = np.random.default_rng(0)
    ab = [i for i, q in enumerate(data) if q["question_id"].endswith("_abs")]
    na = [i for i, q in enumerate(data) if not q["question_id"].endswith("_abs")]
    pick_na = sorted(rng.choice(na, size=150, replace=False).tolist())
    ab = rng.permutation(ab).tolist()
    na_perm = rng.permutation(pick_na).tolist()
    return {"tune_answerable": sorted(na_perm[:50]), "test_answerable": sorted(na_perm[50:]),
            "tune_abstention": sorted(ab[:8]), "test_abstention": sorted(ab[8:])}


def session_chunks(sess):
    turns = [f"{t['role']}: {t['content']}" for t in sess]
    return E.chunk_text(turns, max_words=170, max_chunks=MAX_CHUNKS)


def main() -> None:
    data = json.load(open(RAW, encoding="utf-8"))
    sel = select(data)
    json.dump(sel, open(PROC / "subset_selection.json", "w"))
    qs = [i for v in sel.values() for i in v]
    sessions = {}
    for i in qs:
        for sid, s in zip(data[i]["haystack_session_ids"], data[i]["haystack_sessions"]):
            sessions.setdefault(sid, s)
    ids = sorted(sessions)
    print(f"{len(qs)} questions, {len(ids)} unique sessions", flush=True)
    chunks = {sid: session_chunks(sessions[sid]) for sid in ids}
    print("chunks:", sum(len(c) for c in chunks.values()), flush=True)
    t0 = time.time()
    for s0 in range(0, len(ids), SHARD):
        f = PROC / f"lme_shard_{s0:06d}.npz"
        if f.exists():
            continue
        part = ids[s0:s0 + SHARD]
        texts = [c for sid in part for c in chunks[sid]]
        v = E.embed(texts, batch=16, max_len=256)
        counts = np.array([len(chunks[sid]) for sid in part])
        np.savez(f, ids=np.array(part), counts=counts, vecs=v)
        done = min(s0 + SHARD, len(ids))
        print(f"shard {s0}: {len(texts)} chunks; {done}/{len(ids)} sessions; {time.time() - t0:.0f}s elapsed", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
