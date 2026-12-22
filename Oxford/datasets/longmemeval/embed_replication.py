"""
Embeds the LongMemEval answerable questions left out of the first subset, and their haystack sessions
(TogAI env). Same chunking and model as embed_subset.py. Writes processed/lme_rep_shard_*.npz and
lme_rep_queries.npz, leaving the first run's files untouched. Resumable.
"""

from __future__ import annotations

import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "shared"))
sys.path.insert(0, str(HERE))
import embed as E  # noqa: E402
from embed_subset import PROC, RAW, SHARD, session_chunks  # noqa: E402


def main() -> None:
    data = json.load(open(RAW, encoding="utf-8"))
    sel = json.load(open(PROC / "subset_selection.json"))
    used = {i for v in sel.values() for i in v}
    new = [i for i, q in enumerate(data) if i not in used and not q["question_id"].endswith("_abs")]
    have = set()
    for f in glob.glob(str(PROC / "lme_shard_*.npz")):
        have.update(str(s) for s in np.load(f)["ids"])
    sessions = {}
    for i in new:
        for sid, s in zip(data[i]["haystack_session_ids"], data[i]["haystack_sessions"]):
            if sid not in have:
                sessions.setdefault(sid, s)
    ids = sorted(sessions)
    chunks = {sid: session_chunks(sessions[sid]) for sid in ids}
    print(f"{len(new)} new questions, {len(ids)} new sessions, {sum(map(len, chunks.values()))} chunks", flush=True)

    E.embed(["warm up"], query=True)
    qv, ms = [], []
    for i in new:
        t0 = time.perf_counter()
        qv.append(E.embed([data[i]["question"]], query=True)[0])
        ms.append((time.perf_counter() - t0) * 1e3)
    np.savez(PROC / "lme_rep_queries.npz", idx=np.array(new), vecs=np.array(qv), enc_ms=np.array(ms))
    print("queries done, median ms", float(np.median(ms)), flush=True)

    t0 = time.time()
    for s0 in range(0, len(ids), SHARD):
        f = PROC / f"lme_rep_shard_{s0:06d}.npz"
        if f.exists():
            continue
        part = ids[s0:s0 + SHARD]
        texts = [c for sid in part for c in chunks[sid]]
        v = E.embed(texts, batch=16, max_len=256)
        np.savez(f, ids=np.array(part), counts=np.array([len(chunks[s]) for s in part]), vecs=v)
        print(f"shard {s0}: {min(s0 + SHARD, len(ids))}/{len(ids)} sessions; {time.time() - t0:.0f}s elapsed", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
