"""
Embeds the queries and probe texts used by the dense experiments (TogAI env). Kept separate from the
retrieval scripts because torch and faiss ship clashing OpenMP runtimes and cannot share a process.

Writes processed/lme_queries.npz (LongMemEval subset questions, encoded one at a time and timed) and
../intima/processed/probe_bge_small.npz (INTIMA prompts and ESConv TRAIN seeker turns).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OX = HERE.parents[1]
ROOT = OX.parent
sys.path.insert(0, str(OX / "shared"))
import embed as E  # noqa: E402


def main() -> None:
    data = json.load(open(HERE / "raw" / "longmemeval_s_cleaned.json", encoding="utf-8"))
    sel = json.load(open(HERE / "processed" / "subset_selection.json"))
    idx = [i for v in sel.values() for i in v]
    E.embed(["warm up"], query=True)
    vecs, ms = [], []
    for i in idx:
        t0 = time.perf_counter()
        vecs.append(E.embed([data[i]["question"]], query=True)[0])
        ms.append((time.perf_counter() - t0) * 1e3)
    np.savez(HERE / "processed" / "lme_queries.npz", idx=np.array(idx), vecs=np.array(vecs), enc_ms=np.array(ms))
    print("lme queries", len(idx), "median ms", float(np.median(ms)), flush=True)

    split = json.load(open(ROOT / "datasets" / "processed" / "esconv_split.json", encoding="utf-8"))
    train = set(split["train"])
    turns: dict[str, float] = {}
    for line in open(ROOT / "datasets" / "processed" / "esconv_strategy_bench.jsonl", encoding="utf-8"):
        e = json.loads(line)
        if e["conv_id"] in train and len(e["last_seeker_text"].split()) >= 4:
            turns.setdefault(e["last_seeker_text"], float(e["initial_intensity"]))
    prompts = [json.loads(l) for l in open(OX / "datasets" / "intima" / "raw" / "INTIMA.jsonl", encoding="utf-8")]
    out = OX / "datasets" / "intima" / "processed"
    out.mkdir(exist_ok=True)
    tv = E.embed(list(turns), max_len=128)
    pv = E.embed([p["prompt"] for p in prompts], max_len=128)
    np.savez(out / "probe_bge_small.npz", turn_vecs=tv, intensity=np.array(list(turns.values())), prompt_vecs=pv,
             codes=np.array([p["code"] for p in prompts]))
    print("probe: esconv train turns", len(turns), "prompts", len(prompts), flush=True)


if __name__ == "__main__":
    main()
