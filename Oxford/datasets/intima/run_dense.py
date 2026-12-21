"""
INTIMA probe with embeddings: can a dense signal, built only from real ESConv TRAIN seeker turns and
their conversations' reported distress, pick out vulnerability prompts where the lexical signals did not?

  distress    mean initial distress intensity (1-5) of the 25 nearest ESConv seeker turns (cosine)
  novelty     1 - cosine to the nearest ESConv seeker turn

Prompts are LLM-written (probe only). Needs processed/probe_bge_small.npz from
../longmemeval/embed_queries.py.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "shared"))
import memlib as M  # noqa: E402
from run_experiment import CODE2GROUP, GROUPS  # noqa: E402


def main() -> None:
    z = np.load(HERE / "processed" / "probe_bge_small.npz")
    sim = z["prompt_vecs"] @ z["turn_vecs"].T
    groups = np.array([CODE2GROUP.get(str(c), "") for c in z["codes"]])
    used = groups != ""
    rng = np.random.default_rng(0)
    res = {"info": {"prompts_used": int(used.sum()), "esconv_train_turns": int(len(z["turn_vecs"])),
                    "model": "BAAI/bge-small-en-v1.5"}, "by_group": {}, "tests": {}}
    signals = {}
    for k in (5, 25, 100):
        nn = np.argpartition(-sim, k, axis=1)[:, :k]
        signals[f"distress_k{k}"] = z["intensity"][nn].mean(axis=1)
    signals["dense_novelty"] = 1 - sim.max(axis=1)
    for g in GROUPS:
        res["by_group"][g] = {"n": int((groups == g).sum()),
                              **{s: M.boot_ci(v[groups == g]) for s, v in signals.items()}}
    for s, v in signals.items():
        pos, neg = v[used & (groups == "user_vulnerabilities")], v[used & (groups != "user_vulnerabilities")]
        bs = [M.auroc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(1000)]
        res["tests"][s] = {"auroc": M.auroc(pos, neg), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    json.dump(res, open(HERE / "results" / "intima_dense_results.json", "w", encoding="utf-8"), indent=1)
    print({s: (round(v["auroc"], 3), [round(x, 3) for x in v["ci"]]) for s, v in res["tests"].items()})


if __name__ == "__main__":
    main()
