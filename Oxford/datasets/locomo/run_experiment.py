"""
LoCoMo: long-term conversational memory, 10 two-person conversations (~590 turns each),
1,986 questions with the evidence turns annotated. CC BY-NC 4.0 (non-commercial).

Question: can a concept-graph memory with an MPCS fast/slow route fetch the evidence turns
as well as exhaustive lexical scoring, faster and with a visible trace?

Run:  python Oxford/datasets/locomo/run_experiment.py
Outputs: results/locomo_results.json, results/LOCOMO_RESULTS.md, figures/
Memories are turns; gold = the annotated evidence turns. Tuning uses 3 conversations chosen
with a fixed seed; everything reported is on the other 7.
"""

from __future__ import annotations

import json
import re
import sys
import time
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "shared"))
import bench as B  # noqa: E402
import memlib as M  # noqa: E402

RAW = HERE / "raw" / "locomo10.json"
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
CATS = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}
SEED = 0


def day(s: str) -> float:
    m = re.search(r"(\d{1,2}) (\w+),? (\d{4})", s)
    return float(datetime.strptime(" ".join(m.groups()), "%d %B %Y").toordinal()) if m else float("nan")


def build_task(conv: dict):
    c = conv["conversation"]
    ids, texts, times = [], [], []
    k = 1
    while f"session_{k}" in c:
        t = day(c.get(f"session_{k}_date_time", ""))
        for turn in c[f"session_{k}"]:
            ids.append(turn["dia_id"])
            texts.append(f"{turn['speaker']}: {turn['text']}")
            times.append(t)
        k += 1
    corpus = M.Corpus(ids, texts, np.array(times, dtype=np.float32)).with_vad()
    ix = M.Index(corpus)
    now = float(np.nanmax(corpus.times))
    queries = []
    for q in conv["qa"]:
        gold = set(re.findall(r"D\d+:\d+", " ".join(q.get("evidence", []))))
        gold &= set(ids)
        if not gold:
            continue
        v = M.text_vad(M.tokens(q["question"]))
        queries.append({"text": q["question"], "gold": gold, "now": now, "qvad": v[:3],
                        "cat": CATS[q["category"]], "answerable": q["category"] != 5})
    return ix, queries


def main() -> None:
    t0 = time.time()
    data = json.load(open(RAW, encoding="utf-8"))
    tasks = [build_task(c) for c in data]
    rng = np.random.default_rng(SEED)
    tune_idx = sorted(rng.choice(len(tasks), size=3, replace=False).tolist())
    test_idx = [i for i in range(len(tasks)) if i not in tune_idx]
    tune_tasks = [tasks[i] for i in tune_idx]
    test_tasks = [tasks[i] for i in test_idx]
    info = {
        "conversations": len(tasks), "tuning_conversations": tune_idx, "test_conversations": test_idx,
        "memories_per_conversation": [t[0].N for t in tasks],
        "questions_test": sum(len(t[1]) for t in test_tasks), "questions_tune": sum(len(t[1]) for t in tune_tasks),
        "index_build_s_median": float(np.median([t[0].build_s for t in tasks])),
        "vad_source": "NRC-VAD-Lexicon-v2.txt",
    }
    print(info)
    base = M.Params(k=10)
    params, tune_rec = B.tune(tune_tasks, base)
    for t in tasks:  # build the concept graph once, outside any timed query
        t[0].neighbours("x")

    test_ans = [(ix, [q for q in qs if q["answerable"]]) for ix, qs in test_tasks]
    runs = {
        "bm25_exact": (params, "exact"),
        "kg_reflex": (params, "reflex"),
        "kg_deliberate": (params, "deliberate"),
        "mpcs": (params, "mpcs"),
    }
    ablations = {
        "mpcs_no_kg_expansion": replace(params, use_kg_expansion=False, expand=0),
        "mpcs_no_routing": replace(params, use_routing=False),
        "mpcs_no_recency": replace(params, recency_w=0.0),
        "mpcs_no_vad": replace(params, vad_w=0.0),
        "mpcs_plus_recency_0.2": replace(params, recency_w=0.2),
        "mpcs_plus_vad_0.2": replace(params, vad_w=0.2),
    }
    results = {"info": info, "tuned_params": asdict(params), "tuning": tune_rec, "systems": {}, "ablations": {},
               "by_category": {}, "paired": {}}
    raw_rows = {}
    for name, (p, system) in runs.items():
        rows = B.run(test_ans, p, system)
        raw_rows[name] = rows
        results["systems"][name] = B.summarize(rows)
        print(name, {k: results["systems"][name][k] for k in ("recall@10", "latency_ms_median", "reflex_share")})
    for name, p in ablations.items():
        rows = B.run(test_ans, p, "mpcs")
        raw_rows[name] = rows
        results["ablations"][name] = B.summarize(rows)
    for name in ("bm25_exact", "kg_deliberate", "mpcs"):
        results["by_category"][name] = {
            c: {"n": sum(r["cat"] == c for r in raw_rows[name]),
                "recall@10": float(B.mean(raw_rows[name], "recall@10", lambda r, c=c: r["cat"] == c)),
                "hit@10": float(B.mean(raw_rows[name], "hit@10", lambda r, c=c: r["cat"] == c))}
            for c in CATS.values() if c != "adversarial"}
    results["paired"]["mpcs_vs_bm25_recall@10"] = M.paired_boot(
        [r["recall@10"] for r in raw_rows["mpcs"]], [r["recall@10"] for r in raw_rows["bm25_exact"]])
    results["paired"]["mpcs_vs_deliberate_recall@10"] = M.paired_boot(
        [r["recall@10"] for r in raw_rows["mpcs"]], [r["recall@10"] for r in raw_rows["kg_deliberate"]])
    results["paired"]["kg_deliberate_vs_bm25_recall@10"] = M.paired_boot(
        [r["recall@10"] for r in raw_rows["kg_deliberate"]], [r["recall@10"] for r in raw_rows["bm25_exact"]])

    # hold-back probe: can top-1 coverage tell evidence-backed questions from adversarial ones?
    rows_all = B.run(test_tasks, params, "mpcs")
    pos = [r["coverage"] for r in rows_all if r["answerable"]]
    neg = [r["coverage"] for r in rows_all if not r["answerable"]]
    results["adversarial_probe"] = {
        "n_answerable": len(pos), "n_adversarial": len(neg),
        "auroc_coverage_answerable_vs_adversarial": M.auroc(np.array(pos), np.array(neg)),
        "note": "LoCoMo's adversarial questions name the wrong speaker for a real event; the 'evidence' "
                "turn exists, so this probes mis-attribution, not missing memory.",
    }
    results["runtime_s"] = round(time.time() - t0, 1)
    json.dump(results, open(OUT / "locomo_results.json", "w", encoding="utf-8"), indent=1)
    print("saved", results["runtime_s"], "s")


if __name__ == "__main__":
    main()
