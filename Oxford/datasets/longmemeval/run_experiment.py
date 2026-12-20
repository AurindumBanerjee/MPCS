"""
LongMemEval-S (cleaned): 500 questions, each over its own haystack of ~48 chat sessions
(~115k tokens), with the evidence sessions annotated; 30 questions are abstention questions
whose information is absent. MIT licence.

Two experiments
  A. Retrieval quality per question haystack (memories = sessions; gold = answer sessions).
     Tuning on 100 questions (fixed seed), reported on the other 400.
  B. Scaling: one pooled memory of up to all 19,195 unique sessions; query latency and recall
     of every system as the memory grows. This is where a faster path could matter.

Run:  python Oxford/datasets/longmemeval/run_experiment.py
"""

from __future__ import annotations

import gc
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

RAW = HERE / "raw" / "longmemeval_s_cleaned.json"
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
SEED = 0
TOK_CACHE: dict[str, list[str]] = {}


def day(s: str) -> float:
    m = re.match(r"(\d{4})/(\d{2})/(\d{2})", s)
    return float(datetime(int(m[1]), int(m[2]), int(m[3])).toordinal()) if m else float("nan")


def session_tokens(sid: str, sess: list[dict]) -> list[str]:
    if sid not in TOK_CACHE:
        TOK_CACHE[sid] = M.tokens(" ".join(f"{t['role']}: {t['content']}" for t in sess))
    return TOK_CACHE[sid]


def build_task(q: dict):
    ids = q["haystack_session_ids"]
    toks = [session_tokens(i, s) for i, s in zip(ids, q["haystack_sessions"])]
    times = np.array([day(d) for d in q["haystack_dates"]], dtype=np.float32)
    corpus = M.Corpus(list(ids), [""] * len(ids), times, toks).with_vad()
    ix = M.Index(corpus)
    qt = M.tokens(q["question"])
    query = {"text": q["question"], "gold": set(q["answer_session_ids"]) & set(ids), "now": day(q["question_date"]),
             "qvad": M.text_vad(qt)[:3], "cat": q["question_type"], "answerable": not q["question_id"].endswith("_abs")}
    return ix, [query]


def main() -> None:
    t0 = time.time()
    data = json.load(open(RAW, encoding="utf-8"))
    n = len(data)
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(n)
    tune_idx = set(perm[:100].tolist())
    tasks = [build_task(q) for q in data]
    print("built", n, "tasks in", round(time.time() - t0), "s")
    tune_tasks = [tasks[i] for i in range(n) if i in tune_idx]
    test_tasks = [tasks[i] for i in range(n) if i not in tune_idx]
    test_ans = [(ix, [q for q in qs if q["answerable"]]) for ix, qs in test_tasks]
    test_ans = [t for t in test_ans if t[1]]
    info = {"questions": n, "tuning": len(tune_tasks), "test": len(test_tasks), "test_answerable": len(test_ans),
            "test_abstention": len(test_tasks) - len(test_ans),
            "sessions_per_haystack_mean": float(np.mean([t[0].N for t in tasks])), "vad_source": "NRC-VAD-Lexicon-v2.txt"}
    print(info)
    params, tune_rec = B.tune([t for t in tune_tasks if t[1][0]["answerable"]], M.Params(k=10))
    for ix, _ in tasks:
        ix.neighbours("x")

    runs = {"bm25_exact": "exact", "kg_reflex": "reflex", "kg_deliberate": "deliberate", "mpcs": "mpcs"}
    ablations = {
        "mpcs_no_kg_expansion": replace(params, use_kg_expansion=False, expand=0),
        "mpcs_no_routing": replace(params, use_routing=False),
        "mpcs_no_recency": replace(params, recency_w=0.0),
        "mpcs_no_vad": replace(params, vad_w=0.0),
        "mpcs_plus_recency_0.2": replace(params, recency_w=0.2),
        "mpcs_plus_vad_0.2": replace(params, vad_w=0.2),
    }
    res = {"info": info, "tuned_params": asdict(params), "tuning": tune_rec, "systems": {}, "ablations": {},
           "by_type": {}, "paired": {}}
    raw = {}
    for name, system in runs.items():
        raw[name] = B.run(test_ans, params, system)
        res["systems"][name] = B.summarize(raw[name])
        print(name, round(res["systems"][name]["recall@10"][0], 3), round(res["systems"][name]["latency_ms_median"], 3))
    for name, p in ablations.items():
        rows = B.run(test_ans, p, "mpcs")
        raw[name] = rows
        res["ablations"][name] = B.summarize(rows)
    types = sorted({r["cat"] for r in raw["mpcs"]})
    for name in ("bm25_exact", "kg_deliberate", "mpcs"):
        res["by_type"][name] = {t: {"n": sum(r["cat"] == t for r in raw[name]),
                                    "recall@10": float(B.mean(raw[name], "recall@10", lambda r, t=t: r["cat"] == t))}
                                for t in types}
    f = lambda a: [r["recall@10"] for r in raw[a]]  # noqa: E731
    res["paired"] = {"mpcs_vs_bm25": M.paired_boot(f("mpcs"), f("bm25_exact")),
                     "mpcs_vs_deliberate": M.paired_boot(f("mpcs"), f("kg_deliberate")),
                     "deliberate_vs_bm25": M.paired_boot(f("kg_deliberate"), f("bm25_exact"))}
    allrows = B.run(test_tasks, params, "mpcs")
    pos = [r["coverage"] for r in allrows if r["answerable"]]
    neg = [r["coverage"] for r in allrows if not r["answerable"]]
    res["abstention_probe"] = {"n_answerable": len(pos), "n_abstention": len(neg),
                               "auroc_coverage_answerable_vs_abstention": M.auroc(np.array(pos), np.array(neg)),
                               "median_coverage_answerable": float(np.median(pos)),
                               "median_coverage_abstention": float(np.median(neg))}
    print("abstention probe", res["abstention_probe"])
    del tasks, tune_tasks, test_tasks, test_ans
    gc.collect()

    # ---- B. scaling over one pooled memory ------------------------------------
    pool: dict[str, tuple[list[str], float]] = {}
    for q in data:
        for sid, s, d in zip(q["haystack_session_ids"], q["haystack_sessions"], q["haystack_dates"]):
            if sid not in pool:
                pool[sid] = (session_tokens(sid, s), day(d))
    pool_ids = sorted(pool)
    probe = [q for q in data if not q["question_id"].endswith("_abs")]
    pick = np.random.default_rng(SEED + 1).choice(len(probe), size=250, replace=False)
    sel = [probe[i] for i in pick[:150]]           # evaluation queries
    sel_tune = [probe[i] for i in pick[150:]]      # disjoint queries used only to re-tune the routing margin per size
    gold_all = sorted({g for q in sel + sel_tune for g in q["answer_session_ids"]})
    others = [i for i in pool_ids if i not in set(gold_all)]
    others = [others[i] for i in np.random.default_rng(SEED + 2).permutation(len(others))]
    scale = {"queries": len(sel), "sizes": {}}
    for size in (1000, 2000, 5000, 10000, len(pool_ids)):
        ids = sorted(set(gold_all) | set(others[: max(0, size - len(gold_all))]))
        t1 = time.perf_counter()
        corpus = M.Corpus(ids, [""] * len(ids), np.array([pool[i][1] for i in ids], dtype=np.float32),
                          [pool[i][0] for i in ids]).with_vad()
        ix = M.Index(corpus)
        build_s = ix.build_s
        t2 = time.perf_counter()
        ix.neighbours("x")
        graph_s = time.perf_counter() - t2
        queries = [{"text": q["question"], "gold": set(q["answer_session_ids"]), "now": day(q["question_date"]),
                    "qvad": M.text_vad(M.tokens(q["question"]))[:3], "cat": q["question_type"], "answerable": True}
                   for q in sel]
        entry = {"memories": ix.N, "index_build_s": round(build_s, 2), "concept_graph_build_s": round(graph_s, 2),
                 "systems": {}}
        for name, system in runs.items():
            rows = B.run([(ix, queries)], params, system)
            entry["systems"][name] = B.summarize(rows)
        # the router's margin depends on how crowded memory is: re-tune it at this size on disjoint queries
        tq = [{"text": q["question"], "gold": set(q["answer_session_ids"]), "now": day(q["question_date"]),
               "qvad": M.text_vad(M.tokens(q["question"]))[:3], "cat": q["question_type"], "answerable": True}
              for q in sel_tune]
        target = B.mean(B.run([(ix, tq)], params, "deliberate"), "recall@10") - 0.01
        chosen = replace(params, margin_thr=0.5)
        for mt in (0.5, 0.35, 0.25, 0.15, 0.1, 0.05, 0.0):
            if B.mean(B.run([(ix, tq)], replace(params, margin_thr=mt), "mpcs"), "recall@10") >= target:
                chosen = replace(params, margin_thr=mt)
                break
        entry["retuned_margin_thr"] = chosen.margin_thr
        rows = B.run([(ix, queries)], chosen, "mpcs")
        entry["systems"]["mpcs_retuned_margin"] = B.summarize(rows)
        scale["sizes"][str(size)] = entry
        s = entry["systems"]
        print("N", ix.N, {k: (round(v["recall@10"][0], 3), round(v["latency_ms_median"], 2)) for k, v in s.items()})
        del ix, corpus
        gc.collect()
    res["scaling"] = scale
    res["runtime_s"] = round(time.time() - t0, 1)
    json.dump(res, open(OUT / "longmemeval_results.json", "w", encoding="utf-8"), indent=1)
    print("saved", res["runtime_s"], "s")


if __name__ == "__main__":
    main()
