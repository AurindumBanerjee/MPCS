"""Evaluation helpers shared by the LoCoMo and LongMemEval retrieval experiments."""

from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np

import memlib as M

KS = (5, 10)


def run(task_list, params: M.Params, system: str, with_vad: bool = False, progress=None):
    """Run one system over a list of tasks. A task is (Index, [query dict]).
    Query dict: text, gold (set of memory ids), now (days or None), qvad (or None), cat, answerable."""
    rows = []
    for ix, queries in task_list:
        r = M.Retriever(ix, params)
        fn = {"exact": r.exact, "reflex": r.reflex, "deliberate": r.deliberate, "mpcs": r.mpcs}[system]
        for q in queries:
            res = fn(q["text"], q.get("now"), q.get("qvad"))
            ids = ix.c.ids
            row = {
                "cat": q.get("cat"), "answerable": q.get("answerable", True),
                "path": res.path, "latency_ms": res.latency_ms, "coverage": res.coverage,
                "novelty": res.novelty, "held_back": res.held_back, "n_mem": ix.N,
                "mrr": M.mrr(res.top, q["gold"], ids) if q["gold"] else float("nan"),
            }
            for k in KS:
                row[f"recall@{k}"] = M.recall_at_k(res.top, q["gold"], ids, k)
                row[f"hit@{k}"] = M.hit_at_k(res.top, q["gold"], ids, k)
            rows.append(row)
    return rows


def mean(rows, key, where=lambda r: True):
    v = [r[key] for r in rows if where(r) and r[key] == r[key]]
    return float(np.mean(v)) if v else float("nan")


def tune(task_list, base: M.Params, log=print) -> tuple[M.Params, dict]:
    """Tune on the tuning tasks only, in three small stages. Returns (params, record)."""
    rec: dict = {}
    # 1. deliberate path: query expansion and the optional recency / affect terms
    best, best_s = None, -1.0
    grid = list(itertools.product((0, 2, 4), (0.3, 0.6), (0.0, 0.1, 0.3), (0.0, 0.1, 0.3)))
    stage1 = []
    for ex, ew, rw, vw in grid:
        if ex == 0 and ew != 0.3:
            continue
        p = replace(base, expand=ex, expand_w=ew, recency_w=rw, vad_w=vw, use_kg_expansion=ex > 0)
        s = mean(run(task_list, p, "deliberate"), "recall@10")
        stage1.append(((ex, ew, rw, vw), round(s, 4)))
        if s > best_s:
            best, best_s = p, s
    rec["stage1_deliberate_grid"] = stage1
    rec["stage1_best"] = {"expand": best.expand, "expand_w": best.expand_w, "recency_w": best.recency_w,
                          "vad_w": best.vad_w, "recall@10": round(best_s, 4)}
    log("tuned deliberate", rec["stage1_best"])
    # 2. reflex path: how many rare concepts and how rare
    best2, best2_s = best, -1.0
    stage2 = []
    for m, cap in itertools.product((2, 3, 5), (0.01, 0.03, 0.1)):
        p = replace(best, m_reflex=m, df_cap=cap)
        s = mean(run(task_list, p, "reflex"), "recall@10")
        stage2.append(((m, cap), round(s, 4)))
        if s > best2_s:
            best2, best2_s = p, s
    rec["stage2_reflex_grid"] = stage2
    rec["stage2_best"] = {"m_reflex": best2.m_reflex, "df_cap": best2.df_cap, "recall@10": round(best2_s, 4)}
    log("tuned reflex", rec["stage2_best"])
    # 3. routing: the loosest margin that keeps recall within 0.01 of always-deliberate
    target = best_s - 0.01
    chosen, stage3 = None, []
    for mt in (0.5, 0.35, 0.25, 0.15, 0.1, 0.05, 0.0):
        p = replace(best2, margin_thr=mt)
        rows = run(task_list, p, "mpcs")
        s = mean(rows, "recall@10")
        share = float(np.mean([r["path"] == "reflex" for r in rows]))
        stage3.append((mt, round(s, 4), round(share, 3)))
        if s >= target and chosen is None:
            chosen = p
    rec["stage3_routing"] = stage3
    chosen = chosen or replace(best2, margin_thr=0.5)
    rec["stage3_chosen_margin"] = chosen.margin_thr
    log("tuned routing margin", chosen.margin_thr)
    return chosen, rec


def summarize(rows, label: str = "") -> dict:
    lat = np.array([r["latency_ms"] for r in rows])
    out = {"n": len(rows), "latency_ms_median": float(np.median(lat)), "latency_ms_p95": float(np.percentile(lat, 95)),
           "reflex_share": float(np.mean([r["path"] == "reflex" for r in rows]))}
    for k in KS:
        out[f"recall@{k}"] = M.boot_ci([r[f"recall@{k}"] for r in rows])
        out[f"hit@{k}"] = M.boot_ci([r[f"hit@{k}"] for r in rows])
    out["mrr"] = M.boot_ci([r["mrr"] for r in rows])
    return out
