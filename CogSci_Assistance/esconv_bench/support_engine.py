"""
Support engine: Support-KG queries with MPCS routing, as an adapter.

Nothing in LocalKG or Model/ is modified. This module
  * subclasses LocalKG's `PersonaQueryEngine` (inverted index, adjacency, node
    multipliers) and adds an id-seeded, active-frontier spreading activation that
    SUMS evidence onto Strategy nodes (the stock engine keeps the maximum);
  * adds an episodic memory of train examples (context + VAD similarity);
  * routes each case the way MPCS does: a fast reflex path (confident persona,
    1 hop, KG only) when the evidence is clear, otherwise a slow deliberative
    path (exploratory persona, 2 hops, KG blended with episodic memory).

Routing follows the MPCS engine's ingredients: salience (arousal, |valence - 0.5|,
intensity, novelty), a hesitation test (low top-score margin) and a novelty
threshold. The MPCS engine's own `cognitive_step` works on discrete percept
dictionaries and a 5-action space, so it is not called; the same quantities are
computed here on the 8-strategy space. The engine does not learn online here:
thresholds are fixed after tuning on the validation split.

Output of `predict`: ranked strategies, route label, path used, provenance trace.
A self-harm keyword gate logs activations and never changes the scores.
"""

from __future__ import annotations

import math
import re
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

sys.path.insert(0, str(C.ROOT / "LocalKG" / "src"))
from lkg.query.persona_engine import PersonaQueryEngine, PersonaType  # noqa: E402

RED_FLAG = re.compile(
    r"\b(suicid\w*|kill myself|killing myself|end my life|ending my life|want to die|wanna die|"
    r"self[- ]harm\w*|hurt myself|hurting myself|cut myself|cutting myself|overdose|no reason to live|"
    r"better off dead|take my own life)\b", re.I)


@dataclass
class Params:
    # --- KG persona engine (defaults follow LocalKG's persona engine) ---
    hop_decay: float = 0.58
    theta_conf: float = 0.45
    theta_expl: float = 0.18
    w_emotion: float = 1.0
    w_problem: float = 1.0
    w_phase: float = 0.6
    w_concept: float = 1.0
    # --- episodic memory ---
    mem_k: int = 25
    mem_blend: float = 0.5          # weight of memory votes on the deliberative path
    mem_vad_weight: float = 0.2     # share of VAD similarity in memory similarity
    mem_vad_sigma: float = 0.3
    mem_time_decay: float = 1.0     # 1.0 = off (default)
    # --- MPCS routing ---
    routing: str = "mpcs"           # "mpcs" | "always_deliberate" | "always_reflex"
    margin_thr: float = 0.15        # relative margin (top1 - top2) / top1 needed for reflex
    novelty_thr: float = 0.5
    kappa: float = 0.5              # salience lowers the margin bar by up to this share
    rare_min: int = 15              # seed nodes seen fewer times in train count as rare
    sal_arousal: float = 0.3
    sal_valence: float = 0.2
    sal_intensity: float = 0.3
    sal_novelty: float = 0.2
    # --- ablation switches ---
    use_kg: bool = True
    use_memory: bool = True
    use_vad: bool = True
    prior_power: float = 0.0        # divide final scores by train strategy prior ** this (0 = off)


class SeededPersonaEngine(PersonaQueryEngine):
    """LocalKG persona engine with id-seeded, summing spreading activation."""

    def __init__(self, graph: dict):
        super().__init__(graph_data=graph)
        self.strategy_ids = [n["id"] for n in graph["nodes"] if n["type"] == "Strategy"]
        self.is_strategy = set(self.strategy_ids)

    def activate(self, seeds: dict[str, float], persona: PersonaType, hop_decay: float) -> dict:
        """Active-frontier spreading activation from context seeds onto Strategy nodes.

        Hop 1: every seed passes energy * edge weight to each Strategy node.
        Hop 2 (exploratory only): seeds also pass hop_decay * energy * weight along
        CO_OCCURS edges to a neighbouring context node, which then feeds its own
        Strategy edges. Evidence is summed, then normalised by the total seed energy.
        """
        strat = {sid: 0.0 for sid in self.strategy_ids}
        trace: list[tuple[str, str, float, str]] = []     # (context, strategy, energy, via)
        frontier = dict(seeds)
        total = sum(seeds.values()) or 1.0
        hops = 2 if persona == PersonaType.EXPLORATORY else 1
        seen_ctx = set(seeds)
        for hop in range(hops):
            nxt: dict[str, float] = {}
            for u, e in frontier.items():
                for v, w, label in self.adj[u]:
                    if v in self.is_strategy and u not in self.is_strategy:
                        add = e * min(1.0, w)
                        strat[v] += add
                        trace.append((u, v, add, "seed" if hop == 0 else "co-occurrence"))
                    elif hop + 1 < hops and label == "CO_OCCURS" and v not in seen_ctx:
                        nxt[v] = nxt.get(v, 0.0) + e * hop_decay * min(1.0, w)
            seen_ctx.update(nxt)
            frontier = nxt
            if not frontier:
                break
        return {"scores": {k: v / total for k, v in strat.items()}, "trace": trace}


class SupportEngine:
    def __init__(self, train: list[dict], graph: dict, vocab: list[str], params: Params | None = None):
        self.p = params or Params()
        self.vocab = set(vocab)
        self.graph = graph
        self.kg = SeededPersonaEngine(graph)
        self.train = train
        self.node_n = {n["id"]: n["occurrences"] for n in graph["nodes"]}
        self.strategy_ix = {s: i for i, s in enumerate(C.STRATEGIES)}
        # Episodic memory matrices (train only).
        emos = sorted({e["emotion"] for e in train}); probs = sorted({e["problem"] for e in train})
        phases = ["early", "mid", "late"]; concepts = sorted(self.vocab)
        self.cols = {"emo": {x: i for i, x in enumerate(emos)}, "prob": {x: i for i, x in enumerate(probs)},
                     "phase": {x: i for i, x in enumerate(phases)}, "concept": {x: i for i, x in enumerate(concepts)}}
        self.mem_ctx = np.stack([self._ctx_vec(e) for e in train]).astype(np.float32)
        norms = np.linalg.norm(self.mem_ctx, axis=1, keepdims=True); norms[norms == 0] = 1
        self.mem_ctx /= norms
        self.mem_vad = np.array([[e["vad"]["valence"], e["vad"]["arousal"], e["vad"]["dominance"]] for e in train], dtype=np.float32)
        self.mem_label = np.array([self.strategy_ix[e["strategy"]] for e in train])
        conv_order = {c: i for i, c in enumerate(sorted({e["conv_id"] for e in train}))}
        self.mem_age = np.array([conv_order[e["conv_id"]] for e in train], dtype=np.float32)
        self.mem_age = self.mem_age.max() - self.mem_age
        self.prior = np.bincount(self.mem_label, minlength=8) / len(train)

    # ---------------- feature helpers ----------------
    def _ctx_vec(self, e: dict) -> np.ndarray:
        p = self.p
        c = self.cols
        v = np.zeros(len(c["emo"]) + len(c["prob"]) + len(c["phase"]) + len(c["concept"]))
        o = 0
        if e["emotion"] in c["emo"]: v[o + c["emo"][e["emotion"]]] = math.sqrt(p.w_emotion)
        o += len(c["emo"])
        if e["problem"] in c["prob"]: v[o + c["prob"][e["problem"]]] = math.sqrt(p.w_problem)
        o += len(c["prob"])
        v[o + c["phase"][e["phase"]]] = math.sqrt(p.w_phase)
        o += len(c["phase"])
        cs = [t for t in C.concept_set(e, self.vocab)]
        for t in cs:
            v[o + c["concept"][t]] = math.sqrt(p.w_concept / max(1.0, math.sqrt(len(cs))))
        return v

    def seeds(self, e: dict) -> tuple[dict[str, float], list[str]]:
        p = self.p
        out: dict[str, float] = {}
        missing: list[str] = []
        def put(nid: str, energy: float):
            (out.__setitem__(nid, energy) if nid in self.node_n else missing.append(nid))
        put(f"emotion:{C.slug(e['emotion'])}", p.w_emotion)
        put(f"problem:{C.slug(e['problem'])}", p.w_problem)
        if p.w_phase > 0:
            put(f"phase:{e['phase']}", p.w_phase)
        cs = sorted(C.concept_set(e, self.vocab))
        for t in cs:
            put(f"concept:{C.slug(t)}", p.w_concept / max(1.0, math.sqrt(len(cs))))
        return out, missing

    def novelty(self, seeds: dict, missing: list[str]) -> float:
        """Share of seed nodes that are unseen or rare in the train KG (emotion/problem/phase only
        count as seeds; a case with no concept hits is not novel by itself)."""
        total = len(seeds) + len(missing)
        if total == 0:
            return 1.0
        rare = len(missing) + sum(self.node_n[n] < self.p.rare_min for n in seeds)
        return rare / total

    def salience(self, e: dict, novelty: float) -> float:
        p = self.p
        a = e["vad"]["arousal"] if p.use_vad else 0.5
        v = e["vad"]["valence"] if p.use_vad else 0.5
        inten = ((e["initial_intensity"] or 3) - 1) / 4
        tot = p.sal_arousal + p.sal_valence + p.sal_intensity + p.sal_novelty
        return (p.sal_arousal * a + p.sal_valence * min(1.0, 2 * abs(v - 0.5)) +
                p.sal_intensity * inten + p.sal_novelty * novelty) / tot

    # ---------------- components (cacheable; independent of routing thresholds) ----------------
    def components(self, e: dict) -> dict:
        """All evidence for one case (KG and memory), cacheable; independent of routing thresholds."""
        t0 = time.perf_counter()
        comp = self.components_lazy(e)
        comp["kg_ms"] = (time.perf_counter() - t0) * 1000
        if "mem" not in comp:
            t1 = time.perf_counter()
            comp.update(self._memory_part(e))
            comp["mem_ms"] = (time.perf_counter() - t1) * 1000
        return comp

    def _vec(self, scores: dict[str, float]) -> np.ndarray:
        v = np.array([scores[f"strategy:{C.slug(s)}"] for s in C.STRATEGIES], dtype=np.float64)
        tot = v.sum()
        return v / tot if tot > 0 else np.full(8, 1 / 8)

    def memory_votes(self, e: dict):
        p = self.p
        q = self._ctx_vec(e).astype(np.float32)
        n = np.linalg.norm(q)
        cos = self.mem_ctx @ (q / n) if n > 0 else np.zeros(len(self.mem_ctx), dtype=np.float32)
        if p.use_vad and p.mem_vad_weight > 0:
            qv = np.array([e["vad"]["valence"], e["vad"]["arousal"], e["vad"]["dominance"]], dtype=np.float32)
            d2 = ((self.mem_vad - qv) ** 2).sum(axis=1)
            sim = (1 - p.mem_vad_weight) * cos + p.mem_vad_weight * np.exp(-d2 / (2 * p.mem_vad_sigma ** 2))
        else:
            sim = cos
        if p.mem_time_decay < 1.0:
            sim = sim * (p.mem_time_decay ** self.mem_age)
        k = min(p.mem_k, len(sim))
        top = np.argpartition(-sim, k - 1)[:k]
        top = top[np.argsort(-sim[top])]
        w = np.maximum(sim[top], 0) + 1e-9
        votes = np.bincount(self.mem_label[top], weights=w, minlength=8)
        votes = (votes + 1.0 * self.prior) / (w.sum() + 1.0)       # 1 pseudo-memory at the global rate
        return votes / votes.sum(), [(int(i), float(sim[i])) for i in top]

    # ---------------- decision ----------------
    def decide(self, comp: dict, p: Params | None = None) -> dict:
        p = p or self.p
        conf = comp["kg_conf"]
        order = np.argsort(-conf)
        top, second = conf[order[0]], conf[order[1]]
        margin = float((top - second) / top) if top > 0 else 0.0
        eff_margin_thr = p.margin_thr * (1 - p.kappa * comp["salience"])
        hesitate = margin < eff_margin_thr
        novel = comp["novelty"] > p.novelty_thr
        if p.routing == "always_deliberate":
            path = "deliberative"
        elif p.routing == "always_reflex":
            path = "reflex"
        else:
            path = "deliberative" if (hesitate or novel) else "reflex"
        if path == "reflex":
            score = conf
        else:
            mb = p.mem_blend if p.use_memory else 0.0
            score = (1 - mb) * comp["kg_expl"] + mb * comp.get("mem", comp["kg_expl"])  # predict() re-decides once memory is read
        score = score / score.sum()
        if p.prior_power:
            score = score / self.prior ** p.prior_power
            score = score / score.sum()
        route_scores = {r: float(sum(score[i] for i, s in enumerate(C.STRATEGIES) if C.ROUTE_OF[s] == r)) for r in C.ROUTES}
        return {"path": path, "score": score, "margin": margin, "eff_margin_thr": eff_margin_thr,
                "hesitate": bool(hesitate), "novel": bool(novel), "route_scores": route_scores,
                "route_label": max(route_scores, key=route_scores.get)}

    def predict(self, e: dict, with_trace: bool = True) -> dict:
        t0 = time.perf_counter()
        # Cheap parts first so the reflex path never touches memory (that is the latency saving).
        comp = self.components_lazy(e)
        dec = self.decide(comp)
        if dec["path"] == "deliberative" and "mem" not in comp:
            comp.update(self._memory_part(e)); dec = self.decide(comp)
        latency_ms = (time.perf_counter() - t0) * 1000
        order = np.argsort(-dec["score"])
        out = {
            "ranking": [(C.STRATEGIES[i], float(dec["score"][i])) for i in order],
            "route_label": dec["route_label"], "route_scores": dec["route_scores"],
            "path": dec["path"], "latency_ms": latency_ms,
            "red_flag": bool(RED_FLAG.search(e["last_seeker_text"])),
        }
        if with_trace:
            out["trace"] = self.trace(e, comp, dec)
        return out

    def components_lazy(self, e: dict) -> dict:
        """Everything except the memory scan; used by `predict` so reflex cases skip memory."""
        p = self.p
        seeds, missing = self.seeds(e)
        nov = self.novelty(seeds, missing)
        sal = self.salience(e, nov)
        comp = {"seeds": seeds, "missing": missing, "novelty": nov, "salience": sal}
        if p.use_kg:
            conf = self.kg.activate(seeds, PersonaType.CONFIDENT, p.hop_decay)
            expl = self.kg.activate(seeds, PersonaType.EXPLORATORY, p.hop_decay)
            comp.update(kg_conf=self._vec(conf["scores"]), kg_expl=self._vec(expl["scores"]),
                        kg_trace={"confident": conf["trace"], "exploratory": expl["trace"]})
        else:
            comp.update(kg_conf=np.full(8, 1 / 8), kg_expl=np.full(8, 1 / 8), kg_trace={"confident": [], "exploratory": []})
        if not p.use_memory:
            comp.update(mem=np.full(8, 1 / 8), mem_top=[])
        return comp

    def _memory_part(self, e: dict) -> dict:
        mem, top = self.memory_votes(e)
        return {"mem": mem, "mem_top": top}

    # ---------------- provenance ----------------
    def trace(self, e: dict, comp: dict, dec: dict) -> dict:
        nodes = {n["id"]: n for n in self.graph["nodes"]}
        key = "exploratory" if dec["path"] == "deliberative" else "confident"
        by_strategy: dict[str, list] = {}
        for ctx, sid, energy, via in comp["kg_trace"][key]:
            by_strategy.setdefault(sid, []).append((energy, ctx, via))
        top3 = [C.STRATEGIES[i] for i in np.argsort(-dec["score"])[:3]]
        link = {(l["source"], l["target"]): l for l in self.graph["links"] if l["label"] == "SUPPORTS_STRATEGY"}
        edges = []
        for s in top3:
            sid = f"strategy:{C.slug(s)}"
            for energy, ctx, via in sorted(by_strategy.get(sid, []), reverse=True)[:3]:
                l = link.get((ctx, sid), {})
                edges.append({"strategy": s, "from": nodes[ctx]["label"], "type": nodes[ctx]["type"], "via": via,
                              "energy": round(energy, 4), "edge_weight": l.get("weight"),
                              "count": l.get("count"), "p": l.get("p_strategy_given_node"),
                              "outcome_gain": l.get("outcome_gain")})
        mems = []
        for i, sim in comp.get("mem_top", [])[:3] if dec["path"] == "deliberative" else []:
            m = self.train[i]
            mems.append({"example_id": m["example_id"], "similarity": round(sim, 3), "strategy": m["strategy"],
                         "emotion": m["emotion"], "problem": m["problem"], "seeker_text": m["last_seeker_text"][:160]})
        sub_nodes = list(comp["seeds"]) + [f"strategy:{C.slug(s)}" for s in top3]
        sub_edges = sorted({(c, f"strategy:{C.slug(s)}") for s in top3
                            for _, c, _ in by_strategy.get(f"strategy:{C.slug(s)}", [])})
        return {
            "path": dec["path"], "margin": round(dec["margin"], 4), "margin_threshold": round(dec["eff_margin_thr"], 4),
            "hesitated": dec["hesitate"], "novelty": round(comp["novelty"], 3), "salience": round(comp["salience"], 3),
            "unseen_seed_nodes": comp["missing"], "seeds": {nodes[n]["label"]: round(v, 3) for n, v in comp["seeds"].items()},
            "kg_edges": edges, "memories": mems, "subgraph_nodes": sub_nodes, "subgraph_edges": sub_edges,
            "red_flag_gate": "ACTIVATED (logged; scores unchanged)" if RED_FLAG.search(e["last_seeker_text"]) else "clear",
        }


def load_engine(params: Params | None = None, outcome_blend: float | None = None) -> SupportEngine:
    """Engine over the train split, with the KG read from disk (or rebuilt for ablations)."""
    import json
    train = C.load_bench("train")
    stats = json.loads((C.KG_DIR / "support_kg_stats.json").read_text(encoding="utf-8"))
    if outcome_blend is None:
        graph = json.loads(C.KG_PATH.read_text(encoding="utf-8"))
    else:
        import build_support_kg as K
        graph, _ = K.build(train, {**stats["params"], "outcome_blend": outcome_blend})
    return SupportEngine(train, graph, stats["concept_vocab"], params)
