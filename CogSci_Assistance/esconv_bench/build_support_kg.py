"""
Build the Support Knowledge Graph from the TRAIN split of the ESConv benchmark.

Same JSON format as LocalKG's `kg_full_materia_medica_cleaned.graph.json`
({"nodes": [...], "links": [...]}), so the persona engine and visualiser work on it.

Nodes   Emotion, Problem, Phase, SituationConcept (top TF-IDF words from the
        situation and seeker turns), Strategy. Each carries VAD of the seeker
        turns it was active for.
Edges   (Emotion | Problem | Phase | SituationConcept) -> Strategy, with
          count, p(strategy | node) (shrunk to the global rate), outcome_gain
          (mean conversation delta-intensity when the strategy was used in that
          context, minus the context's own mean; shrunk), feedback_gain (same, for
          the next seeker feedback score), and
          weight = shrink(n) * ((1 - blend) * frequency_score + blend * outcome_score)
        Emotion <-> Problem co-occurrence (Jaccard over train conversations).

Nothing from the validation or test splits is read.

Run:  python CogSci_Assistance/esconv_bench/build_support_kg.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

LOCALKG_SRC = C.ROOT / "LocalKG" / "src"
sys.path.insert(0, str(LOCALKG_SRC))

DEFAULTS = {
    "n_concepts": 300,   # SituationConcept vocabulary size
    "min_df": 10,        # a concept must occur in at least this many train conversations
    "prior_strength": 10.0,  # alpha: pseudo-counts pulling p(s|X) to the global rate
    "gain_smoothing": 20.0,  # k: pseudo-observations pulling a gain to the context mean
    "support_shrink": 5.0,   # m: edge weight scaled by n / (n + m)
    "outcome_blend": 0.3,    # lambda: share of the edge weight from outcome gain
}


def node_id(kind: str, name: str) -> str:
    return f"{kind}:{C.slug(name)}"


def build(train: list[dict], params: dict) -> tuple[dict, dict]:
    vocab_list = C.pick_vocab(train, C.conversation_texts(train), params["n_concepts"], params["min_df"])
    vocab = set(vocab_list)
    strategies = C.STRATEGIES
    n_total = len(train)
    p0 = {s: sum(e["strategy"] == s for e in train) / n_total for s in strategies}

    # ---- active contexts per example -------------------------------------------------
    def contexts(e: dict) -> list[tuple[str, str, str]]:
        out = [("Emotion", "emotion", e["emotion"]), ("Problem", "problem", e["problem"]),
               ("Phase", "phase", e["phase"])]
        out += [("SituationConcept", "concept", c) for c in sorted(C.concept_set(e, vocab))]
        return out

    n_x: Counter = Counter()
    n_xs: Counter = Counter()
    d_sum: dict = defaultdict(float); d_n: Counter = Counter()      # delta-intensity by (X, s)
    dx_sum: dict = defaultdict(float); dx_n: Counter = Counter()    # ... by X
    f_sum: dict = defaultdict(float); f_n: Counter = Counter()      # next feedback by (X, s)
    fx_sum: dict = defaultdict(float); fx_n: Counter = Counter()
    vad_sum: dict = defaultdict(lambda: np.zeros(3)); vad_n: Counter = Counter()
    meta: dict = {}
    strat_vad = {s: np.zeros(3) for s in strategies}
    strat_n = Counter()
    for e in train:
        v = np.array([e["vad"]["valence"], e["vad"]["arousal"], e["vad"]["dominance"]])
        s = e["strategy"]
        strat_vad[s] += v; strat_n[s] += 1
        for typ, kind, name in contexts(e):
            x = (kind, name)
            meta[x] = typ
            n_x[x] += 1; n_xs[(x, s)] += 1
            vad_sum[x] += v; vad_n[x] += 1
            if e["delta_intensity"] is not None:
                d_sum[(x, s)] += e["delta_intensity"]; d_n[(x, s)] += 1
                dx_sum[x] += e["delta_intensity"]; dx_n[x] += 1
            if e["next_seeker_feedback"] is not None:
                f_sum[(x, s)] += e["next_seeker_feedback"]; f_n[(x, s)] += 1
                fx_sum[x] += e["next_seeker_feedback"]; fx_n[x] += 1

    g_delta = sum(e["delta_intensity"] for e in train if e["delta_intensity"] is not None) / \
        max(1, sum(e["delta_intensity"] is not None for e in train))
    g_fb = sum(e["next_seeker_feedback"] for e in train if e["next_seeker_feedback"] is not None) / \
        max(1, sum(e["next_seeker_feedback"] is not None for e in train))
    k, alpha, m, lam = params["gain_smoothing"], params["prior_strength"], params["support_shrink"], params["outcome_blend"]

    def lift(x, s, sums, ns, xsums, xns, gmean):
        mean_x = (xsums[x] + k * gmean) / (xns[x] + k)       # context mean, shrunk to the global mean
        gain = (sums[(x, s)] + k * mean_x) / (ns[(x, s)] + k)  # strategy-in-context, shrunk to the context mean
        return gain, gain - mean_x

    raw: dict = {}
    for x in n_x:
        for s in strategies:
            p = (n_xs[(x, s)] + alpha * p0[s]) / (n_x[x] + alpha)
            gd, ld = lift(x, s, d_sum, d_n, dx_sum, dx_n, g_delta)
            gf, lf = lift(x, s, f_sum, f_n, fx_sum, fx_n, g_fb)
            raw[(x, s)] = (p, gd, ld, gf, lf)
    scale_d = float(np.percentile([abs(v[2]) for v in raw.values()], 95)) or 1.0
    scale_f = float(np.percentile([abs(v[4]) for v in raw.values()], 95)) or 1.0

    nodes: dict[str, dict] = {}
    n_max = max(n_x.values())

    def add_node(nid, label, typ, n, vad):
        nodes[nid] = {
            "id": nid, "label": label, "type": typ,
            "weight": round(min(3.0, 1.0 + 2.0 * (np.log1p(n) / np.log1p(n_max))), 3),
            "occurrences": int(n), "sources": ["ESConv train"],
            "valence": round(float(vad[0]), 3), "arousal": round(float(vad[1]), 3),
            "dominance": round(float(vad[2]), 3), "quote": label, "section": typ,
        }

    for x, n in n_x.items():
        add_node(node_id(x[0], x[1]), x[1], meta[x], n, vad_sum[x] / vad_n[x])
    for s in strategies:
        add_node(node_id("strategy", s), s, "Strategy", strat_n[s], strat_vad[s] / max(1, strat_n[s]))
        nodes[node_id("strategy", s)]["route_label"] = C.ROUTE_OF[s]

    links = []
    for x in n_x:
        shrink = n_x[x] / (n_x[x] + m)
        top = max(raw[(x, s)][0] for s in strategies)
        for s in strategies:
            p, gd, ld, gf, lf = raw[(x, s)]
            freq = p / top
            o_d = min(1.0, max(0.0, 0.5 + ld / (2 * scale_d)))
            if fx_n[x] > 0 and f_n[(x, s)] > 0:
                outcome = 0.5 * (o_d + min(1.0, max(0.0, 0.5 + lf / (2 * scale_f))))
            else:
                outcome = o_d
            links.append({
                "source": node_id(x[0], x[1]), "target": node_id("strategy", s),
                "label": "SUPPORTS_STRATEGY",
                "weight": round(shrink * ((1 - lam) * freq + lam * outcome), 4),
                "support": int(n_xs[(x, s)]),
                "count": int(n_xs[(x, s)]), "context_count": int(n_x[x]),
                "p_strategy_given_node": round(p, 4),
                "outcome_gain": round(ld, 4), "delta_intensity_mean": round(gd, 4),
                "feedback_gain": round(lf, 4), "n_outcome": int(d_n[(x, s)]),
                "frequency_score": round(freq, 4), "outcome_score": round(outcome, 4),
            })

    # Emotion <-> Problem co-occurrence over train conversations.
    conv_ctx = {}
    for e in train:
        conv_ctx[e["conv_id"]] = (e["emotion"], e["problem"])
    n_e = Counter(c[0] for c in conv_ctx.values()); n_p = Counter(c[1] for c in conv_ctx.values())
    n_ep = Counter(conv_ctx.values())
    for (emo, prob), c in n_ep.items():
        links.append({
            "source": node_id("emotion", emo), "target": node_id("problem", prob),
            "label": "CO_OCCURS", "weight": round(c / (n_e[emo] + n_p[prob] - c), 4),
            "support": int(c),
        })
    graph = {"nodes": list(nodes.values()), "links": links}
    info = {
        "params": params, "train_examples": n_total, "train_conversations": len(conv_ctx),
        "node_counts": dict(Counter(n["type"] for n in nodes.values())),
        "n_nodes": len(nodes), "n_links": len(links),
        "link_counts": dict(Counter(l["label"] for l in links)),
        "concept_vocab": vocab_list,
        "outcome_scale_delta_p95": round(scale_d, 4), "outcome_scale_feedback_p95": round(scale_f, 4),
        "global_mean_delta_intensity": round(g_delta, 4), "global_mean_feedback": round(g_fb, 4),
    }
    return graph, info


def neighbourhood(graph: dict, nid: str, top: int = 4) -> list[str]:
    nodes = {n["id"]: n for n in graph["nodes"]}
    rows = [l for l in graph["links"] if nid in (l["source"], l["target"])]
    rows.sort(key=lambda l: -l["weight"])
    return [
        f"{nodes[l['target'] if l['source'] == nid else l['source']]['label']} "
        f"w={l['weight']:.3f} n={l['count'] if 'count' in l else l['support']}"
        + (f" p={l['p_strategy_given_node']:.2f} gain={l['outcome_gain']:+.3f}" if "outcome_gain" in l else "")
        for l in rows[:top]
    ]


def render_html(graph: dict, out: Path) -> None:
    """Render with LocalKG's own template; only the type names are remapped."""
    from lkg.viz.graph_viz import HTML_TEMPLATE

    remap = {  # template hub/colour types -> support-graph types
        '"Medicine"': '"Strategy"', '"Cognitive Domain"': '"Emotion"',
        '"Clinical Condition"': '"Problem"', '"Body Region"': '"Phase"',
        '"Affective Symptom"': '"SituationConcept"',
    }
    html = HTML_TEMPLATE
    for a, b in remap.items():
        html = html.replace(a, b)
    for a, b in (("Homeopathic ", ""), ("Materia Medica", "ESConv"), ("Remedies", "Strategies"), ("remedies", "strategies"),
                 ("Remedy", "Strategy"), ("remedy", "strategy"), ("medicine", "strategy"), ("Medicine", "Strategy")):
        html = html.replace(a, b)
    html = html.replace("__TITLE__", "Support Knowledge Graph (ESConv train split)").replace(
        "__GRAPH_JSON__", json.dumps(graph, ensure_ascii=False))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    for key, val in DEFAULTS.items():
        ap.add_argument(f"--{key.replace('_', '-')}", type=type(val), default=val)
    ap.add_argument("--out", type=Path, default=C.KG_PATH)
    ap.add_argument("--html", type=Path, default=C.ROOT / "docs" / "kg_support_showcase.html")
    ap.add_argument("--no-html", action="store_true")
    args = ap.parse_args()
    params = {k: getattr(args, k) for k in DEFAULTS}

    train = C.load_bench("train")
    graph, info = build(train, params)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(graph, ensure_ascii=False), encoding="utf-8")
    info["examples"] = {
        nid: neighbourhood(graph, nid)
        for nid in ("emotion:anxiety", "problem:job_crisis", "phase:early", "concept:" + info["concept_vocab"][0],
                    "strategy:question")
    }
    (args.out.parent / "support_kg_stats.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    if not args.no_html:
        render_html(graph, args.html)
    print(json.dumps({k: v for k, v in info.items() if k != "concept_vocab"}, indent=1, ensure_ascii=False))
    print("first concepts:", info["concept_vocab"][:40])


if __name__ == "__main__":
    main()
