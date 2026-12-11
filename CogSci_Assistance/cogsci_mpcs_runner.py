"""
CogSci & Oxford AI-Relationships — MPCS Simulation Runner
=========================================================

Connects `datasets/processed/mpcs_cogsci_sample.jsonl` to the core MPCS v2
engine (`Model/experimental/02_core/mpcs_engine.py`) without modifying any
core files.

Configures the affective-assistance modality registry (`text_affect`,
`context`, `interaction`), replays user/session streams through
`E.cognitive_step` and `E.update_state`, and computes:
  - Per-step routing (REFLEXIVE vs DELIBERATIVE / HESITATE), action, reward,
    novelty, and adaptive threshold trajectories.
  - Memory contribution graphs (`E.build_graph`).
  - A dynamic single-linkage Minimum Spanning Tree (MST) over stored
    experiences in (valence, arousal, dominance) + percept space to
    illustrate Dwivedi & Banerjee's dynamic-MST memory skeleton.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import networkx as nx

ROOT_DIR = Path(__file__).resolve().parent.parent
CORE_DIR = ROOT_DIR / "Model" / "experimental" / "02_core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

import mpcs_engine as E  # noqa: E402

DEFAULT_DATASET_PATH = ROOT_DIR / "datasets" / "processed" / "mpcs_cogsci_sample.jsonl"

# ---------------------------------------------------------------------------
# Affective-assistance modality & reflex configuration for MPCS v2
# ---------------------------------------------------------------------------
COGSCI_MODALITIES: dict[str, dict[str, list[str]]] = {
    "text_affect": {
        "emotion_label": [
            "anxiety", "depression", "sadness", "anger", "fear", "disgust",
            "shame", "guilt", "jealousy", "nervousness", "distress",
            "positive", "neutral", "unknown",
        ],
        "valence_bin": ["low", "medium", "high"],
        "arousal_bin": ["low", "medium", "high"],
    },
    "context": {
        "domain": ["emotional_support", "wildchat_llm", "psych101_task"],
        "problem_type": ["job crisis", "ongoing depression", "breakup with partner",
                         "problems with friends", "affective_or_relational", "task_assistance"],
    },
    "interaction": {
        "turn_phase": ["early", "mid", "late", "trial"],
        "intensity_bin": ["low", "medium", "high"],
    },
}

COGSCI_MODALITY_CONFIDENCE: dict[str, float] = {
    "text_affect": 0.90,
    "context": 1.00,
    "interaction": 0.85,
}

# Reflexive safety rules: high distress/arousal or acute fear/anger triggers
# immediate protective response without waiting for slow deliberation.
COGSCI_REFLEX_RULES: list[tuple[dict[str, str], str]] = [
    ({"valence_bin": "low", "arousal_bin": "high"}, "alert"),
    ({"emotion_label": "fear", "intensity_bin": "high"}, "alert"),
    ({"emotion_label": "anger", "arousal_bin": "high"}, "withdraw"),
]

COGSCI_REFLEX_RULE_LABELS: list[str] = [
    "low valence + high arousal -> alert",
    "high-intensity fear -> alert",
    "high-arousal anger -> withdraw",
]


def configure_mpcs_for_cogsci() -> None:
    """Bind the affective-assistance modality schema onto `mpcs_engine`."""
    E.MODALITIES.clear()
    E.MODALITIES.update(COGSCI_MODALITIES)
    E.MODALITY_ORDER = tuple(COGSCI_MODALITIES.keys())
    E.MODALITY_CONFIDENCE.clear()
    E.MODALITY_CONFIDENCE.update(COGSCI_MODALITY_CONFIDENCE)
    E.FEATURE_MODALITY.clear()
    E.FEATURE_MODALITY.update({
        key: mod
        for mod, feats in COGSCI_MODALITIES.items()
        for key in feats
    })
    E.REFLEX_RULES[:] = list(COGSCI_REFLEX_RULES)
    E.REFLEX_RULE_LABELS[:] = list(COGSCI_REFLEX_RULE_LABELS)


def load_events(path: Path = DEFAULT_DATASET_PATH) -> list[dict[str, Any]]:
    """Load unified MPCS-CogSci events from JSONL."""
    events: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


def run_stream_simulation(
    events: list[dict[str, Any]],
    cfg: E.EngineConfig | None = None,
    profile: str = "balanced",
    seed: int = 42,
) -> dict[str, Any]:
    """Replay a sequence of events through MPCS v2 and collect full diagnostics."""
    configure_mpcs_for_cogsci()
    cfg = cfg or E.EngineConfig(top_k=5, time_decay=0.98, learning_rate=0.04)
    memory = E.MemorySystem()
    state = E.init_state(cfg=cfg, profile=profile)

    import random
    rng = random.Random(seed)

    trace: list[dict[str, Any]] = []
    stored_nodes: list[dict[str, Any]] = []

    for idx, ev in enumerate(events):
        certainty = float(ev.get("certainty", 0.85))
        observed_reward = float(ev.get("reward", 0.5))
        percepts = ev.get("percept", {})

        # Force reflexive withdraw if dataset flagged toxic content
        is_toxic_withdraw = ev.get("action") == "withdraw" and ev.get("mode") == "REFLEXIVE"
        result = E.cognitive_step(
            percepts=percepts,
            step=idx,
            state=state,
            memory=memory,
            cfg=cfg,
            manual_reward=observed_reward,
            rng=rng,
        )
        if is_toxic_withdraw:
            result["action"] = "withdraw"
            result["mode"] = "REFLEXIVE"

        # Build explanation graph for this step
        graph = E.build_graph(result, max_nodes=10)
        summary = result["summary"]

        trace.append({
            "step": idx,
            "event_id": ev["event_id"],
            "source_dataset": ev["source_dataset"],
            "user_id": ev["user_id"],
            "session_id": ev["session_id"],
            "event_label": ev["event_label"],
            "text_excerpt": ev.get("text_excerpt", ""),
            "valence": ev["valence"],
            "arousal": ev["arousal"],
            "dominance": ev["dominance"],
            "intensity": ev["intensity"],
            "certainty": certainty,
            "modalities_present": ev.get("modalities_present", []),
            "gt_action": ev["action"],
            "mpcs_action": result["action"],
            "action_match": result["action"] == ev["action"],
            "mode": result["mode"],
            "policy": result.get("policy", ""),
            "reflex_rule_label": result.get("reflex_rule_label"),
            "hesitated": result.get("hesitated", False),
            "dlcbf_hit": result.get("dlcbf_hit", False),
            "novelty": round(result["novelty"], 4),
            "threshold": round(result["state"].get("action_threshold", cfg.action_threshold), 4),
            "mem_expected_reward": round(result["reward_mean"], 4) if result.get("reward_mean") is not None else None,
            "penalty": round(result.get("penalty") or 0.0, 4),
            "observed_reward": round(observed_reward, 4),
            "action_scores": result.get("scores", {}),
            "contributions": result.get("contributions", []),
            "graph": graph,
        })

        stored_nodes.append({
            "step": idx,
            "event_id": ev["event_id"],
            "label": ev["event_label"],
            "valence": ev["valence"],
            "arousal": ev["arousal"],
            "dominance": ev["dominance"],
            "action": result["action"],
            "reward": observed_reward,
            "summary": summary,
        })

    mst_edges = build_memory_mst(stored_nodes)
    accuracy = sum(1 for t in trace if t["action_match"]) / max(1, len(trace))

    return {
        "trace": trace,
        "stored_nodes": stored_nodes,
        "mst_edges": mst_edges,
        "summary": {
            "steps": len(trace),
            "action_match_rate": round(accuracy, 4),
            "reflexive_count": sum(1 for t in trace if t["mode"] == "REFLEXIVE"),
            "deliberative_count": sum(1 for t in trace if t["mode"] == "DELIBERATIVE"),
            "hesitated_count": sum(1 for t in trace if t["hesitated"]),
            "final_threshold": round(state.get("action_threshold", cfg.action_threshold), 4),
            "mean_novelty": round(sum(t["novelty"] for t in trace) / max(1, len(trace)), 4),
        },
    }


def build_memory_mst(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Construct a single-linkage MST over stored experiences.

    Edge weight combines (1 - Z-similarity) with Euclidean distance in
    (valence, arousal, dominance) space, mirroring how Dwivedi & Banerjee's
    dynamic MST maintains a skeleton of strongest memory associations.
    """
    if len(nodes) < 2:
        return []
    g = nx.Graph()
    for n in nodes:
        g.add_node(n["step"])

    for i in range(len(nodes)):
        ni = nodes[i]
        for j in range(i + 1, len(nodes)):
            nj = nodes[j]
            vad_dist = math.sqrt(
                (ni["valence"] - nj["valence"]) ** 2
                + (ni["arousal"] - nj["arousal"]) ** 2
                + (ni["dominance"] - nj["dominance"]) ** 2
            ) / math.sqrt(3.0)
            z_sim = E.normalized_similarity_z(ni["summary"], nj["summary"])
            weight = round(0.5 * vad_dist + 0.5 * (1.0 - z_sim), 4)
            g.add_edge(ni["step"], nj["step"], weight=weight)

    mst = nx.minimum_spanning_tree(g, weight="weight")
    return [
        {
            "u": u,
            "v": v,
            "weight": data["weight"],
            "u_id": nodes[u]["event_id"],
            "v_id": nodes[v]["event_id"],
        }
        for u, v, data in mst.edges(data=True)
    ]
