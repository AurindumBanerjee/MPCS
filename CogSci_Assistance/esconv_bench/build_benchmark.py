"""
Build the ESConv strategy-prediction benchmark (labelled correctness).

One example per supporter turn that carries a strategy label and has at least one
seeker turn before it. The task: predict the supporter's strategy from the dialogue
so far. Splits are by conversation (70/15/15, fixed seed).

Input : datasets/raw/ESConv.json   (original release, CC BY-NC 4.0, non-commercial)
        datasets/raw/NRC-VAD-Lexicon-v2.txt
Output: datasets/processed/esconv_strategy_bench.jsonl
        datasets/processed/esconv_split.json        (conversation ids per split)
        datasets/processed/esconv_bench_stats.json  (class distributions per split)

Run:  python CogSci_Assistance/esconv_bench/build_benchmark.py
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "supporting_codes"))
import build_cogsci_dataset as B  # noqa: E402  (NRC loader and VAD of text)

RAW = ROOT / "datasets" / "raw" / "ESConv.json"
NRC = ROOT / "datasets" / "raw" / "NRC-VAD-Lexicon-v2.txt"
OUT_DIR = ROOT / "datasets" / "processed"

STRATEGIES = (
    "Question", "Restatement or Paraphrasing", "Reflection of feelings",
    "Self-disclosure", "Affirmation and Reassurance", "Providing Suggestions",
    "Information", "Others",
)
ROUTE_OF = {
    "Restatement or Paraphrasing": "reflect",
    "Reflection of feelings": "reflect",
    "Question": "deliberate",
    "Information": "deliberate",
    "Providing Suggestions": "intervene",
    "Affirmation and Reassurance": "intervene",
    "Self-disclosure": "intervene",
    "Others": "others",
}
ROUTES = ("reflect", "deliberate", "intervene", "others")


def to_int(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def phase_of(position: float) -> str:
    return "early" if position < 1 / 3 else ("mid" if position < 2 / 3 else "late")


def phase_by_turn(turn_index: int, cuts: tuple[int, int]) -> str:
    """Phase from the absolute turn number, which a live tool knows (unlike conversation length)."""
    return "early" if turn_index < cuts[0] else ("mid" if turn_index < cuts[1] else "late")


def build_examples(convs, lexicon):
    examples = []
    skipped_no_seeker = 0
    for ci, conv in enumerate(convs):
        conv_id = f"esconv_{ci:04d}"
        dialog = conv["dialog"]
        n = len(dialog)
        ss = conv["survey_score"]["seeker"]
        init = to_int(ss.get("initial_emotion_intensity"))
        final = to_int(ss.get("final_emotion_intensity"))
        delta = (init - final) if (init is not None and final is not None) else None
        for i, turn in enumerate(dialog):
            strategy = (turn.get("annotation") or {}).get("strategy")
            if turn["speaker"] != "supporter" or not strategy:
                continue
            history = [[t["speaker"], t["content"].strip()] for t in dialog[:i]]
            # The seeker's most recent turn(s): the latest run of seeker turns in the
            # history, even if the supporter has already replied once or more since.
            j = len(history) - 1
            since = 0
            while j >= 0 and history[j][0] != "seeker":
                since += 1
                j -= 1
            last = []
            while j >= 0 and history[j][0] == "seeker":
                last.append(history[j][1])
                j -= 1
            last.reverse()
            if not last:
                skipped_no_seeker += 1
                continue
            last_text = " ".join(last)
            v, a, d, matched = B.compute_text_vad(last_text, lexicon, prior=None)
            position = i / max(1, n - 1)
            nxt = dialog[i + 1] if i + 1 < n else None
            fb = None
            if nxt and nxt["speaker"] == "seeker":
                fb = to_int((nxt.get("annotation") or {}).get("feedback"))
            examples.append({
                "example_id": f"{conv_id}_t{i:03d}",
                "conv_id": conv_id,
                "turn_index": i,
                "position": round(position, 4),
                "phase": None,                      # filled in main(): turn-index based
                "phase_by_length": phase_of(position),  # uses total length; NOT available live
                "history": history,
                "last_seeker_text": last_text,
                "supporter_turns_since_seeker": since,
                "emotion": conv["emotion_type"],
                "problem": conv["problem_type"],
                "experience": conv["experience_type"],
                "situation": conv["situation"].strip(),
                "initial_intensity": init,
                "vad": {"valence": v, "arousal": a, "dominance": d, "matched_words": matched},
                "strategy": strategy,
                "route_label": ROUTE_OF[strategy],
                "delta_intensity": delta,
                "final_intensity": final,
                "empathy": to_int(ss.get("empathy")),
                "relevance": to_int(ss.get("relevance")),
                "next_seeker_feedback": fb,
            })
    return examples, skipped_no_seeker


def split_conversations(n: int, seed: int):
    ids = [f"esconv_{i:04d}" for i in range(n)]
    random.Random(seed).shuffle(ids)
    a, b = int(0.70 * n), int(0.85 * n)
    return {"train": sorted(ids[:a]), "val": sorted(ids[a:b]), "test": sorted(ids[b:])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if not RAW.exists():
        sys.exit(f"Missing {RAW}. Download ESConv.json from the thu-coai GitHub release.")
    if not NRC.exists():
        sys.exit(f"Missing {NRC}. Download NRC VAD v2 manually (see datasets/README.md).")
    lexicon, source = B.load_nrc_vad_if_present()
    assert source != "seed_lexicon", "NRC lexicon failed to load"

    convs = json.loads(RAW.read_text(encoding="utf-8"))
    examples, skipped = build_examples(convs, lexicon)
    split = split_conversations(len(convs), args.seed)
    where = {c: s for s, ids in split.items() for c in ids}
    for ex in examples:
        ex["split"] = where[ex["conv_id"]]
    # Phase cut points: terciles of the turn index over TRAIN examples only.
    tr_idx = sorted(ex["turn_index"] for ex in examples if ex["split"] == "train")
    cuts = (tr_idx[len(tr_idx) // 3], tr_idx[2 * len(tr_idx) // 3])
    for ex in examples:
        ex["phase"] = phase_by_turn(ex["turn_index"], cuts)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "esconv_strategy_bench.jsonl").open("w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
    (OUT_DIR / "esconv_split.json").write_text(
        json.dumps({"seed": args.seed, **split}, indent=1), encoding="utf-8")

    stats = {
        "seed": args.seed, "vad_source": source, "conversations": len(convs),
        "examples": len(examples), "phase_turn_index_cuts_early_mid_late": list(cuts),
        "supporter_turns_skipped_no_seeker_before": skipped,
        "by_split": {},
    }
    for s in ("train", "val", "test"):
        ex = [e for e in examples if e["split"] == s]
        stats["by_split"][s] = {
            "conversations": len(split[s]),
            "examples": len(ex),
            "strategy": {k: sum(e["strategy"] == k for e in ex) for k in STRATEGIES},
            "route_label": {k: sum(e["route_label"] == k for e in ex) for k in ROUTES},
            "phase": dict(Counter(e["phase"] for e in ex)),
            "with_delta_intensity": sum(e["delta_intensity"] is not None for e in ex),
            "with_next_feedback": sum(e["next_seeker_feedback"] is not None for e in ex),
        }
    stats["vad_no_word_matched_share"] = round(
        sum(e["vad"]["matched_words"] == 0 for e in examples) / len(examples), 4)
    (OUT_DIR / "esconv_bench_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
