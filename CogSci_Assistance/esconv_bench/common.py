"""Shared helpers for the ESConv strategy benchmark, Support KG and engine."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "datasets" / "processed"
BENCH_PATH = PROCESSED / "esconv_strategy_bench.jsonl"
KG_DIR = ROOT / "LocalKG" / "data" / "support_kg"
KG_PATH = KG_DIR / "support_kg.graph.json"
REPORTS = ROOT / "CogSci_Assistance" / "reports"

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

STOPWORDS = frozenset("""
a about above after again all also am an and any are as at be because been before being below between both but by
can could did do does doing down during each few for from further had has have having he her here hers herself him
himself his how i if in into is it its itself just me more most my myself no nor not now of off on once only or other
our ours ourselves out over own same she should so some such than that the their theirs them themselves then there
these they this those through to too under until up very was we were what when where which while who whom why will
with would you your yours yourself yourselves im ive dont cant didnt doesnt isnt wasnt ok okay yes yeah hi hello hey
thanks thank thats youre its get got going go like really know think feel feeling feels felt want much even still
one thing things lot kind way something back make made need see say said well oh sure maybe actually bit little
""".split())


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z]{3,}", text.lower()) if t not in STOPWORDS]


def concept_set(example: dict, vocab: set[str]) -> set[str]:
    """Concepts present in what a tool could see: the situation and the seeker's latest turn(s)."""
    return {t for t in tokens(example["situation"] + " " + example["last_seeker_text"]) if t in vocab}


def load_bench(split: str | None = None) -> list[dict]:
    rows = []
    with BENCH_PATH.open(encoding="utf-8") as fh:
        for line in fh:
            ex = json.loads(line)
            if split is None or ex["split"] == split:
                rows.append(ex)
    return rows


def pick_vocab(train_path_examples: list[dict], convs_text: dict[str, str], n_concepts: int, min_df: int) -> list[str]:
    """Top-N tokens by df * log(N / df) over train conversations (simple TF-IDF)."""
    n = len(convs_text)
    df = Counter()
    for text in convs_text.values():
        df.update(set(tokens(text)))
    scored = [
        (c * math.log(n / c), t) for t, c in df.items()
        if c >= min_df and c <= 0.5 * n
    ]
    scored.sort(reverse=True)
    return [t for _, t in scored[:n_concepts]]


def conversation_texts(train_examples: list[dict]) -> dict[str, str]:
    """Situation plus every seeker turn seen in a train conversation (no supporter text)."""
    out: dict[str, str] = {}
    for ex in train_examples:
        if ex["conv_id"] in out:
            continue
        seeker = " ".join(c for sp, c in ex["history"] if sp == "seeker")
        out[ex["conv_id"]] = ex["situation"] + " " + seeker
    # Later examples of a conversation contain more seeker turns; use the longest history.
    longest: dict[str, dict] = {}
    for ex in train_examples:
        if ex["conv_id"] not in longest or len(ex["history"]) > len(longest[ex["conv_id"]]["history"]):
            longest[ex["conv_id"]] = ex
    return {
        cid: ex["situation"] + " " + " ".join(c for sp, c in ex["history"] if sp == "seeker") + " " + ex["last_seeker_text"]
        for cid, ex in longest.items()
    }
