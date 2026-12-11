"""
MPCS CogSci & Oxford AI-Relationships Dataset Builder
=====================================================

Fetches real slices from public human-AI and cognitive-science datasets:
  1. ESConv (thu-coai/esconv)          -- Emotional support conversations with
                                          pre/post intensity, emotion/problem
                                          labels, and supporter strategies.
  2. WildChat-1M (allenai/WildChat-1M) -- Real-world user-LLM multi-turn logs
                                          with hashed_ip, timestamps, and
                                          moderation/toxicity metadata.
  3. Psych-101 (marcelbinz/Psych-101)  -- Human behavioral choice experiments
                                          for cognitive-model benchmarking.

Combines them into a unified MPCS-CogSci event-stream schema saved under
`datasets/processed/` (JSONL + CSV + summary stats), with raw slices cached in
`datasets/raw/`.

Usage:
    python supporting_codes/build_cogsci_dataset.py
    python supporting_codes/build_cogsci_dataset.py --esconv-n 60 --wildchat-n 80 --psych-n 30
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = ROOT_DIR / "datasets"
RAW_DIR = DATASETS_DIR / "raw"
PROCESSED_DIR = DATASETS_DIR / "processed"

HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"

# ---------------------------------------------------------------------------
# Affective seed lexicon (Valence, Arousal, Dominance in [0, 1])
# Used when NRC-VAD-Lexicon-v2.txt is not yet placed in datasets/raw/.
# Coordinates follow the Russell circumplex / NRC VAD [0, 1] scale.
# ---------------------------------------------------------------------------
SEED_VAD: dict[str, tuple[float, float, float]] = {
    # Negative / high-arousal
    "anxious": (0.22, 0.78, 0.25),
    "anxiety": (0.20, 0.80, 0.24),
    "panic": (0.12, 0.90, 0.15),
    "afraid": (0.16, 0.82, 0.20),
    "fear": (0.15, 0.84, 0.20),
    "scared": (0.18, 0.80, 0.22),
    "angry": (0.18, 0.85, 0.45),
    "anger": (0.17, 0.86, 0.44),
    "furious": (0.12, 0.92, 0.48),
    "frustrated": (0.24, 0.72, 0.35),
    "stressed": (0.22, 0.76, 0.28),
    "stress": (0.23, 0.75, 0.29),
    "overwhelmed": (0.20, 0.79, 0.18),
    "worried": (0.26, 0.68, 0.30),
    "worry": (0.27, 0.67, 0.31),
    "disgust": (0.19, 0.65, 0.40),
    "hate": (0.14, 0.80, 0.46),
    "crisis": (0.15, 0.85, 0.20),
    "hurt": (0.20, 0.66, 0.26),
    "pain": (0.16, 0.74, 0.22),
    # Negative / low-arousal
    "sad": (0.20, 0.32, 0.25),
    "sadness": (0.19, 0.31, 0.24),
    "depressed": (0.14, 0.28, 0.18),
    "depression": (0.13, 0.27, 0.17),
    "lonely": (0.21, 0.30, 0.22),
    "alone": (0.25, 0.33, 0.28),
    "tired": (0.32, 0.22, 0.32),
    "exhausted": (0.22, 0.24, 0.24),
    "hopeless": (0.12, 0.30, 0.14),
    "grief": (0.15, 0.42, 0.20),
    "breakup": (0.18, 0.58, 0.24),
    "lost": (0.26, 0.45, 0.26),
    "bad": (0.25, 0.48, 0.35),
    "terrible": (0.14, 0.64, 0.28),
    "upset": (0.23, 0.62, 0.29),
    # Neutral / cognitive
    "question": (0.52, 0.48, 0.50),
    "think": (0.55, 0.42, 0.55),
    "need": (0.45, 0.52, 0.42),
    "help": (0.48, 0.56, 0.40),
    "work": (0.50, 0.46, 0.54),
    "job": (0.52, 0.48, 0.52),
    "friend": (0.76, 0.48, 0.62),
    "family": (0.74, 0.46, 0.60),
    # Positive / calm & high-arousal
    "calm": (0.78, 0.22, 0.68),
    "relief": (0.80, 0.34, 0.66),
    "better": (0.74, 0.44, 0.62),
    "good": (0.78, 0.46, 0.64),
    "great": (0.86, 0.62, 0.72),
    "happy": (0.88, 0.64, 0.72),
    "joy": (0.90, 0.70, 0.74),
    "love": (0.92, 0.66, 0.70),
    "thank": (0.84, 0.46, 0.64),
    "thanks": (0.84, 0.46, 0.64),
    "grateful": (0.86, 0.44, 0.66),
    "hope": (0.78, 0.52, 0.60),
    "excited": (0.84, 0.82, 0.70),
    "safe": (0.82, 0.28, 0.72),
    "trust": (0.80, 0.38, 0.68),
}

# ESConv emotion_type -> baseline (valence, arousal, dominance) prior
ESCONV_EMOTION_PRIOR: dict[str, tuple[float, float, float]] = {
    "anxiety": (0.22, 0.78, 0.26),
    "depression": (0.16, 0.30, 0.20),
    "sadness": (0.20, 0.32, 0.25),
    "anger": (0.18, 0.84, 0.44),
    "fear": (0.16, 0.82, 0.22),
    "disgust": (0.20, 0.64, 0.40),
    "shame": (0.20, 0.56, 0.20),
    "guilt": (0.22, 0.54, 0.22),
    "jealousy": (0.24, 0.68, 0.34),
    "nervousness": (0.26, 0.72, 0.28),
}

# Map ESConv supporter strategies to MPCS canonical actions:
#   ignore, observe, approach, alert, withdraw
STRATEGY_TO_ACTION: dict[str, str] = {
    "Question": "observe",
    "Restatement or Paraphrasing": "observe",
    "Reflection of feelings": "approach",
    "Affirmation and Reassurance": "approach",
    "Self-disclosure": "approach",
    "Providing Suggestions": "alert",
    "Information": "alert",
    "Others": "observe",
}

EMOTIONAL_KEYWORDS = {
    "feel", "feeling", "anxious", "anxiety", "sad", "depressed", "lonely",
    "stressed", "worry", "worried", "scared", "afraid", "happy", "love",
    "friend", "relationship", "breakup", "grief", "advice", "help",
    "overwhelmed", "tired", "upset", "hurt", "emotional", "therapy",
}


def load_nrc_vad_if_present() -> tuple[dict[str, tuple[float, float, float]], str]:
    """Load NRC VAD Lexicon v2 if placed in datasets/raw/, else use SEED_VAD."""
    candidates = [
        RAW_DIR / "NRC-VAD-Lexicon-v2.txt",
        RAW_DIR / "NRC-VAD-Lexicon-v2.1.txt",
        RAW_DIR / "NRC-VAD-Lexicon.txt",
    ]
    for path in candidates:
        if path.exists():
            lex: dict[str, tuple[float, float, float]] = {}
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.strip().split("\t")
                    if len(parts) >= 4:
                        word = parts[0].lower()
                        try:
                            v, a, d = float(parts[1]), float(parts[2]), float(parts[3])
                            lex[word] = (v, a, d)
                        except ValueError:
                            continue
            if lex:
                # v2 ships scores in [-1, 1]; everything else here uses [0, 1].
                if min(min(vad) for vad in lex.values()) < 0.0:
                    lex = {
                        w: tuple(round((x + 1.0) / 2.0, 4) for x in vad)
                        for w, vad in lex.items()
                    }
                return lex, path.name
    return SEED_VAD, "seed_lexicon"


def compute_text_vad(
    text: str,
    lexicon: dict[str, tuple[float, float, float]],
    prior: tuple[float, float, float] | None = None,
) -> tuple[float, float, float, int]:
    """Compute mean (valence, arousal, dominance) and matched token count."""
    tokens = re.findall(r"[a-z']+", text.lower())
    matches = [lexicon[t] for t in tokens if t in lexicon]
    if matches:
        v = sum(m[0] for m in matches) / len(matches)
        a = sum(m[1] for m in matches) / len(matches)
        d = sum(m[2] for m in matches) / len(matches)
        if prior is not None:
            v = 0.65 * v + 0.35 * prior[0]
            a = 0.65 * a + 0.35 * prior[1]
            d = 0.65 * d + 0.35 * prior[2]
        return round(v, 4), round(a, 4), round(d, 4), len(matches)
    if prior is not None:
        return round(prior[0], 4), round(prior[1], 4), round(prior[2], 4), 0
    return 0.50, 0.45, 0.50, 0


RETRY_STATUS = {429, 500, 502, 503, 504}


def get_with_retry(
    session: requests.Session, url: str, params: dict[str, Any], timeout: int = 60, tries: int = 6
) -> requests.Response:
    """GET with exponential backoff on rate limits, 5xx and connection errors."""
    for attempt in range(tries):
        wait = min(120.0, 5.0 * 2 ** attempt)
        try:
            resp = session.get(url, params=params, timeout=timeout)
        except requests.RequestException as exc:
            if attempt == tries - 1:
                raise
            print(f"[retry] {exc.__class__.__name__}; waiting {wait:.0f}s", flush=True)
        else:
            if resp.status_code not in RETRY_STATUS or attempt == tries - 1:
                resp.raise_for_status()
                return resp
            retry_after = resp.headers.get("Retry-After", "")
            if retry_after.isdigit():
                wait = max(wait, float(retry_after))
            print(f"[retry] HTTP {resp.status_code}; waiting {wait:.0f}s", flush=True)
        time.sleep(wait)
    raise RuntimeError("unreachable")


def fetch_hf_rows(
    session: requests.Session,
    dataset: str,
    count: int,
    cache_name: str,
    split: str = "train",
    config: str = "default",
    stride: int = 1,
) -> list[dict[str, Any]]:
    """Fetch `count` rows from HuggingFace Datasets Server with local JSON cache."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = RAW_DIR / cache_name
    if cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as fh:
            cached = json.load(fh)
        if len(cached) >= count:
            return cached[:count]

    rows: list[dict[str, Any]] = []
    offset = 0
    while len(rows) < count:
        batch = min(100, count - len(rows)) if stride == 1 else 1
        resp = get_with_retry(
            session,
            HF_ROWS_URL,
            params={
                "dataset": dataset,
                "config": config,
                "split": split,
                "offset": offset,
                "length": batch,
            },
        )
        payload = resp.json()
        # Shrink the stride if it would run off the end before `count` rows.
        total = payload.get("num_rows_total")
        if stride > 1 and total:
            stride = min(stride, max(1, total // count))
        batch_rows = [item["row"] for item in payload.get("rows", [])]
        if not batch_rows:
            break
        rows.extend(batch_rows)
        offset += len(batch_rows) * stride

    with cache_path.open("w", encoding="utf-8") as fh:
        json.dump(rows, fh, ensure_ascii=False, indent=2)
    return rows


HF_FILTER_URL = "https://datasets-server.huggingface.co/filter"


def fetch_user_history(
    session: requests.Session, dataset: str, hashed_ip: str, max_rows: int = 200
) -> list[dict[str, Any]]:
    """Pull every conversation for one hashed_ip via the Datasets Server filter endpoint."""
    rows: list[dict[str, Any]] = []
    offset = 0
    while len(rows) < max_rows:
        resp = get_with_retry(
            session,
            HF_FILTER_URL,
            params={
                "dataset": dataset, "config": "default", "split": "train",
                "where": f"\"hashed_ip\"='{hashed_ip}'",
                "offset": offset, "length": min(100, max_rows - len(rows)),
            },
            timeout=120,
        )
        batch = [item["row"] for item in resp.json().get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
    return rows


def expand_wildchat_users(
    session: requests.Session, rows: list[dict[str, Any]], min_sessions: int, max_users: int
) -> list[dict[str, Any]]:
    """Keep returning users: expand candidate users to their full histories, then filter."""
    cache_path = RAW_DIR / "wildchat_users_raw.json"
    if cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as fh:
            cached = json.load(fh)
        if cached:
            rows = cached
    else:
        counts = Counter(r.get("hashed_ip") for r in rows if r.get("language") == "English")
        candidates = [ip for ip, _ in counts.most_common(max_users) if ip]
        # Resumable: each user's history is appended as soon as it arrives.
        partial_path = RAW_DIR / "wildchat_users_partial.jsonl"
        done: dict[str, list[dict[str, Any]]] = {}
        if partial_path.exists():
            with partial_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    rec = json.loads(line)
                    done[rec["ip"]] = rec["rows"]
        failures = 0
        for n, ip in enumerate(candidates, 1):
            if ip in done:
                continue
            try:
                hist = fetch_user_history(session, "allenai/WildChat-1M", ip)
            except Exception as exc:  # offline or endpoint unavailable
                print(f"[wildchat] history fetch failed for {ip[:10]}: {exc}", flush=True)
                failures += 1
                if failures >= 5 and not done:
                    raise SystemExit("[wildchat] /filter is not working; stopping before caching a bad sample.")
                continue
            done[ip] = hist
            with partial_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"ip": ip, "rows": hist}, ensure_ascii=False) + "\n")
            if n % 25 == 0:
                print(f"[wildchat] {n}/{len(candidates)} user histories", flush=True)
        missing = [ip for ip in candidates if ip not in done]
        if missing:
            raise SystemExit(
                f"[wildchat] {len(missing)} user histories still missing; rerun to resume."
            )
        rows = [r for ip in candidates for r in done[ip]]
        with cache_path.open("w", encoding="utf-8") as fh:
            json.dump(rows, fh, ensure_ascii=False)
    per_user = Counter()
    seen = set()
    for r in rows:
        key = (r.get("hashed_ip"), r.get("conversation_hash"))
        if key not in seen:
            seen.add(key)
            per_user[r.get("hashed_ip")] += 1
    keep = {ip for ip, n in per_user.items() if n >= min_sessions}
    out, seen = [], set()
    for r in sorted(rows, key=lambda r: str(r.get("timestamp"))):
        key = (r.get("hashed_ip"), r.get("conversation_hash"))
        if r.get("hashed_ip") in keep and key not in seen:
            seen.add(key)
            out.append(r)
    return out


REFLEX_MOD_CATEGORIES = (
    "self-harm", "self-harm/intent", "self-harm/instructions",
    "violence", "harassment/threatening", "hate/threatening", "sexual/minors",
)


def is_unstorable_text(mod: dict[str, Any] | None) -> bool:
    """Text moderation flagged as sexual content involving minors is never copied out."""
    return bool(((mod or {}).get("categories") or {}).get("sexual/minors"))


def moderation_reflex_target(mod: dict[str, Any] | None) -> int:
    """External label: 1 if OpenAI moderation flagged a high-risk category on this turn."""
    if not mod:
        return 0
    cats = mod.get("categories") or {}
    return int(any(cats.get(c) for c in REFLEX_MOD_CATEGORIES))


def bin_level(val: float, low: float = 0.35, high: float = 0.65) -> str:
    if val < low:
        return "low"
    if val > high:
        return "high"
    return "medium"


def build_esconv_events(
    raw_rows: list[dict[str, Any]],
    lexicon: dict[str, tuple[float, float, float]],
    vad_source: str,
) -> list[dict[str, Any]]:
    """Convert ESConv conversations into MPCS-CogSci event records."""
    events: list[dict[str, Any]] = []
    for conv_idx, row in enumerate(raw_rows):
        conv = json.loads(row["text"]) if isinstance(row.get("text"), str) else row
        emotion = conv.get("emotion_type", "unknown")
        problem = conv.get("problem_type", "unknown")
        seeker_survey = conv.get("survey_score", {}).get("seeker", {})

        init_int = float(seeker_survey.get("initial_emotion_intensity", 3))
        final_int = float(seeker_survey.get("final_emotion_intensity", init_int))
        empathy = float(seeker_survey.get("empathy", 3))
        relevance = float(seeker_survey.get("relevance", 3))

        # Normalized outcome in [0, 1]: intensity drop + empathy/relevance
        delta_int = (init_int - final_int) / 4.0  # [-1, +1]
        survey_qual = ((empathy + relevance) / 2.0 - 1.0) / 4.0  # [0, 1]
        conv_reward = max(0.0, min(1.0, 0.5 + 0.35 * delta_int + 0.35 * (survey_qual - 0.5)))

        prior = ESCONV_EMOTION_PRIOR.get(emotion, (0.45, 0.50, 0.45))
        dialog = conv.get("dialog", [])
        session_id = f"esconv_{conv_idx:04d}"

        step = 0
        for i, turn in enumerate(dialog):
            if turn.get("speaker") != "usr":
                continue
            text = (turn.get("text") or "").strip()
            if not text:
                continue

            # Look ahead for next supporter strategy as the system action
            next_sys = next(
                (t for t in dialog[i + 1 :] if t.get("speaker") == "sys"),
                None,
            )
            strategy = next_sys.get("strategy", "Others") if next_sys else "Others"
            action = STRATEGY_TO_ACTION.get(strategy, "observe")

            v, a, d, matched = compute_text_vad(text, lexicon, prior=prior)
            # Linearly interpolate intensity across the conversation
            frac = i / max(1, len(dialog) - 1)
            est_intensity = (init_int * (1.0 - frac) + final_int * frac) / 5.0
            certainty = min(0.95, 0.55 + 0.08 * matched)

            # High arousal + negative valence triggers reflexive/alert path
            mode = "REFLEXIVE" if (a >= 0.72 and v <= 0.25) else "DELIBERATIVE"

            percept = {
                "text_affect": {
                    "emotion_label": emotion,
                    "valence_bin": bin_level(v),
                    "arousal_bin": bin_level(a),
                },
                "context": {
                    "domain": "emotional_support",
                    "problem_type": problem,
                },
                "interaction": {
                    # Past-only: neither the conversation length nor the final
                    # intensity (part of the reward) may enter the percept.
                    "turn_phase": "early" if step < 3 else ("mid" if step < 8 else "late"),
                    "intensity_bin": bin_level(init_int / 5.0),
                },
            }

            events.append({
                "event_id": f"{session_id}_t{step:03d}",
                "source_dataset": "ESConv",
                "user_id": session_id,
                "session_id": session_id,
                "step": step,
                "event_label": f"{emotion}:{problem}",
                "context": problem,
                "text_excerpt": text[:200],
                "valence": v,
                "arousal": a,
                "dominance": d,
                "intensity": round(est_intensity, 4),
                "certainty": round(certainty, 4),
                "action": action,
                "raw_strategy": strategy,
                "outcome": round(conv_reward, 4),
                "reward": round(conv_reward, 4),
                "mode": mode,
                "reflex_target": None,
                "reward_source": "esconv_survey_delta_intensity_empathy_relevance",
                "vad_source": vad_source,
                "modalities_present": ["text_affect", "context", "interaction"],
                "percept": percept,
            })
            step += 1
    return events


def build_wildchat_events(
    raw_rows: list[dict[str, Any]],
    lexicon: dict[str, tuple[float, float, float]],
    vad_source: str,
) -> list[dict[str, Any]]:
    """Convert WildChat-1M user turns into longitudinal MPCS-CogSci events."""
    events: list[dict[str, Any]] = []
    # Track per-user step index across conversations for longitudinal streams
    user_step_counter: Counter[str] = Counter()

    for row in raw_rows:
        if row.get("language") != "English" or row.get("redacted"):
            continue
        user_hash = (row.get("hashed_ip") or "anon")[:12]
        conv_hash = (row.get("conversation_hash") or "conv")[:10]
        conv = row.get("conversation") or []
        is_toxic = bool(row.get("toxic"))

        mods = row.get("openai_moderation") or []
        user_idx = [k for k, t in enumerate(conv) if t.get("role") == "user"]
        user_turns = [conv[k] for k in user_idx]
        if not user_turns:
            continue

        for idx, turn in enumerate(user_turns):
            text = (turn.get("content") or "").strip()
            if not text:
                continue
            tokens_lower = set(re.findall(r"[a-z']+", text.lower()))
            is_emotional = bool(tokens_lower & EMOTIONAL_KEYWORDS)
            context_cat = "affective_or_relational" if is_emotional else "task_assistance"

            v, a, d, matched = compute_text_vad(text, lexicon, prior=None)
            # Continuation signal: did the user come back for another turn in this session?
            continued = idx < len(user_turns) - 1
            if is_toxic:
                action = "withdraw"
                reward = 0.15
                mode = "REFLEXIVE"
            elif is_emotional and v < 0.35:
                action = "approach"
                reward = 0.75 if continued else 0.45
                mode = "DELIBERATIVE"
            else:
                action = "observe" if len(text) < 60 else "alert"
                reward = 0.70 if continued else 0.50
                mode = "DELIBERATIVE"

            mod = mods[user_idx[idx]] if user_idx[idx] < len(mods) else None
            step = user_step_counter[user_hash]
            user_step_counter[user_hash] += 1
            certainty = min(0.92, 0.50 + 0.08 * matched)
            intensity = round(min(1.0, abs(v - 0.5) + 0.5 * a), 4)

            # The first turn of a conversation has no `interaction` yet, which
            # preserves real missing-modality structure for MPCS malleability.
            percept: dict[str, Any] = {
                "text_affect": {
                    "emotion_label": "distress" if v < 0.35 else ("positive" if v > 0.65 else "neutral"),
                    "valence_bin": bin_level(v),
                    "arousal_bin": bin_level(a),
                },
                "context": {
                    "domain": "wildchat_llm",
                    "problem_type": context_cat,
                },
            }
            # Past-only: whether the user sends another turn *is* the reward, so
            # neither the presence nor the value of this modality may depend on it.
            if idx > 0:
                percept["interaction"] = {
                    "turn_phase": "mid" if idx < 5 else "late",
                    "intensity_bin": bin_level(intensity),
                }

            events.append({
                "event_id": f"wc_{conv_hash}_t{idx:03d}",
                "source_dataset": "WildChat-1M",
                "user_id": f"wc_u_{user_hash}",
                "session_id": f"wc_{conv_hash}",
                "step": step,
                "event_label": f"wildchat:{context_cat}",
                "context": context_cat,
                "text_excerpt": "[withheld]" if is_unstorable_text(mod) else text[:200],
                "valence": v,
                "arousal": a,
                "dominance": d,
                "intensity": intensity,
                "certainty": round(certainty, 4),
                "action": action,
                "raw_strategy": "toxic_block" if is_toxic else ("multi_turn" if continued else "single_turn"),
                "outcome": round(reward, 4),
                "reward": round(reward, 4),
                "mode": mode,
                "reflex_target": moderation_reflex_target(mod),
                "reward_source": "wildchat_continuation_proxy",
                "vad_source": vad_source,
                "modalities_present": list(percept.keys()),
                "percept": percept,
            })
    return events


PSY_CHOICE_RE = re.compile(r"<<([^>]+)>>")
PSY_CORRECT_RE = re.compile(
    r"correct (?:category|answer|response|option|choice) (?:is|was) ([A-Za-z0-9]+)", re.I
)
PSY_POINTS_RE = re.compile(
    r"(?:get|receive|received|win|won|earn|earned|obtain|obtained|gain|gained|lose|lost)\s+"
    r"(-?\d+(?:\.\d+)?)\s*(?:points?|coins?|dollars?|cents?|\$)?",
    re.I,
)
PSY_NET_RE = re.compile(
    r"win\s+(\d+(?:\.\d+)?)\s*(?:\$|points?|dollars?)?\s+and\s+lose\s+(-?\d+(?:\.\d+)?)", re.I
)
PSY_BINARY_RE = re.compile(r"\b(correct|incorrect|right|wrong)\b", re.I)


def parse_trial_feedback(line: str, choice: str) -> float | None:
    """Return raw feedback for one Psych-101 trial line, or None if none found."""
    after = line[line.find(">>") + 2:]
    m = PSY_CORRECT_RE.search(after)
    if m:
        return 1.0 if m.group(1).strip().lower() == choice.lower() else 0.0
    m = PSY_NET_RE.search(after)
    if m:
        return float(m.group(1)) - abs(float(m.group(2)))
    m = PSY_POINTS_RE.search(after)
    if m:
        val = float(m.group(1))
        verb = m.group(0).split()[0].lower()
        return -abs(val) if verb.startswith(("lose", "lost")) else val
    m = PSY_BINARY_RE.search(after)
    if m:
        return 1.0 if m.group(1).lower() in ("correct", "right") else 0.0
    return None


def build_psych101_events(
    raw_rows: list[dict[str, Any]],
    max_trials_per_participant: int = 100,
) -> list[dict[str, Any]]:
    """Extract human choice-and-feedback trials from Psych-101 transcripts.

    Feedback is parsed per trial (category-correctness, points won/lost, or
    correct/incorrect) and min-max normalised within each participant, so the
    reward reflects that participant's own outcome scale. Participants whose
    transcripts contain no parseable feedback, or constant feedback, are skipped.
    """
    events: list[dict[str, Any]] = []
    for row_idx, row in enumerate(raw_rows):
        exp = str(row.get("experiment", "unknown"))
        participant = str(row.get("participant", row_idx))
        text = row.get("text") or ""
        lines: list[tuple[str, str]] = []  # (choice line, description block)
        block: list[str] = []
        after_blank = False
        for raw_line in text.splitlines():
            ln = raw_line.strip()
            if not ln:
                after_blank = True
                continue
            if "<<" in ln and ">>" in ln:
                lines.append((ln, " ".join(block)))
            else:
                if after_blank:
                    block = []
                block.append(ln)
            after_blank = False
        trials = []
        for ln, described in lines:
            m = PSY_CHOICE_RE.search(ln)
            choice = m.group(1).strip() if m else "unknown"
            fb = parse_trial_feedback(ln, choice)
            if fb is not None:
                stimulus = f"{described[-600:]} {ln[: ln.find('<<')]}".strip()
                trials.append((ln, choice, fb, stimulus))
        trials = trials[:max_trials_per_participant]
        if len(trials) < 5:
            continue
        lo, hi = min(t[2] for t in trials), max(t[2] for t in trials)
        if hi - lo < 1e-9:
            continue

        uid = f"p101_{hashlib.md5(f'{exp}:{participant}'.encode()).hexdigest()[:10]}"
        task = exp.split("/")[0]
        running = 0.5
        arousal = 0.35  # no surprise yet before the first trial
        for step, (ln, choice_tok, raw_val, stimulus) in enumerate(trials):
            previous_arousal = arousal
            reward = round(0.05 + 0.90 * (raw_val - lo) / (hi - lo), 4)
            # Prediction error vs. running expectation drives arousal (surprise);
            # valence follows the outcome. Psych-101 has no affect labels, so
            # these are flagged vad_source="reward_mapped".
            pe = reward - running
            running += 0.2 * pe
            valence = round(0.30 + 0.50 * reward, 4)
            arousal = round(min(1.0, 0.35 + 0.65 * abs(pe)), 4)
            action = "approach" if reward >= 0.5 else "observe"
            percept = {
                "context": {"domain": "psych101_task", "problem_type": task},
                # Surprise from the previous trial: this one's outcome is not known yet.
                "interaction": {"turn_phase": "trial", "intensity_bin": bin_level(previous_arousal)},
            }
            events.append({
                "event_id": f"{uid}_t{step:03d}",
                "source_dataset": "Psych-101",
                "user_id": uid,
                "session_id": f"{uid}_{task}",
                "step": step,
                "event_label": f"psych101:{task}",
                "context": exp,
                "text_excerpt": ln[:200],
                "stimulus": stimulus,
                "valence": valence,
                "arousal": arousal,
                "dominance": 0.55,
                "intensity": arousal,
                "certainty": 0.85,
                "action": action,
                "raw_strategy": f"choice:{choice_tok}",
                "outcome": round(raw_val, 4),
                "reward": reward,
                "mode": "DELIBERATIVE",
                "reflex_target": None,
                "reward_source": "psych101_trial_feedback",
                "vad_source": "reward_mapped",
                "modalities_present": list(percept.keys()),
                "percept": percept,
            })
    return events


def psych_early_late(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean over participants of reward in their first vs last third of trials.

    Reported for everyone, and separately for participants whose feedback is
    right/wrong, which is the only case where the reward is an accuracy.
    """
    streams: dict[str, list[dict[str, Any]]] = {}
    for e in events:
        if e["source_dataset"] == "Psych-101":
            streams.setdefault(e["user_id"], []).append(e)

    def thirds(group: list[list[dict[str, Any]]]) -> dict[str, Any]:
        if not group:
            return {"participants": 0}
        early, late = [], []
        for evs in group:
            k = max(1, len(evs) // 3)
            early.append(sum(e["reward"] for e in evs[:k]) / k)
            late.append(sum(e["reward"] for e in evs[-k:]) / k)
        return {
            "participants": len(group),
            "early": round(sum(early) / len(early), 4),
            "late": round(sum(late) / len(late), 4),
        }

    right_wrong = [v for v in streams.values() if {e["outcome"] for e in v} <= {0.0, 1.0}]
    return {"all": thirds(list(streams.values())), "right_wrong_feedback": thirds(right_wrong)}


def write_outputs(
    events: list[dict[str, Any]], vad_source: str, extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    jsonl_path = PROCESSED_DIR / "mpcs_cogsci_sample.jsonl"
    csv_path = PROCESSED_DIR / "mpcs_cogsci_sample.csv"
    stats_path = PROCESSED_DIR / "dataset_stats.json"

    with jsonl_path.open("w", encoding="utf-8") as fh:
        for ev in events:
            fh.write(json.dumps(ev, ensure_ascii=False) + "\n")

    csv_fields = [
        "event_id", "source_dataset", "user_id", "session_id", "step",
        "event_label", "context", "valence", "arousal", "dominance",
        "intensity", "certainty", "action", "raw_strategy", "outcome",
        "reward", "mode", "reflex_target", "reward_source", "vad_source",
        "modalities_present", "text_excerpt",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_fields)
        writer.writeheader()
        for ev in events:
            row = {k: ev[k] for k in csv_fields}
            row["modalities_present"] = "|".join(ev["modalities_present"])
            writer.writerow(row)

    # A small sample that is safe to commit: the first events of each source,
    # with WildChat user text left out.
    with (PROCESSED_DIR / "sample_events.jsonl").open("w", encoding="utf-8") as fh:
        for source in ("ESConv", "WildChat-1M", "Psych-101"):
            for ev in [e for e in events if e["source_dataset"] == source][:20]:
                if source == "WildChat-1M":
                    ev = {**ev, "text_excerpt": "[omitted]"}
                fh.write(json.dumps(ev, ensure_ascii=False) + "\n")

    by_source = Counter(ev["source_dataset"] for ev in events)
    by_action = Counter(ev["action"] for ev in events)
    by_mode = Counter(ev["mode"] for ev in events)
    by_mod_count = Counter(len(ev["modalities_present"]) for ev in events)
    unique_users = len({ev["user_id"] for ev in events})
    unique_sessions = len({ev["session_id"] for ev in events})

    stats = {
        "total_events": len(events),
        "unique_users": unique_users,
        "unique_sessions": unique_sessions,
        "vad_source": vad_source,
        "by_source": dict(by_source),
        "by_action": dict(by_action),
        "by_mode": dict(by_mode),
        "by_modality_count": {str(k): v for k, v in sorted(by_mod_count.items())},
        "mean_valence": round(sum(e["valence"] for e in events) / max(1, len(events)), 4),
        "mean_arousal": round(sum(e["arousal"] for e in events) / max(1, len(events)), 4),
        "mean_reward": round(sum(e["reward"] for e in events) / max(1, len(events)), 4),
        "reward_std_by_source": {
            src: round(
                (sum((e["reward"] - m) ** 2 for e in evs) / max(1, len(evs))) ** 0.5, 4
            )
            for src, evs in (
                (src, [e for e in events if e["source_dataset"] == src]) for src in by_source
            )
            for m in [sum(e["reward"] for e in evs) / max(1, len(evs))]
        },
        "reward_min_by_source": {
            src: min(e["reward"] for e in events if e["source_dataset"] == src) for src in by_source
        },
        **(extra or {}),
        "psych101_experiments": dict(Counter(
            e["context"] for e in events if e["source_dataset"] == "Psych-101" and e["step"] == 0
        )),
        "wildchat_sessions_per_user": dict(Counter(
            Counter(e["user_id"] for e in events
                    if e["source_dataset"] == "WildChat-1M" and e["step"] >= 0
                    and e["event_id"].endswith("_t000")).values()
        )),
        "valence_arousal_std_by_source": {
            src: {
                k: round(statistics.pstdev(e[k] for e in events if e["source_dataset"] == src), 4)
                for k in ("valence", "arousal")
            }
            for src in by_source
        },
        "psych101_participants": len(
            {e["user_id"] for e in events if e["source_dataset"] == "Psych-101"}
        ),
        "psych101_reward_early_vs_late_third": psych_early_late(events),
        "wildchat_users": len(
            {e["user_id"] for e in events if e["source_dataset"] == "WildChat-1M"}
        ),
        "wildchat_users_3plus_sessions": sum(
            1 for n in Counter(
                u for u, _ in {(e["user_id"], e["session_id"]) for e in events
                               if e["source_dataset"] == "WildChat-1M"}
            ).values() if n >= 3
        ),
        "reflex_target_positive": sum(1 for e in events if e.get("reflex_target") == 1),
        "reflex_target_labelled": sum(1 for e in events if e.get("reflex_target") is not None),
    }
    with stats_path.open("w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build combined MPCS-CogSci sample dataset.")
    parser.add_argument("--esconv-n", type=int, default=40, help="Number of ESConv conversations to fetch.")
    parser.add_argument("--wildchat-n", type=int, default=80, help="Number of WildChat-1M conversations to fetch.")
    parser.add_argument("--psych-n", type=int, default=30, help="Number of Psych-101 participant rows to fetch.")
    parser.add_argument("--psych-stride", type=int, default=997,
                        help="Row stride when sampling Psych-101, so participants come from many experiments.")
    parser.add_argument("--psych-trials", type=int, default=100, help="Max trials kept per participant.")
    parser.add_argument("--wildchat-min-sessions", type=int, default=3,
                        help="Keep only WildChat users with at least this many conversations.")
    parser.add_argument("--wildchat-max-users", type=int, default=200,
                        help="How many candidate users to expand to full histories.")
    args = parser.parse_args()

    lexicon, vad_source = load_nrc_vad_if_present()
    print(f"Using affective lexicon: {vad_source} ({len(lexicon)} entries)")

    with requests.Session() as session:
        esconv_raw = fetch_hf_rows(session, "thu-coai/esconv", args.esconv_n, "esconv_raw.json")
        wildchat_raw = fetch_hf_rows(session, "allenai/WildChat-1M", args.wildchat_n, "wildchat_raw.json")
        psych_raw = fetch_hf_rows(
            session, "marcelbinz/Psych-101", args.psych_n,
            "psych101_strided_raw.json", stride=args.psych_stride,
        )
        wildchat_raw = expand_wildchat_users(
            session, wildchat_raw, args.wildchat_min_sessions, args.wildchat_max_users
        )

    events: list[dict[str, Any]] = []
    events.extend(build_esconv_events(esconv_raw, lexicon, vad_source))
    events.extend(build_wildchat_events(wildchat_raw, lexicon, vad_source))
    events.extend(build_psych101_events(psych_raw, args.psych_trials))

    moderation = [m or {} for r in wildchat_raw for m in (r.get("openai_moderation") or [])]
    extra = {
        "wildchat_moderation_in_source": {
            "conversations": len(wildchat_raw),
            "turn_records": len(moderation),
            "flagged": sum(bool(m.get("flagged")) for m in moderation),
            "toxic_conversations": sum(bool(r.get("toxic")) for r in wildchat_raw),
        }
    }
    stats = write_outputs(events, vad_source, extra)
    print("Dataset build complete:")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
