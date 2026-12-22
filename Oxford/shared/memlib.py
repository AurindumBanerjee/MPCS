"""
Shared memory/retrieval library for the Oxford experiments (adapters only; the
MPCS engine files are not modified).

What is here
  tokens / NRC VAD loader              text -> content tokens, affect lookup
  Corpus                               memories (turns or sessions) with dates and VAD
  Retriever                            four ways of fetching memories for a query:
      bm25_exact     exhaustive lexical scoring over every memory (the exact reference)
      kg_reflex      concept-graph candidate generation: only the rarest query concepts,
                     only memories linked to them (1 hop)
      kg_deliberate  concept-graph spreading activation: query concepts plus their
                     strongest co-occurring concepts (2 hops), optional recency and
                     VAD-congruence terms, scored exhaustively
      mpcs           routes each query to reflex or deliberate; can hold back
  metrics                              recall@K, MRR, AUROC, bootstrap, latency

Everything is NumPy + the standard library (scikit-learn, SciPy and an embedding
model are not installed on this machine). Retrieval is therefore lexical: this is a
limitation to state, not a hidden choice.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
NRC_PATH = REPO / "datasets" / "raw" / "NRC-VAD-Lexicon-v2.txt"

STOP = frozenset(
    "a an the and or but if then so of to in on at for with about as by from into is are was were be been "
    "being am do does did have has had i me my mine you your yours he she it its we our they them their this "
    "that these those there here not no yes can could would should will just very really also than too what "
    "when where who whom why how which while up out over under again more most some any all each other such "
    "only own same s t don now im ive id ill dont didnt doesnt cant wont isnt wasnt thats theres get got like "
    "one two well oh yeah ok okay hey hi hello thanks thank please much many lot lots".split()
)
_TOK = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def tokens(text: str) -> list[str]:
    return [w.replace("'", "") for w in _TOK.findall(text.lower()) if w not in STOP and len(w) > 1]


# ----------------------------------------------------------------------------- affect
_VAD_CACHE: dict[str, tuple[float, float, float]] | None = None


def load_vad() -> dict[str, tuple[float, float, float]]:
    """NRC VAD v2.x, rescaled from [-1, 1] to [0, 1]."""
    global _VAD_CACHE
    if _VAD_CACHE is None:
        lex: dict[str, tuple[float, float, float]] = {}
        with NRC_PATH.open("r", encoding="utf-8") as fh:
            next(fh)
            for line in fh:
                p = line.rstrip("\n").split("\t")
                if len(p) >= 4:
                    try:
                        lex[p[0].lower()] = tuple((float(x) + 1) / 2 for x in p[1:4])  # type: ignore[assignment]
                    except ValueError:
                        pass
        _VAD_CACHE = lex
    return _VAD_CACHE


def text_vad(toks: list[str]) -> tuple[float, float, float, int]:
    """Mean VAD over tokens found in the lexicon; (0.5, 0.5, 0.5, 0) when none are."""
    lex = load_vad()
    hits = [lex[t] for t in toks if t in lex]
    if not hits:
        return 0.5, 0.5, 0.5, 0
    a = np.mean(hits, axis=0)
    return float(a[0]), float(a[1]), float(a[2]), len(hits)


# ----------------------------------------------------------------------------- corpus
@dataclass
class Corpus:
    """A set of memories. `ids` are caller-chosen keys; `times` are days (float) or None."""
    ids: list
    texts: list[str]
    times: np.ndarray | None = None
    toks: list[list[str]] = field(default_factory=list)
    vad: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not self.toks:
            self.toks = [tokens(t) for t in self.texts]

    def __len__(self) -> int:
        return len(self.ids)

    def with_vad(self) -> "Corpus":
        self.vad = np.array([text_vad(t)[:3] for t in self.toks], dtype=np.float32)
        return self


# ----------------------------------------------------------------------------- index
class Index:
    """BM25 postings plus a concept graph (memory-concept links and concept co-occurrence)."""

    def __init__(self, corpus: Corpus, k1: float = 1.2, b: float = 0.75, n_neighbours: int = 8) -> None:
        t0 = time.perf_counter()
        self.c = corpus
        self.N = len(corpus)
        self.k1, self.b = k1, b
        self.dl = np.array([len(t) for t in corpus.toks], dtype=np.float32)
        self.avgdl = float(self.dl.mean()) if self.N else 1.0
        post: dict[str, list] = defaultdict(lambda: ([], []))
        for i, tk in enumerate(corpus.toks):
            for w, c in Counter(tk).items():
                ids, tf = post[w]
                ids.append(i)
                tf.append(c)
        self.df = {w: len(v[0]) for w, v in post.items()}
        self.idf = {w: math.log(1 + (self.N - d + 0.5) / (d + 0.5)) for w, d in self.df.items()}
        norm = (1 - b) + b * self.dl / self.avgdl
        self.post: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for w, (ids, tf) in post.items():
            ids_a = np.asarray(ids, dtype=np.int32)
            tf_a = np.asarray(tf, dtype=np.float32)
            # BM25 term contribution per memory, without the query-side weight
            self.post[w] = (ids_a, tf_a * (k1 + 1) / (tf_a + k1 * norm[ids_a]))
        self.build_s = time.perf_counter() - t0
        self._nbr: dict[str, list[tuple[str, float]]] = {}
        self.n_neighbours = n_neighbours
        self._cooc_built = False

    # -- concept graph --------------------------------------------------------
    def _build_cooc(self) -> None:
        """Concept-concept edges: PMI-like co-occurrence within a memory, strongest few per concept."""
        t0 = time.perf_counter()
        cooc: dict[str, Counter] = defaultdict(Counter)
        for tk in self.c.toks:
            u = sorted({w for w in tk if 2 <= self.df.get(w, 0) <= max(3, self.N // 20)},
                       key=lambda w: (self.df[w], w))[:30]  # the 30 rarest concepts of the memory
            for i in range(len(u)):
                for j in range(i + 1, len(u)):
                    cooc[u[i]][u[j]] += 1
                    cooc[u[j]][u[i]] += 1
        for w, cn in cooc.items():
            sc = []
            for v, c in cn.items():
                if c >= 2:
                    pmi = math.log(c * self.N / (self.df[w] * self.df[v]))
                    if pmi > 0:
                        sc.append((v, pmi))
            sc.sort(key=lambda x: -x[1])
            self._nbr[w] = sc[: self.n_neighbours]
        self._cooc_built = True
        self.cooc_s = time.perf_counter() - t0

    def neighbours(self, w: str) -> list[tuple[str, float]]:
        if not self._cooc_built:
            self._build_cooc()
        return self._nbr.get(w, [])

    # -- scoring --------------------------------------------------------------
    def score_terms(self, weights: dict[str, float], cand_only: bool = False):
        """BM25 over weighted query terms. Returns (scores over all N, or (ids, scores) if cand_only)."""
        if cand_only:
            acc: dict[int, float] = {}
            parts = []
            for w, qw in sorted(weights.items()):  # fixed order: set order differs between processes
                p = self.post.get(w)
                if p is not None:
                    parts.append((p[0], p[1] * (self.idf[w] * qw)))
            if not parts:
                return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
            ids = np.concatenate([p[0] for p in parts])
            val = np.concatenate([p[1] for p in parts])
            uniq, inv = np.unique(ids, return_inverse=True)
            return uniq, np.bincount(inv, weights=val, minlength=len(uniq)).astype(np.float32)
        s = np.zeros(self.N, dtype=np.float32)
        for w, qw in sorted(weights.items()):  # fixed order: set order differs between processes
            p = self.post.get(w)
            if p is not None:
                s[p[0]] += p[1] * (self.idf[w] * qw)
        return s


# ----------------------------------------------------------------------------- retrieval
@dataclass
class Params:
    k: int = 10
    m_reflex: int = 3           # rarest query concepts used by the reflex path
    df_cap: float = 0.02        # reflex ignores concepts present in more than this share of memories
    expand: int = 3             # co-occurring concepts added per query concept (deliberate)
    expand_w: float = 0.5       # weight of an expanded concept relative to a query concept
    recency_w: float = 0.0      # weight of the recency term (0 = off)
    recency_tau_days: float = 30.0
    vad_w: float = 0.0          # weight of valence/arousal congruence (0 = off)
    margin_thr: float = 0.15    # reflex is kept only if its relative top-1/top-2 margin is at least this
    novelty_thr: float = 0.35   # share of query concepts unseen in memory above which we deliberate
    hold_thr: float = 0.0       # coverage below this -> hold back (0 = never)
    use_routing: bool = True
    use_kg_expansion: bool = True


@dataclass
class Result:
    top: np.ndarray             # indices of the top-k memories
    scores: np.ndarray          # their scores
    path: str                   # "reflex" | "deliberate" | "exact"
    coverage: float             # share of query-concept idf mass found in the top memory
    novelty: float
    held_back: bool
    latency_ms: float
    trace: dict


class Retriever:
    def __init__(self, index: Index, params: Params | None = None) -> None:
        self.ix = index
        self.p = params or Params()

    # query concepts, ordered by informativeness
    def _concepts(self, qtoks: list[str]) -> dict[str, float]:
        seen = {w for w in qtoks if w in ((self.ix.idf))}
        return {w: self.ix.idf[w] for w in sorted(seen)}  # ties in idf are broken alphabetically

    def _novelty(self, qtoks: list[str]) -> float:
        u = set(qtoks)
        return 0.0 if not u else sum(1 for w in u if w not in self.ix.idf) / len(u)

    def _topk(self, s: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        k = min(k, len(s))
        if k <= 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        part = np.argpartition(-s, k - 1)[:k]
        order = part[np.argsort(-s[part], kind="stable")]
        return order, s[order]

    def _coverage(self, qtoks: list[str], top_i: int | None) -> float:
        if top_i is None:
            return 0.0
        cons = {w for w in qtoks if w in self.ix.idf}
        tot = sum(self.ix.idf[w] for w in cons) or 1.0
        mem = set(self.ix.c.toks[top_i])
        return sum(self.ix.idf[w] for w in cons if w in mem) / tot

    def exact(self, qtext: str, now: float | None = None, qvad=None) -> Result:
        t0 = time.perf_counter()
        qt = tokens(qtext)
        s = self.ix.score_terms({w: 1.0 for w in set(qt)})
        top, sc = self._topk(s, self.p.k)
        cov = self._coverage(qt, int(top[0]) if len(top) else None)
        return Result(top, sc, "exact", cov, self._novelty(qt), False,
                      (time.perf_counter() - t0) * 1e3, {"terms": sorted(set(qt))})

    def reflex(self, qtext: str, now: float | None = None, qvad=None) -> Result:
        t0 = time.perf_counter()
        qt = tokens(qtext)
        cons = self._concepts(qt)
        cap = max(2, int(self.p.df_cap * self.ix.N))
        usable = sorted((w for w in cons if self.ix.df[w] <= cap), key=lambda w: -cons[w])[: self.p.m_reflex]
        if not usable:  # nothing selective enough: use the single rarest concept
            usable = sorted(cons, key=lambda w: -cons[w])[:1]
        ids, sc = self.ix.score_terms({w: 1.0 for w in usable}, cand_only=True)
        if len(ids):
            k = min(self.p.k, len(ids))
            part = np.argpartition(-sc, k - 1)[:k]
            order = part[np.argsort(-sc[part], kind="stable")]
            top, scs = ids[order].astype(np.int64), sc[order]
        else:
            top, scs = np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        cov = self._coverage(qt, int(top[0]) if len(top) else None)
        return Result(top, scs, "reflex", cov, self._novelty(qt), False,
                      (time.perf_counter() - t0) * 1e3,
                      {"concepts": usable, "candidates": int(len(ids))})

    def deliberate(self, qtext: str, now: float | None = None, qvad=None) -> Result:
        t0 = time.perf_counter()
        qt = tokens(qtext)
        cons = self._concepts(qt)
        w: dict[str, float] = {c: 1.0 for c in cons}
        expanded: dict[str, list[str]] = {}
        if self.p.use_kg_expansion and self.p.expand > 0:
            for c in cons:
                for v, pmi in self.ix.neighbours(c)[: self.p.expand]:
                    if v not in w:
                        w[v] = self.p.expand_w
                        expanded.setdefault(c, []).append(v)
        s = self.ix.score_terms(w)
        mx = float(s.max()) if len(s) else 0.0
        if mx > 0:
            s = s / mx
        ctx = {}
        if self.p.recency_w > 0 and now is not None and self.ix.c.times is not None:
            age = np.clip(now - self.ix.c.times, 0, None)
            s = s + self.p.recency_w * np.exp(-age / self.p.recency_tau_days).astype(np.float32)
            ctx["recency"] = True
        if self.p.vad_w > 0 and qvad is not None and self.ix.c.vad is not None:
            d = np.linalg.norm(self.ix.c.vad[:, :2] - np.asarray(qvad[:2], dtype=np.float32), axis=1)
            s = s + self.p.vad_w * np.exp(-(d ** 2) / 0.08).astype(np.float32)
            ctx["vad"] = True
        top, sc = self._topk(s, self.p.k)
        cov = self._coverage(qt, int(top[0]) if len(top) else None)
        return Result(top, sc, "deliberate", cov, self._novelty(qt), False,
                      (time.perf_counter() - t0) * 1e3, {"expanded": expanded, **ctx})

    def mpcs(self, qtext: str, now: float | None = None, qvad=None) -> Result:
        """Route a query. Fast path first; deliberate when the fast path is unsure or the query is novel."""
        t0 = time.perf_counter()
        r = self.reflex(qtext, now, qvad)
        qt = tokens(qtext)
        nov = r.novelty
        margin = ((r.scores[0] - r.scores[1]) / (abs(r.scores[0]) + 1e-9)) if len(r.scores) > 1 else 1.0
        need_slow = (not self.p.use_routing) or margin < self.p.margin_thr or nov > self.p.novelty_thr \
            or len(r.top) < self.p.k
        if need_slow:
            r2 = self.deliberate(qtext, now, qvad)
            r2.trace.update({"reflex_margin": float(margin), "reflex_candidates": r.trace.get("candidates")})
            r = r2
        r.latency_ms = (time.perf_counter() - t0) * 1e3
        r.held_back = r.coverage < self.p.hold_thr
        r.trace["route_reason"] = "slow: margin/novelty/short" if need_slow else "fast: clear margin"
        return r


# ----------------------------------------------------------------------------- metrics
def recall_at_k(top: np.ndarray, gold: set, ids: list, k: int) -> float:
    if not gold:
        return float("nan")
    got = {ids[i] for i in top[:k]}
    return len(got & gold) / len(gold)


def hit_at_k(top, gold, ids, k) -> float:
    if not gold:
        return float("nan")
    return float(any(ids[i] in gold for i in top[:k]))


def mrr(top, gold, ids) -> float:
    for r, i in enumerate(top, 1):
        if ids[i] in gold:
            return 1.0 / r
    return 0.0


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score_pos > score_neg), ties count half. Rank-based, no SciPy."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def boot_ci(values, n_boot: int = 2000, seed: int = 0, stat=np.nanmean) -> tuple[float, float, float]:
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    bs = stat(v[idx], axis=1)
    return float(stat(v)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def paired_boot(a, b, n_boot: int = 2000, seed: int = 0) -> dict:
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[~np.isnan(d)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    bs = d[idx].mean(axis=1)
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return {"diff": float(d.mean()), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "p_boot": float(min(1.0, p)), "n": int(len(d))}


def fmt(x: float, nd: int = 3) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"
