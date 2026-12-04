"""The context-quality objective Q and its sub-terms.

Q(C | question) scores an *assembled* context C (an ordered list of snippets,
each possibly compressed) under a token budget, aiming to predict downstream
task accuracy. Four measurable sub-terms:

  sufficiency  - does C contain the evidence needed to answer?
                 proxy: coverage of the query by the best-matching snippets.
  efficiency   - value per token; penalize redundancy across snippets.
  positional   - relevance weighted by empirically-observed position utility
                 (Lost-in-the-Middle: primacy + recency dominate).
  consistency  - topical coherence of the relevant content (proxy for the
                 absence of contradictory/distracting material).

All terms are in [0, 1]. Q is a weighted sum; weights are either fixed
(equal) or *learned* by fitting to correctness in the C1 study.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

# --- token accounting -------------------------------------------------------

def approx_tokens(text: str) -> int:
    """Cheap, model-agnostic token estimate (~4 chars/token)."""
    return max(1, int(len(text) / 4))


# --- positional utility curve ----------------------------------------------

def position_weights(n: int, edge: float = 1.0, middle: float = 0.5) -> np.ndarray:
    """U-shaped weights over n positions (primacy+recency high, middle low).

    Approximates the 'Lost in the Middle' utility curve. Symmetric, in [middle, edge].
    """
    if n <= 1:
        return np.array([edge], dtype=np.float32)
    x = np.linspace(0.0, 1.0, n)
    # U-shape: high at x=0 and x=1, low at x=0.5
    u = 1.0 - np.sin(np.pi * x)  # 1 at edges, 0 at center
    return (middle + (edge - middle) * u).astype(np.float32)


# --- assembled context ------------------------------------------------------

@dataclass
class Context:
    """An ordered, possibly-compressed assembly of snippets."""

    snippets: list[dict]  # ordered; each {id,title,content,score,rank,emb?}
    contents: list[str] = field(default_factory=list)  # possibly compressed text

    def __post_init__(self) -> None:
        if not self.contents:
            self.contents = [s["content"] for s in self.snippets]

    def token_count(self) -> int:
        return sum(approx_tokens(c) for c in self.contents)

    def text(self) -> str:
        parts = []
        for i, (s, c) in enumerate(zip(self.snippets, self.contents), 1):
            parts.append(f"[Doc {i} | {s['title']}] {c}")
        return "\n\n".join(parts)


@dataclass
class QWeights:
    sufficiency: float = 0.4
    efficiency: float = 0.2
    positional: float = 0.2
    consistency: float = 0.2

    def as_vector(self) -> np.ndarray:
        return np.array([self.sufficiency, self.efficiency, self.positional, self.consistency])


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))  # inputs are L2-normalized


def compute_terms(
    ctx: Context,
    query_emb: np.ndarray,
    snippet_embs: np.ndarray,
    budget_tokens: int,
) -> dict:
    """Compute the four sub-terms for a context. Embeddings are L2-normalized.

    query_emb:    (d,)  embedding of the question (+options).
    snippet_embs: (m,d) embeddings of ctx.snippets, in order.
    """
    m = len(ctx.snippets)
    if m == 0:
        return {"sufficiency": 0.0, "efficiency": 0.0, "positional": 0.0, "consistency": 0.0}

    rel = snippet_embs @ query_emb  # (m,) cosine relevance per snippet
    rel = np.clip(rel, 0.0, 1.0)

    # Sufficiency: how well the best evidence in C covers the query.
    # Blend the single best match (can one snippet answer it?) with the
    # top-3 mean (is there corroborating evidence?).
    top = np.sort(rel)[::-1]
    suff = 0.6 * float(top[0]) + 0.4 * float(top[: min(3, m)].mean())

    # Efficiency: relevance density minus redundancy, per the token budget.
    used = ctx.token_count()
    # redundancy: mean off-diagonal pairwise similarity among snippets
    if m > 1:
        sim = snippet_embs @ snippet_embs.T
        off = (sim.sum() - np.trace(sim)) / (m * (m - 1))
        redundancy = float(np.clip(off, 0.0, 1.0))
    else:
        redundancy = 0.0
    budget_use = min(1.0, used / max(1, budget_tokens))
    # reward relevant tokens, penalize redundancy and budget overrun
    efficiency = float(np.clip(rel.mean() * (1.0 - redundancy) * (1.0 - 0.5 * max(0.0, budget_use - 1.0)), 0.0, 1.0))

    # Positional: is the relevant mass placed where the model actually attends?
    w = position_weights(m)
    positional = float(np.clip((w * rel).sum() / (w.sum() + 1e-9), 0.0, 1.0))

    # Consistency: topical coherence of the *relevant* snippets (proxy for
    # low contradiction/distraction). High mean similarity among the snippets
    # that are actually on-topic.
    on = rel >= max(0.2, float(np.median(rel)))
    if on.sum() >= 2:
        sub = snippet_embs[on]
        sim = sub @ sub.T
        k = sub.shape[0]
        consistency = float(np.clip((sim.sum() - np.trace(sim)) / (k * (k - 1)), 0.0, 1.0))
    else:
        consistency = float(top[0])  # single on-topic snippet -> its own relevance

    return {
        "sufficiency": suff,
        "efficiency": efficiency,
        "positional": positional,
        "consistency": consistency,
    }


def score_Q(terms: dict, weights: Optional[QWeights] = None) -> float:
    w = weights or QWeights()
    return float(
        w.sufficiency * terms["sufficiency"]
        + w.efficiency * terms["efficiency"]
        + w.positional * terms["positional"]
        + w.consistency * terms["consistency"]
    ) / float(w.as_vector().sum())
