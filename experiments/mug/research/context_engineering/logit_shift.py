"""Logit-shift gate — a *continuous* realization of marginal-utility gating.

The answer-flip gate is binary: it only fires when the argmax answer changes.
That throws away magnitude. The logit-shift gate instead reads the model's
answer-token distribution over the option letters (via top_logprobs) with and
without the candidate context, and measures how far the distribution MOVES.

    p_cb  = P(answer | no context)      (softmax over option-letter logprobs)
    p_ctx = P(answer | candidate pool)
    movement = TV(p_cb, p_ctx) = 0.5 * sum_i |p_ctx[i] - p_cb[i]|   in [0,1]

Interpretation:
    movement ~ 0  -> evidence is inert; the model's decision is unchanged.
                     Keep the closed-book answer, drop the context (cheap).
    movement large -> evidence reshapes the decision; admit it and trust the
                      context-grounded answer.

This gives (a) a graded C1 objective — does larger answer-movement predict
larger accuracy benefit from context? — and (b) a principled, tunable gate
threshold, at the same 2-call cost as answer-flip.

Requires an answerer that exposes token logprobs. On the Copilot API this is
the OpenAI-family models (Claude does NOT return logprobs), so this gate uses
e.g. gpt-4o-mini as the answerer. Running it there also shows the marginal-
utility finding generalizes beyond Claude.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

from .adaptive import AdaptiveResult, _approx_tokens, LLM_CALLS, add_input


LETTER_PROMPT = (
    "Answer the multiple-choice question with ONLY the letter of the best "
    "option. Output a single character and nothing else."
)


def build_letter_prompt(question: str, options: dict, context: list[dict]) -> str:
    if context:
        refs = "\n".join(f"[Doc {i+1}] {c['content'].strip()}" for i, c in enumerate(context))
        ctx = f"Relevant references:\n{refs}\n\n"
    else:
        ctx = ""
    opts = "\n".join(f"{k}. {v}" for k, v in options.items())
    return f"{ctx}{LETTER_PROMPT}\n\nQuestion: {question}\n\nOptions:\n{opts}\n\nAnswer:"


def _option_dist(md: dict, valid: list[str]) -> dict | None:
    """Softmax-renormalized distribution over option letters from the first
    answer token's top_logprobs. Returns None if logprobs are unavailable."""
    lp = md.get("logprobs")
    if not lp or not lp.get("content"):
        return None
    top = lp["content"][0].get("top_logprobs", [])
    raw: dict[str, float] = {}
    for t in top:
        tok = t["token"].strip().upper()
        if tok in valid and tok not in raw:
            raw[tok] = t["logprob"]
    if not raw:
        return None
    mx = max(raw.values())
    ex = {k: math.exp(v - mx) for k, v in raw.items()}
    z = sum(ex.values())
    dist = {k: 0.0 for k in valid}
    for k, v in ex.items():
        dist[k] = v / z
    return dist


def answer_dist(llm, question: str, options: dict, context: list[dict],
                retries: int = 5) -> tuple[str | None, dict | None]:
    """Return (argmax_letter, distribution) using answer-token logprobs."""
    valid = list(options.keys())
    prompt = build_letter_prompt(question, options, context)
    add_input(prompt)
    LLM_CALLS["n"] += 1
    for attempt in range(retries + 1):
        try:
            resp = llm.invoke(prompt)
            content = (resp.content if hasattr(resp, "content") else str(resp)) or ""
            dist = _option_dist(resp.response_metadata, valid)
            # argmax from distribution if present, else from parsed content
            if dist and any(v > 0 for v in dist.values()):
                pred = max(dist, key=dist.get)
                return pred, dist
            up = content.strip().upper()
            pred = next((c for c in up if c in valid), None)
            return pred, None
        except Exception as e:  # noqa: BLE001
            if attempt == retries:
                print(f"    logit-shift answer error (giving up): {type(e).__name__}: {e}")
                return None, None
            time.sleep(min(30.0, 2.0 ** attempt))
    return None, None


def total_variation(p: dict, q: dict) -> float:
    keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys)


def logit_shift_answer(
    ans_llm,
    question: str,
    options: dict,
    candidate_pool: list[dict],
    tau: float = 0.15,
    throttle: float = 0.0,
) -> AdaptiveResult:
    """Continuous marginal-utility gate via answer-distribution movement."""
    cb_pred, p_cb = answer_dist(ans_llm, question, options, [])
    if throttle:
        time.sleep(throttle)
    ctx_pred, p_ctx = answer_dist(ans_llm, question, options, candidate_pool)
    if throttle:
        time.sleep(throttle)

    # movement: prefer the continuous distributional signal; fall back to a
    # binary flip signal (0/1) if either distribution is missing.
    if p_cb is not None and p_ctx is not None:
        movement = total_variation(p_cb, p_ctx)
    else:
        movement = 0.0 if (ctx_pred is None or ctx_pred == cb_pred) else 1.0

    if movement < tau:
        pred = cb_pred if cb_pred is not None else ctx_pred
        return AdaptiveResult(pred=pred, confidence=int(round(100 * movement)),
                              mode="closed_book", kept_context=[], tokens=0,
                              closed_book_pred=cb_pred, movement=movement)

    # evidence moved the decision -> admit context, trust the grounded answer
    pred = ctx_pred if ctx_pred is not None else cb_pred
    tokens = sum(_approx_tokens(c["content"]) for c in candidate_pool)
    return AdaptiveResult(pred=pred, confidence=int(round(100 * movement)),
                          mode="shift", kept_context=candidate_pool, tokens=tokens,
                          closed_book_pred=cb_pred, movement=movement)
