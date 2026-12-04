"""C2: grounded marginal-utility gate = INFLUENCE x RELIABILITY.

Finding from the logit-shift study: answer-movement m = TV(p_cb, p_ctx)
predicts the *magnitude* of context's effect, but not its *sign*. In the
saturated regime a distractor moves the answer (high m) yet HURTS, because the
moved answer is not actually supported by the evidence. In the evidence-hungry
regime the gold passage moves AND supports the answer, so it helps.

So context value decomposes as:

    influence   m = TV(p_cb, p_ctx)                     (does context move the answer?)
    reliability g = P(admitted context entails the moved answer)   (is the move justified?)

Decision:
    m < tau_m            -> context is inert; keep the parametric (closed-book) answer.
    m >= tau_m, g >= tau_g -> movement is grounded in evidence; TRUST the context answer.
    m >= tau_m, g <  tau_g -> movement is a distractor pulling the model off; KEEP parametric.

g is read as a continuous probability from the yes/no answer-token logprobs of
an entailment probe, so it needs a logprob-exposing answerer (OpenAI-family on
the Copilot API). Cost: 2 calls (cb + ctx) + 1 groundedness call only when the
answer actually moves.
"""
from __future__ import annotations

import math
import time

from .adaptive import AdaptiveResult, _approx_tokens, LLM_CALLS, add_input
from .logit_shift import answer_dist, total_variation


def build_entail_prompt(question: str, options: dict, answer_letter: str,
                        context: list[dict]) -> str:
    refs = "\n".join(f"[Doc {i+1}] {c['content'].strip()}" for i, c in enumerate(context))
    ans_text = options.get(answer_letter, answer_letter)
    return (
        f"References:\n{refs}\n\n"
        f"Question: {question}\n"
        f"Proposed answer: {answer_letter}. {ans_text}\n\n"
        "Do the references provide evidence that DIRECTLY supports this proposed "
        "answer? Answer with ONLY 'yes' or 'no'.\nAnswer:"
    )


def _yes_prob(md: dict) -> float | None:
    """P(yes) from the first answer-token top_logprobs of the entailment probe."""
    lp = md.get("logprobs")
    if not lp or not lp.get("content"):
        return None
    top = lp["content"][0].get("top_logprobs", [])
    yes, no = None, None
    for t in top:
        tok = t["token"].strip().lower()
        if tok in ("yes", "y") and yes is None:
            yes = t["logprob"]
        elif tok in ("no", "n") and no is None:
            no = t["logprob"]
    if yes is None and no is None:
        return None
    if yes is None:
        return 0.0
    if no is None:
        return 1.0
    my = max(yes, no)
    ey, en = math.exp(yes - my), math.exp(no - my)
    return ey / (ey + en)


def groundedness(lp_llm, question: str, options: dict, answer_letter: str,
                 context: list[dict], retries: int = 5) -> float | None:
    """Continuous reliability signal: probability the context entails the answer."""
    prompt = build_entail_prompt(question, options, answer_letter, context)
    add_input(prompt)
    LLM_CALLS["n"] += 1
    for attempt in range(retries + 1):
        try:
            resp = lp_llm.invoke(prompt)
            content = (resp.content if hasattr(resp, "content") else str(resp)) or ""
            g = _yes_prob(resp.response_metadata)
            if g is not None:
                return g
            # fallback: parse text
            low = content.strip().lower()
            if low.startswith("yes") or low.startswith("y"):
                return 1.0
            if low.startswith("no") or low.startswith("n"):
                return 0.0
            return 0.5
        except Exception as e:  # noqa: BLE001
            if attempt == retries:
                print(f"    groundedness error (giving up): {type(e).__name__}: {e}")
                return None
            time.sleep(min(30.0, 2.0 ** attempt))
    return None


def grounded_answer(
    lp_llm,
    question: str,
    options: dict,
    candidate_pool: list[dict],
    tau_m: float = 0.15,
    tau_g: float = 0.5,
    throttle: float = 0.0,
) -> AdaptiveResult:
    """Grounded marginal-utility gate: trust context only when movement is BOTH
    present AND supported by the evidence."""
    cb_pred, p_cb = answer_dist(lp_llm, question, options, [])
    if throttle:
        time.sleep(throttle)
    ctx_pred, p_ctx = answer_dist(lp_llm, question, options, candidate_pool)
    if throttle:
        time.sleep(throttle)

    if p_cb is not None and p_ctx is not None:
        m = total_variation(p_cb, p_ctx)
    else:
        m = 0.0 if (ctx_pred is None or ctx_pred == cb_pred) else 1.0

    # inert -> keep parametric answer, no context, no groundedness call
    if m < tau_m:
        pred = cb_pred if cb_pred is not None else ctx_pred
        return AdaptiveResult(pred=pred, confidence=0, mode="closed_book",
                              kept_context=[], tokens=0, closed_book_pred=cb_pred,
                              ctx_pred=ctx_pred, movement=m, groundedness=None)

    # movement fired -> check reliability of the moved answer
    g = groundedness(lp_llm, question, options, ctx_pred if ctx_pred else cb_pred,
                     candidate_pool)
    if throttle:
        time.sleep(throttle)
    g_val = 0.5 if g is None else g

    if g_val >= tau_g:
        # grounded movement -> trust the context-grounded answer
        pred = ctx_pred if ctx_pred is not None else cb_pred
        tokens = sum(_approx_tokens(c["content"]) for c in candidate_pool)
        return AdaptiveResult(pred=pred, confidence=int(round(100 * g_val)),
                              mode="grounded_shift", kept_context=candidate_pool,
                              tokens=tokens, closed_book_pred=cb_pred,
                              ctx_pred=ctx_pred, movement=m, groundedness=g_val)

    # ungrounded movement (distractor) -> keep the parametric answer
    pred = cb_pred if cb_pred is not None else ctx_pred
    return AdaptiveResult(pred=pred, confidence=int(round(100 * g_val)),
                          mode="ungrounded_keep", kept_context=[], tokens=0,
                          closed_book_pred=cb_pred, ctx_pred=ctx_pred,
                          movement=m, groundedness=g_val)
