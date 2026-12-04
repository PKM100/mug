"""Adaptive context evaluator — a policy that calibrates HOW MUCH context to
keep to the answerer's own uncertainty.

Motivation (from our two experiments): the optimal amount of context is
regime-dependent. A saturated model (MedQA) is hurt by context; an
evidence-hungry task (PubMedQA) benefits from more. A *fixed* strategy loses
on one regime. This policy instead probes the model's confidence and adapts:

  1. Closed-book probe: answer with a self-reported confidence.
  2. If confident (>= tau_high): trust parametric knowledge, keep NO context.
     -> recovers "less is more" when the model already knows the answer.
  3. If uncertain: bring in evidence. The lower the confidence, the more
     context we admit:
       - medium confidence -> keep only marginal-utility (answer-bearing) passages
         (precise, cheap).
       - low confidence (< tau_low) -> keep the full candidate pool
         (max reasoning scaffolding) -> recovers "more is more".
  4. Re-answer with the assembled context.

The thresholds here are a transparent hand-set calibration; the paper's full
version learns this policy. The claim we test: even a simple uncertainty-
calibrated policy beats any FIXED heuristic across both regimes.
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field

from . import evaluator as EV


# Logical LLM-call counter (successful invocations, not retries). Reset per
# question by the study runner to record calls/question — the cost axis of the
# gate ablation.
LLM_CALLS = {"n": 0}


# End-to-end cost accounting: total prompt characters fed across ALL calls a gate
# makes for one question (not just the retained final-answer context). Converted
# to tokens with the same len/4 proxy used elsewhere. Reset per question.
COST = {"in_chars": 0}


def reset_calls() -> None:
    LLM_CALLS["n"] = 0
    COST["in_chars"] = 0


def add_input(prompt: str) -> None:
    COST["in_chars"] += len(prompt)


def get_input_tokens() -> int:
    return COST["in_chars"] // 4


def get_calls() -> int:
    return LLM_CALLS["n"]


@dataclass
class AdaptiveResult:
    pred: str | None
    confidence: int
    mode: str                 # closed_book | marginal | full
    kept_context: list = field(default_factory=list)
    tokens: int = 0
    closed_book_pred: str | None = None
    ctx_pred: str | None = None       # exact with-context probe answer (for the reliability audit)
    movement: float | None = None   # continuous answer-movement (logit-shift gate)
    groundedness: float | None = None  # P(context entails moved answer) (C2 reliability signal)


CONF_PROMPT_SUFFIX = (
    "\nRespond on ONE line exactly as: ANSWER: <letter> CONFIDENCE: <integer 0-100>\n"
    "where confidence is how sure you are the answer is correct.\nResponse:"
)


def _approx_tokens(text: str) -> int:
    return max(0, int(len(text) / 4))


def build_conf_prompt(question: str, options: dict, context_snippets: list[dict]) -> str:
    if context_snippets:
        refs = "\n".join(f"[Doc {i+1}] {c['content'].strip()}" for i, c in enumerate(context_snippets))
        ctx = f"Relevant references:\n{refs}\n\n"
    else:
        ctx = ""
    opts = "\n".join(f"{k}. {v}" for k, v in options.items())
    return (
        f"{ctx}Answer the multiple-choice question.\n\n"
        f"Question: {question}\n\nOptions:\n{opts}{CONF_PROMPT_SUFFIX}"
    )


def parse_answer_conf(text: str, valid: list[str]) -> tuple[str | None, int]:
    up = text.upper()
    letter = None
    m = re.search(r"ANSWER:\s*([A-F])", up)
    if m and m.group(1) in valid:
        letter = m.group(1)
    if letter is None:
        m2 = re.search(r"\b([A-F])\b", up)
        if m2 and m2.group(1) in valid:
            letter = m2.group(1)
    conf = 50
    mc = re.search(r"CONFIDENCE:\s*(\d{1,3})", up)
    if mc:
        conf = max(0, min(100, int(mc.group(1))))
    return letter, conf


def answer_with_conf(llm, question: str, options: dict, context_snippets: list[dict],
                     retries: int = 5) -> tuple[str | None, int]:
    valid = list(options.keys())
    prompt = build_conf_prompt(question, options, context_snippets)
    add_input(prompt)
    LLM_CALLS["n"] += 1
    for attempt in range(retries + 1):
        try:
            resp = llm.invoke(prompt)
            content = resp.content if hasattr(resp, "content") else str(resp)
            if not content or not content.strip():
                raise ValueError("empty response")
            letter, conf = parse_answer_conf(content, valid)
            if letter:
                return letter, conf
            raise ValueError("no parseable letter")
        except Exception as e:  # noqa: BLE001
            if attempt == retries:
                print(f"    adaptive answer error (giving up): {type(e).__name__}: {e}")
                return None, 0
            time.sleep(min(30.0, 2.0 ** attempt))
    return None, 0


def adaptive_answer(
    ans_llm,
    eval_llm,
    question: str,
    options: dict,
    candidate_pool: list[dict],
    tau_high: int = 70,
    tau_low: int = 45,
    throttle: float = 0.0,
) -> AdaptiveResult:
    """Run the uncertainty-calibrated context policy for one question."""
    # 1) closed-book probe with confidence
    cb_pred, cb_conf = answer_with_conf(ans_llm, question, options, [])
    if throttle:
        time.sleep(throttle)

    # 2) confident -> keep no context
    if cb_conf >= tau_high or cb_pred is None:
        return AdaptiveResult(pred=cb_pred, confidence=cb_conf, mode="closed_book",
                              kept_context=[], tokens=0, closed_book_pred=cb_pred)

    # 3) uncertain -> admit context, amount scales with uncertainty
    if cb_conf < tau_low:
        kept = candidate_pool  # max scaffolding
        mode = "full"
    else:
        LLM_CALLS["n"] += 1
        ev = EV.evaluate(eval_llm, question, candidate_pool, objective="marginal_utility")
        if throttle:
            time.sleep(throttle)
        kept = EV.apply_filter(candidate_pool, ev, compress=True)
        if not kept:  # evaluator kept nothing but model was unsure -> fall back to full
            kept = candidate_pool
            mode = "full_fallback"
        else:
            mode = "marginal"

    # 4) re-answer with assembled context
    final_pred, final_conf = answer_with_conf(ans_llm, question, options, kept)
    if throttle:
        time.sleep(throttle)
    if final_pred is None:
        final_pred = cb_pred  # fall back to closed-book if context answer fails
    tokens = sum(_approx_tokens(c["content"]) for c in kept)
    return AdaptiveResult(pred=final_pred, confidence=cb_conf, mode=mode,
                          kept_context=kept, tokens=tokens, closed_book_pred=cb_pred)


# ---------------------------------------------------------------------------
# Self-consistency uncertainty gate
#
# Replaces the (miscalibrated) verbalized confidence with an *empirical*
# uncertainty estimate: sample the closed-book answer N times at temperature>0
# and measure answer agreement / normalized entropy. Well-established (self-
# consistency, semantic entropy) as better-calibrated than verbalized numbers.
# The majority vote also serves as a stronger closed-book answer than a single
# greedy decode.
# ---------------------------------------------------------------------------

@dataclass
class SCProbe:
    majority: str | None
    agreement: float          # fraction voting for the majority (1/N .. 1)
    norm_entropy: float       # 0 (certain) .. 1 (uniform over options)
    votes: dict = field(default_factory=dict)


def _norm_entropy(counts: dict, k_options: int) -> float:
    n = sum(counts.values())
    if n == 0 or k_options <= 1:
        return 0.0
    h = 0.0
    for c in counts.values():
        p = c / n
        if p > 0:
            h -= p * math.log(p)
    return h / math.log(k_options)


def self_consistency_probe(sample_llm, question: str, options: dict,
                           n_samples: int = 5) -> SCProbe:
    """Sample the closed-book answer n_samples times; summarize agreement/entropy."""
    valid = list(options.keys())
    votes: Counter = Counter()
    for _ in range(n_samples):
        pred, _ = answer_with_conf(sample_llm, question, options, [], retries=3)
        if pred:
            votes[pred] += 1
    if not votes:
        return SCProbe(majority=None, agreement=0.0, norm_entropy=1.0, votes={})
    majority, top = votes.most_common(1)[0]
    total = sum(votes.values())
    return SCProbe(
        majority=majority,
        agreement=top / total,
        norm_entropy=_norm_entropy(dict(votes), len(valid)),
        votes=dict(votes),
    )


def adaptive_answer_sc(
    ans_llm,
    sample_llm,
    eval_llm,
    question: str,
    options: dict,
    candidate_pool: list[dict],
    n_samples: int = 5,
    agree_high: float = 0.8,
    agree_low: float = 0.5,
    throttle: float = 0.0,
) -> AdaptiveResult:
    """Adaptive context policy gated by self-consistency instead of verbalized confidence.

    high agreement  -> confident, keep NO context (use majority vote).
    mid agreement   -> keep marginal-utility (answer-bearing) passages.
    low agreement   -> keep the full pool (max scaffolding).
    """
    probe = self_consistency_probe(sample_llm, question, options, n_samples=n_samples)
    if throttle:
        time.sleep(throttle)
    conf_pct = int(round(100 * probe.agreement))

    if probe.majority is None:
        return AdaptiveResult(pred=None, confidence=conf_pct, mode="closed_book",
                              kept_context=[], tokens=0, closed_book_pred=None)

    # confident -> trust parametric knowledge (majority vote)
    if probe.agreement >= agree_high:
        return AdaptiveResult(pred=probe.majority, confidence=conf_pct, mode="closed_book",
                              kept_context=[], tokens=0, closed_book_pred=probe.majority)

    # uncertain -> admit context; the lower the agreement, the more we admit
    if probe.agreement < agree_low:
        kept = candidate_pool
        mode = "full"
    else:
        LLM_CALLS["n"] += 1
        ev = EV.evaluate(eval_llm, question, candidate_pool, objective="marginal_utility")
        if throttle:
            time.sleep(throttle)
        kept = EV.apply_filter(candidate_pool, ev, compress=True)
        if not kept:
            kept = candidate_pool
            mode = "full_fallback"
        else:
            mode = "marginal"

    final_pred, _ = answer_with_conf(ans_llm, question, options, kept)
    if throttle:
        time.sleep(throttle)
    if final_pred is None:
        final_pred = probe.majority
    tokens = sum(_approx_tokens(c["content"]) for c in kept)
    return AdaptiveResult(pred=final_pred, confidence=conf_pct, mode=mode,
                          kept_context=kept, tokens=tokens, closed_book_pred=probe.majority)


# ---------------------------------------------------------------------------
# Answer-flip / context-sensitivity gate
#
# Neither verbalized confidence (miscalibrated) nor self-consistency (saturated)
# detects "confidently wrong". Both are intrinsic signals about the parametric
# answer. The quantity we actually care about is *marginal utility of external
# evidence* — which is only observable by admitting evidence and checking
# whether the answer MOVES.
#
# Probe: answer closed-book (A_cb) and with the full candidate pool (A_full).
#   - No flip  -> answer is context-insensitive; the model is settled. Keep the
#                 cheap closed-book answer, drop context (tokens=0).
#   - Flip     -> evidence is influential. Run the marginal-utility evaluator to
#                 discard distractors, answer on the filtered set, and trust that.
# Cost: 2 answer calls (+2 on flip). Cheaper than N-sample self-consistency.
# ---------------------------------------------------------------------------

def adaptive_answer_flip(
    ans_llm,
    eval_llm,
    question: str,
    options: dict,
    candidate_pool: list[dict],
    throttle: float = 0.0,
) -> AdaptiveResult:
    cb_pred, _ = answer_with_conf(ans_llm, question, options, [])
    if throttle:
        time.sleep(throttle)
    full_pred, _ = answer_with_conf(ans_llm, question, options, candidate_pool)
    if throttle:
        time.sleep(throttle)

    # no flip -> context-insensitive; keep it cheap
    if full_pred is None or full_pred == cb_pred:
        pred = cb_pred if cb_pred is not None else full_pred
        return AdaptiveResult(pred=pred, confidence=0, mode="closed_book",
                              kept_context=[], tokens=0, closed_book_pred=cb_pred,
                              ctx_pred=full_pred)

    # flip -> evidence is influential; filter distractors then re-answer
    LLM_CALLS["n"] += 1
    ev = EV.evaluate(eval_llm, question, candidate_pool, objective="marginal_utility")
    if throttle:
        time.sleep(throttle)
    kept = EV.apply_filter(candidate_pool, ev, compress=True)
    mode = "flip_filtered"
    if not kept:
        kept = candidate_pool
        mode = "flip_full"
    filt_pred, _ = answer_with_conf(ans_llm, question, options, kept)
    if throttle:
        time.sleep(throttle)
    if filt_pred is None:
        filt_pred = full_pred
    tokens = sum(_approx_tokens(c["content"]) for c in kept)
    return AdaptiveResult(pred=filt_pred, confidence=100, mode=mode,
                          kept_context=kept, tokens=tokens, closed_book_pred=cb_pred,
                          ctx_pred=full_pred)


# ---------------------------------------------------------------------------
# Isolation ablations for the flip gate (reviewer request: separate the
# contribution of the movement TRIGGER from that of the downstream FILTER).
#
#   flip gate            = movement-trigger  +  evaluator-filter
#   flip_nofilter        = movement-trigger  only  (on flip, admit the FULL pool,
#                          no evaluator/compression)  -> value of the filter
#   eval_only            = evaluator-filter  only  (always filter+answer, no
#                          movement trigger)         -> value of the trigger
#   rand_trigger         = random trigger (exposure-matched to the flip rate)
#                          + evaluator-filter        -> value of the *signal*
#                          vs admitting context on random questions at equal rate
# ---------------------------------------------------------------------------

def adaptive_answer_flip_nofilter(
    ans_llm,
    eval_llm,          # unused; kept for a uniform call signature
    question: str,
    options: dict,
    candidate_pool: list[dict],
    throttle: float = 0.0,
) -> AdaptiveResult:
    """Movement trigger without the evaluator filter: on flip, admit the full pool."""
    cb_pred, _ = answer_with_conf(ans_llm, question, options, [])
    if throttle:
        time.sleep(throttle)
    full_pred, _ = answer_with_conf(ans_llm, question, options, candidate_pool)
    if throttle:
        time.sleep(throttle)

    if full_pred is None or full_pred == cb_pred:
        pred = cb_pred if cb_pred is not None else full_pred
        return AdaptiveResult(pred=pred, confidence=0, mode="closed_book",
                              kept_context=[], tokens=0, closed_book_pred=cb_pred,
                              ctx_pred=full_pred)
    # flip -> trust the full-pool answer directly (no filter, no extra call)
    tokens = sum(_approx_tokens(c["content"]) for c in candidate_pool)
    return AdaptiveResult(pred=full_pred, confidence=100, mode="flip_nofilter",
                          kept_context=candidate_pool, tokens=tokens,
                          closed_book_pred=cb_pred, ctx_pred=full_pred)


def adaptive_answer_eval_only(
    ans_llm,
    eval_llm,
    question: str,
    options: dict,
    candidate_pool: list[dict],
    throttle: float = 0.0,
) -> AdaptiveResult:
    """Evaluator filter without the movement trigger: always filter+answer."""
    LLM_CALLS["n"] += 1
    ev = EV.evaluate(eval_llm, question, candidate_pool, objective="marginal_utility")
    if throttle:
        time.sleep(throttle)
    kept = EV.apply_filter(candidate_pool, ev, compress=True)
    mode = "eval_filtered" if kept else "eval_empty"
    final_pred, _ = answer_with_conf(ans_llm, question, options, kept)
    if throttle:
        time.sleep(throttle)
    tokens = sum(_approx_tokens(c["content"]) for c in kept)
    return AdaptiveResult(pred=final_pred, confidence=100, mode=mode,
                          kept_context=kept, tokens=tokens,
                          closed_book_pred=None, ctx_pred=final_pred)


def adaptive_answer_rand_trigger(
    ans_llm,
    eval_llm,
    question: str,
    options: dict,
    candidate_pool: list[dict],
    flip_rate: float,
    rng,
    throttle: float = 0.0,
) -> AdaptiveResult:
    """Exposure-matched random trigger: fire with probability = observed flip rate,
    then apply the same evaluator-filter+answer action as the flip gate. Tests
    whether the movement *signal* beats admitting context on random questions at
    the same overall rate."""
    cb_pred, _ = answer_with_conf(ans_llm, question, options, [])
    if throttle:
        time.sleep(throttle)
    fire = rng.random() < flip_rate
    if not fire:
        pred = cb_pred
        return AdaptiveResult(pred=pred, confidence=0, mode="closed_book",
                              kept_context=[], tokens=0, closed_book_pred=cb_pred,
                              ctx_pred=None)
    LLM_CALLS["n"] += 1
    ev = EV.evaluate(eval_llm, question, candidate_pool, objective="marginal_utility")
    if throttle:
        time.sleep(throttle)
    kept = EV.apply_filter(candidate_pool, ev, compress=True)
    mode = "rand_filtered"
    if not kept:
        kept = candidate_pool
        mode = "rand_full"
    final_pred, _ = answer_with_conf(ans_llm, question, options, kept)
    if throttle:
        time.sleep(throttle)
    if final_pred is None:
        final_pred = cb_pred
    tokens = sum(_approx_tokens(c["content"]) for c in kept)
    return AdaptiveResult(pred=final_pred, confidence=100, mode=mode,
                          kept_context=kept, tokens=tokens,
                          closed_book_pred=cb_pred, ctx_pred=final_pred)
