"""Context evaluator agent — a filtering layer between retrieval and answering.

Given a question and a pool of candidate passages, the evaluator decides:
  - GATE:    is external evidence needed at all, or can the answer be given
             from general knowledge? (may keep nothing)
  - SELECT:  which passages carry evidence that actually *changes the answer*
             (marginal utility / answer-containment), not mere topical relevance.
  - COMPRESS: the single most decisive sentence from each kept passage.

Crucial design choice (motivated by the MedQA finding that relevant-but-
redundant context HURTS a strong model): the evaluator is prompted toward
*marginal utility over parametric knowledge*, not relevance. An ablation flips
this to a relevance objective to show the difference is what matters.

Returns a filtered, ordered, optionally-compressed context.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass

MARGINAL_UTILITY_INSTRUCTION = (
    "You are a CONTEXT EVALUATOR sitting between a retriever and an expert answerer.\n"
    "The answerer already has broad expert knowledge. Your job is to keep ONLY the "
    "passages that would CHANGE or DECIDE the expert's answer to this specific question "
    "— i.e. passages containing the particular finding, number, or fact the question "
    "hinges on. Do NOT keep a passage merely because it is on-topic or generally "
    "relevant; redundant background hurts the answerer. If the question can be answered "
    "from general expert knowledge without any passage, keep NONE."
)

RELEVANCE_INSTRUCTION = (
    "You are a CONTEXT EVALUATOR sitting between a retriever and an answerer.\n"
    "Keep every passage that is relevant or topically related to the question, so the "
    "answerer has as much helpful background as possible."
)


@dataclass
class EvalResult:
    keep_ids: list[int]
    extracted: dict[int, str]
    gate_needs_context: bool
    raw: str


def build_eval_prompt(question: str, candidates: list[dict], objective: str) -> str:
    instr = MARGINAL_UTILITY_INSTRUCTION if objective == "marginal_utility" else RELEVANCE_INSTRUCTION
    lines = [instr, "", f"Question: {question}", "", "Candidate passages:"]
    for i, c in enumerate(candidates):
        text = c["content"].strip().replace("\n", " ")
        if len(text) > 700:
            text = text[:700] + "..."
        lines.append(f"[{i}] {text}")
    lines += [
        "",
        "Respond with a JSON object ONLY, of the form:",
        '{"needs_context": true/false, "keep": [ids...], '
        '"decisive_sentence": {"id": "the single most decisive sentence copied verbatim"}}',
        "If no passage is needed, use needs_context=false and keep=[].",
    ]
    return "\n".join(lines)


def _parse(raw: str, n: int) -> EvalResult:
    """Best-effort JSON parse with graceful fallback."""
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            keep = [int(x) for x in obj.get("keep", []) if 0 <= int(x) < n]
            ext_raw = obj.get("decisive_sentence", {}) or {}
            extracted = {}
            for k, v in ext_raw.items():
                try:
                    ki = int(k)
                    if 0 <= ki < n and isinstance(v, str) and v.strip():
                        extracted[ki] = v.strip()
                except (ValueError, TypeError):
                    continue
            needs = bool(obj.get("needs_context", len(keep) > 0))
            return EvalResult(keep_ids=keep, extracted=extracted, gate_needs_context=needs, raw=raw)
        except json.JSONDecodeError:
            pass
    # fallback: parse any bracketed id list
    ids = [int(x) for x in re.findall(r"\b(\d+)\b", raw) if int(x) < n]
    return EvalResult(keep_ids=sorted(set(ids)), extracted={}, gate_needs_context=len(ids) > 0, raw=raw)


def evaluate(llm, question: str, candidates: list[dict], objective: str = "marginal_utility",
             retries: int = 5) -> EvalResult:
    """Run the evaluator agent (single batched LLM call) and parse its decision."""
    prompt = build_eval_prompt(question, candidates, objective)
    try:  # deferred import avoids a circular dependency with adaptive
        from .adaptive import add_input
        add_input(prompt)
    except Exception:  # noqa: BLE001
        pass
    for attempt in range(retries + 1):
        try:
            resp = llm.invoke(prompt)
            raw = resp.content if hasattr(resp, "content") else str(resp)
            if not raw or not raw.strip():
                raise ValueError("empty evaluator response")
            return _parse(raw, len(candidates))
        except Exception as e:  # noqa: BLE001
            if attempt == retries:
                print(f"    evaluator error (giving up): {type(e).__name__}: {e}")
                # safe fallback: keep nothing (gate closed)
                return EvalResult(keep_ids=[], extracted={}, gate_needs_context=False, raw="")
            time.sleep(min(30.0, 2.0 ** attempt))
    return EvalResult(keep_ids=[], extracted={}, gate_needs_context=False, raw="")


def apply_filter(candidates: list[dict], result: EvalResult, compress: bool = True) -> list[dict]:
    """Materialize the evaluator's decision into an ordered, optional-compressed context."""
    out = []
    for i in result.keep_ids:
        c = dict(candidates[i])
        if compress and i in result.extracted:
            c["content"] = result.extracted[i]
        out.append(c)
    return out
