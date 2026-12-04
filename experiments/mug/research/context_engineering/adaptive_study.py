"""Unified adaptive-policy experiment across regimes (MedQA and PubMedQA).

For each dataset we compare, on the SAME questions:
  closed_book : no context (best on saturated MedQA)
  naive_all   : full candidate pool dumped in (best on evidence-hungry PubMedQA)
  adaptive    : uncertainty-calibrated policy (should track the winner on EACH)

MedQA pool    = top-k retrieved textbook snippets (no gold available).
PubMedQA pool = gold abstract + retrieved textbook distractors.

The headline claim: adaptive >= max(closed_book, naive_all) on BOTH datasets,
which no fixed heuristic achieves.

Run:
    set -a; . ./.env; set +a; export GITHUB_TOKEN=$(gh auth token)
    .venv/bin/python3 -m research.context_engineering.adaptive_study --dataset medqa --n-questions 50
    .venv/bin/python3 -m research.context_engineering.adaptive_study --dataset pubmedqa --n-questions 50
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

from providers.llm import get_llm

from .data import CorpusIndex, load_questions
from . import adaptive as AD
from . import logit_shift as LS
from . import grounded as GR
from .pubmedqa_study import load_pubmedqa, build_pool, OPTIONS as PMQA_OPTIONS

RESULTS_DIR = Path(__file__).parent / "results"


def _approx_tokens(text: str) -> int:
    return max(0, int(len(text) / 4))


def build_dataset(dataset: str, n_questions: int, n_distract: int, seed: int, index: CorpusIndex):
    """Yield dicts: {qid, question, options, answer, pool}."""
    items = []
    if dataset == "medqa":
        qs = load_questions("medqa")
        random.Random(seed).shuffle(qs)
        for q in qs[:n_questions]:
            query = q["question"] + " " + " ".join(q["options"].values())
            pool = index.search(query, k=n_distract + 1)
            items.append({"qid": q["qid"], "question": q["question"], "options": q["options"],
                          "answer": q["answer"], "pool": pool})
    elif dataset == "pubmedqa":
        qs = load_pubmedqa(n_questions, seed)
        for qi, q in enumerate(qs):
            pool, _ = build_pool(q["question"], q["gold_context"], index, n_distract, seed + qi)
            items.append({"qid": q["qid"], "question": q["question"], "options": dict(PMQA_OPTIONS),
                          "answer": q["answer"], "pool": pool})
    else:
        raise ValueError(dataset)
    return items


def answer_fixed(ans_llm, question, options, context_snippets):
    pred, _ = AD.answer_with_conf(ans_llm, question, options, context_snippets)
    return pred


def run(dataset: str, n_questions: int, n_distract: int, seed: int, model, provider,
        throttle: float, tau_high: int, tau_low: int, gate: str = "verbalized",
        n_samples: int = 5) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = {"consistency": "_sc", "flip": "_flip", "logit_shift": "_shift",
              "grounded": "_grounded", "flip_nofilter": "_flipnf",
              "eval_only": "_evalonly", "rand_trigger": "_randtrig"}.get(gate, "")
    tag = os.environ.get("ADP_OUT_TAG", "")
    out_path = RESULTS_DIR / f"adaptive_{dataset}{suffix}{tag}.jsonl"

    # Observed flip rates (gpt-4o-mini, pooled seeds 1-3) for the exposure-matched
    # random-trigger ablation; keeps the random trigger admitting context at the
    # same overall rate as the real flip gate.
    FLIP_RATE = {"medqa": 0.130, "pubmedqa": 0.320}

    # logit-shift and grounded need a logprob-exposing answerer; Claude returns
    # none, so default to an OpenAI-family model when those gates are selected.
    if gate in ("logit_shift", "grounded") and model is None:
        model = "gpt-4o-mini"

    print(f"[ADP] loading corpus index ...")
    index = CorpusIndex().build()
    items = build_dataset(dataset, n_questions, n_distract, seed, index)
    print(f"[ADP] {dataset}: {len(items)} questions; pool~{n_distract + 1}; gate={gate}; model={model}")

    ans_llm = get_llm(provider=provider, model=model, temperature=0.0, max_tokens=24)
    eval_llm = get_llm(provider=provider, model=model, temperature=0.0, max_tokens=400)
    shift_llm = None
    if gate in ("logit_shift", "grounded"):
        shift_llm = get_llm(provider=provider, model=model, temperature=0.0,
                            max_tokens=3, logprobs=True, top_logprobs=10)
    sample_llm = get_llm(provider=provider, model=model, temperature=0.7, max_tokens=24)

    rand_rng = random.Random(1000 + seed)  # deterministic exposure-matched trigger

    n_rows = 0
    with open(out_path, "w") as out:
        for qi, it in enumerate(items):
            pool = it["pool"]

            # closed_book
            AD.reset_calls()
            cb = answer_fixed(ans_llm, it["question"], it["options"], [])
            cb_in = AD.get_input_tokens()
            if throttle:
                time.sleep(throttle)
            # naive_all
            AD.reset_calls()
            na = answer_fixed(ans_llm, it["question"], it["options"], pool)
            na_in = AD.get_input_tokens()
            if throttle:
                time.sleep(throttle)
            # adaptive
            AD.reset_calls()
            if gate == "consistency":
                ar = AD.adaptive_answer_sc(ans_llm, sample_llm, eval_llm, it["question"], it["options"], pool,
                                           n_samples=n_samples, agree_high=0.8, agree_low=0.5, throttle=throttle)
            elif gate == "flip":
                ar = AD.adaptive_answer_flip(ans_llm, eval_llm, it["question"], it["options"], pool,
                                             throttle=throttle)
            elif gate == "logit_shift":
                ar = LS.logit_shift_answer(shift_llm, it["question"], it["options"], pool,
                                           tau=0.15, throttle=throttle)
            elif gate == "grounded":
                ar = GR.grounded_answer(shift_llm, it["question"], it["options"], pool,
                                        tau_m=0.15, tau_g=0.5, throttle=throttle)
            elif gate == "flip_nofilter":
                ar = AD.adaptive_answer_flip_nofilter(ans_llm, eval_llm, it["question"],
                                                      it["options"], pool, throttle=throttle)
            elif gate == "eval_only":
                ar = AD.adaptive_answer_eval_only(ans_llm, eval_llm, it["question"],
                                                  it["options"], pool, throttle=throttle)
            elif gate == "rand_trigger":
                ar = AD.adaptive_answer_rand_trigger(ans_llm, eval_llm, it["question"],
                                                     it["options"], pool,
                                                     flip_rate=FLIP_RATE.get(dataset, 0.2),
                                                     rng=rand_rng, throttle=throttle)
            else:
                ar = AD.adaptive_answer(ans_llm, eval_llm, it["question"], it["options"], pool,
                                        tau_high=tau_high, tau_low=tau_low, throttle=throttle)
            adaptive_calls = AD.get_calls()
            adaptive_in = AD.get_input_tokens()

            for cond, pred, tokens, extra in [
                ("closed_book", cb, 0, {"calls": 1, "in_tokens": cb_in}),
                ("naive_all", na, sum(_approx_tokens(c["content"]) for c in pool),
                 {"calls": 1, "in_tokens": na_in}),
                ("adaptive", ar.pred, ar.tokens,
                 {"mode": ar.mode, "confidence": ar.confidence, "n_kept": len(ar.kept_context),
                  "calls": adaptive_calls, "in_tokens": adaptive_in, "movement": ar.movement,
                  "groundedness": ar.groundedness,
                  "cb_pred": ar.closed_book_pred, "ctx_pred": ar.ctx_pred}),
            ]:
                row = {
                    "qid": it["qid"], "dataset": dataset, "condition": cond,
                    "pred": pred, "answer": it["answer"],
                    "correct": int(pred == it["answer"]) if pred else 0,
                    "tokens": tokens, "pool_size": len(pool), **extra,
                }
                out.write(json.dumps(row) + "\n")
                out.flush()
                n_rows += 1

            if (qi + 1) % 5 == 0:
                print(f"[ADP] {qi+1}/{len(items)} questions, {n_rows} rows")

    print(f"[ADP] done: {n_rows} rows -> {out_path}")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["medqa", "pubmedqa"])
    ap.add_argument("--n-questions", type=int, default=50)
    ap.add_argument("--n-distract", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=None)
    ap.add_argument("--provider", default=None)
    ap.add_argument("--throttle", type=float, default=0.4)
    ap.add_argument("--tau-high", type=int, default=70)
    ap.add_argument("--tau-low", type=int, default=45)
    ap.add_argument("--gate", choices=["verbalized", "consistency", "flip", "logit_shift",
                                        "grounded", "flip_nofilter", "eval_only",
                                        "rand_trigger"], default="verbalized")
    ap.add_argument("--n-samples", type=int, default=5)
    args = ap.parse_args()
    run(args.dataset, args.n_questions, args.n_distract, args.seed, args.model, args.provider,
        args.throttle, args.tau_high, args.tau_low, args.gate, args.n_samples)


if __name__ == "__main__":
    main()
