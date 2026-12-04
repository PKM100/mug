"""Poison-rate sweep -> the sign-crossing curve (roadmap #1, new headline).

Within a SINGLE dataset (PubMedQA, which has a real gold abstract), hold the pool
size fixed at K and sweep the poison rate

    rho = (# distractor passages) / K        rho in {0, .25, .5, .75, 1.0}

filling the remaining (K - d) slots with REAL gold-support passages (sentence
chunks of the gold abstract -- naturalistic, no synthesis) and d slots with
topically-retrieved textbook distractors. For each question and each rho we measure
answer-movement m = TV(closed-book dist, context dist) and the signed outcome
delta = na_correct - cb_correct.

Hypothesis: r(m, delta) is a smooth, monotone-decreasing function of rho that
crosses zero at a model-specific rho* -- turning the two-point regime anecdote into
a continuous law and giving a per-model "distractor tolerance" rho*.

Efficient: one closed-book call/question, then one context call per rho (K+1... i.e.
1 + len(RHOS) calls/question). gpt-4o-mini, resumable, run under caffeinate.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

from providers.llm import get_llm
from research.context_engineering.data import CorpusIndex
from research.context_engineering import logit_shift as LS
from research.context_engineering.pubmedqa_study import (  # type: ignore
    load_pubmedqa, OPTIONS as PMQA_OPTIONS, PUBMEDQA_FILE,
)

RESULTS_DIR = Path(__file__).parent / "results"
RHOS = [0.0, 0.25, 0.5, 0.75, 1.0]
POOL_K = 4


def _raw_contexts() -> dict:
    d = json.loads(Path(PUBMEDQA_FILE).read_text())
    return {f"pubmedqa:{pmid}": q.get("CONTEXTS", []) for pmid, q in d.items()}


def support_chunks(contexts: list[str], k: int) -> list[str]:
    """Split the real gold abstract into k roughly-equal support passages (by
    sentence), so support is naturalistic (real gold text), not synthesized."""
    text = " ".join(contexts).strip()
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if not sents:
        return [text] * k
    if len(sents) < k:
        # split longest sentences on clause boundaries until we have k pieces
        while len(sents) < k:
            sents.sort(key=len, reverse=True)
            longest = sents.pop(0)
            mid = len(longest) // 2
            cut = longest.find(" ", mid)
            if cut == -1:
                sents.append(longest)
                break
            sents.append(longest[:cut].strip())
            sents.append(longest[cut:].strip())
    # partition sents into k contiguous groups
    groups, per = [], max(1, len(sents) // k)
    for i in range(k):
        lo = i * per
        hi = (i + 1) * per if i < k - 1 else len(sents)
        chunk = " ".join(sents[lo:hi]).strip()
        groups.append(chunk if chunk else sents[min(lo, len(sents) - 1)])
    return groups[:k]


def build_pool(support: list[str], distractors: list[dict], d: int, k: int, seed: int) -> list[dict]:
    n_sup = k - d
    pool = []
    for i in range(n_sup):
        pool.append({"id": f"SUP{i}", "title": "Study abstract", "content": support[i], "is_gold": True})
    for i in range(d):
        dd = distractors[i]
        pool.append({"id": dd["id"], "title": dd.get("title", ""), "content": dd["content"], "is_gold": False})
    random.Random(seed).shuffle(pool)
    return pool


def run(seed: int, n_questions: int, throttle: float, tag: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"poison_pubmedqa{tag}_s{seed}.jsonl"
    if out_path.exists():
        n = sum(1 for _ in open(out_path))
        if n >= n_questions * len(RHOS):
            print(f"[PS] {out_path.name} already has {n} rows; skip.")
            return out_path

    print("[PS] loading corpus index ...")
    index = CorpusIndex().build()
    qs = load_pubmedqa(n_questions, seed)
    ctx_map = _raw_contexts()
    shift_llm = get_llm(provider="copilot", model="gpt-4o-mini", temperature=0.0,
                        max_tokens=3, logprobs=True, top_logprobs=10)

    n_rows = 0
    with open(out_path, "w") as out:
        for qi, q in enumerate(qs):
            ans = q["answer"]
            question = q["question"]
            support = support_chunks(ctx_map.get(q["qid"], [q["gold_context"]]), POOL_K)
            distractors = index.search(question, k=POOL_K + 4)[:POOL_K]

            cb_pred, p_cb = LS.answer_dist(shift_llm, question, PMQA_OPTIONS, [])
            cb_correct = int(cb_pred == ans) if cb_pred else 0
            if throttle:
                time.sleep(throttle)

            for rho in RHOS:
                d = round(rho * POOL_K)
                pool = build_pool(support, distractors, d, POOL_K, seed * 1000 + qi)
                na_pred, p_ctx = LS.answer_dist(shift_llm, question, PMQA_OPTIONS, pool)
                movement = LS.total_variation(p_cb, p_ctx) if (p_cb and p_ctx) else (
                    0.0 if (na_pred is None or na_pred == cb_pred) else 1.0)
                na_correct = int(na_pred == ans) if na_pred else 0
                out.write(json.dumps({
                    "qid": q["qid"], "seed": seed, "rho": rho, "n_distract": d,
                    "movement": movement, "cb_pred": cb_pred, "na_pred": na_pred, "answer": ans,
                    "cb_correct": cb_correct, "na_correct": na_correct,
                    "delta": na_correct - cb_correct,
                }) + "\n")
                out.flush()
                n_rows += 1
                if throttle:
                    time.sleep(throttle)
            if (qi + 1) % 20 == 0:
                print(f"    s{seed}: {qi + 1}/{len(qs)}")
    print(f"[PS] wrote {n_rows} rows -> {out_path}")
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n-questions", type=int, default=100)
    ap.add_argument("--throttle", type=float, default=0.0)
    ap.add_argument("--tag", default="_4om")
    args = ap.parse_args()
    run(args.seed, args.n_questions, args.throttle, args.tag)


if __name__ == "__main__":
    main()
