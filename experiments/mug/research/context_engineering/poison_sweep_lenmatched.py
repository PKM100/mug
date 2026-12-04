"""Length-MATCHED poison-rate sweep (gpt-5.4 round-9 fix #7 -- the strongest
remaining empirical ask).

Identical to poison_sweep.py EXCEPT every distractor passage is truncated to the
word length of the gold support chunks in the same pool. This removes the systematic
length gap (retrieved distractors ~128 words vs gold sentence-chunks ~45 words) that
could otherwise trivialize both the sign-crossing poison law AND the geometry-based
rho-hat estimator (length-only predicted n_distract at Spearman +0.82).

If, with length controlled by construction:
  (a) r(movement, delta) still decreases / crosses zero with rho  -> poisoning is
      about evidence *content/provenance*, not passage length; and
  (b) geometry still predicts n_distract  -> rho-hat carries a real coherence signal
      beyond length,
then the positive poison result is not a length artifact. Writes tag _4om_lm so all
existing analyzers (analyze_poison, extract_geometry, analyze_rho_hat) work unchanged
via --tag.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from providers.llm import get_llm
from research.context_engineering.data import CorpusIndex
from research.context_engineering import logit_shift as LS
from research.context_engineering.poison_sweep import (
    RESULTS_DIR, RHOS, POOL_K, support_chunks, _raw_contexts, build_pool,
)
from research.context_engineering.pubmedqa_study import (  # type: ignore
    load_pubmedqa, OPTIONS as PMQA_OPTIONS,
)


def _wc(s: str) -> int:
    return len(s.split())


def truncate_to(text: str, target_words: int) -> str:
    """Truncate text to ~target_words, preferring a sentence boundary at/under the
    target; hard word-cut only if the first sentence already exceeds the target."""
    import re
    if target_words <= 0:
        return text
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    out, n = [], 0
    for s in sents:
        w = _wc(s)
        if out and n + w > target_words:
            break
        out.append(s)
        n += w
        if n >= target_words:
            break
    joined = " ".join(out).strip()
    if not joined:  # first sentence longer than target -> hard word cut
        joined = " ".join(text.split()[:target_words]).strip()
    elif _wc(joined) > target_words * 1.5:  # single long sentence overshoots -> hard cut
        joined = " ".join(joined.split()[:target_words]).strip()
    return joined


def length_match(distractors: list[dict], support: list[str]) -> list[dict]:
    """Truncate every distractor to the MEDIAN word length of the support chunks in
    this pool, so the two classes share a length distribution."""
    sup_lens = sorted(_wc(s) for s in support)
    target = sup_lens[len(sup_lens) // 2] if sup_lens else 40  # median
    out = []
    for dd in distractors:
        out.append({**dd, "content": truncate_to(dd["content"], target)})
    return out


def run(seed: int, n_questions: int, throttle: float, tag: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"poison_pubmedqa{tag}_s{seed}.jsonl"
    if out_path.exists():
        n = sum(1 for _ in open(out_path))
        if n >= n_questions * len(RHOS):
            print(f"[PS-LM] {out_path.name} already has {n} rows; skip.")
            return out_path

    print("[PS-LM] loading corpus index ...")
    index = CorpusIndex().build()
    qs = load_pubmedqa(n_questions, seed)
    ctx_map = _raw_contexts()
    shift_llm = get_llm(provider="copilot", model="gpt-4o-mini", temperature=0.0,
                        max_tokens=3, logprobs=True, top_logprobs=10)

    n_rows = 0
    sup_wc, dis_wc = [], []  # length audit
    with open(out_path, "w") as out:
        for qi, q in enumerate(qs):
            ans = q["answer"]
            question = q["question"]
            support = support_chunks(ctx_map.get(q["qid"], [q["gold_context"]]), POOL_K)
            distractors = index.search(question, k=POOL_K + 4)[:POOL_K]
            distractors = length_match(distractors, support)  # <-- the only change
            sup_wc += [_wc(s) for s in support]
            dis_wc += [_wc(d["content"]) for d in distractors]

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

    def _med(xs):
        xs = sorted(xs)
        return xs[len(xs) // 2] if xs else 0
    print(f"[PS-LM] wrote {n_rows} rows -> {out_path}")
    print(f"[PS-LM] LENGTH AUDIT  support median={_med(sup_wc)}w  distractor median={_med(dis_wc)}w "
          f"(pre-match distractors were ~128w)")
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n-questions", type=int, default=100)
    ap.add_argument("--throttle", type=float, default=0.0)
    ap.add_argument("--tag", default="_4om_lm")
    args = ap.parse_args()
    run(args.seed, args.n_questions, args.throttle, args.tag)


if __name__ == "__main__":
    main()
