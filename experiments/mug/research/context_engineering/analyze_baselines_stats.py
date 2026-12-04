"""F4 + F5 stats for the practical-baselines table (no new LLM calls).

F4 (dev-tuned retrieval threshold): the tau reported in tab:baselines is chosen on
the test data (an upper bound). Here we report an HONEST held-out number: nested
GroupKFold(5) by qid -- tune tau on the training folds, evaluate on the held-out
fold, average. Reported alongside the test-optimal tau so the gap is explicit.

F5 (paired significance): exact McNemar tests for CAD(alpha) and the retrieval-
threshold gate and the movement gate, each vs best-fixed, from per-question paired
correctness.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

RESULTS_DIR = Path(__file__).parent / "results"
EPS = 1e-6


def cad_pred(p_cb, p_ctx, alpha):
    if not p_cb or not p_ctx:
        return None
    best, bestv = None, -1e18
    for k in set(p_cb) | set(p_ctx):
        lp = (1 + alpha) * math.log(max(p_ctx.get(k, 0.0), EPS)) \
            - alpha * math.log(max(p_cb.get(k, 0.0), EPS))
        if lp > bestv:
            bestv, best = lp, k
    return best


def tv(p, q):
    if not p or not q:
        return 0.0
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in set(p) | set(q))


def load(dataset, seeds):
    rows = []
    for s in seeds:
        p = RESULTS_DIR / f"baselines_{dataset}_4om_s{s}.jsonl"
        if p.exists():
            rows += [json.loads(l) for l in open(p)]
    return rows


def mcnemar_exact(a_correct, b_correct):
    """Two-sided exact McNemar p-value between two paired binary-correctness vectors
    (a vs b). Returns (b01, b10, p) where b01 = a wrong & b right, etc."""
    b01 = sum(1 for a, b in zip(a_correct, b_correct) if a == 0 and b == 1)
    b10 = sum(1 for a, b in zip(a_correct, b_correct) if a == 1 and b == 0)
    n = b01 + b10
    if n == 0:
        return b01, b10, 1.0
    k = min(b01, b10)
    # two-sided exact binomial at p=0.5
    p = 0.0
    for i in range(0, k + 1):
        p += math.comb(n, i) * 0.5 ** n
    p = min(1.0, 2 * p)
    return b01, b10, p


def nested_cv_tau(rows, groups, n_splits=5):
    """Held-out accuracy of the retrieval-threshold gate with tau tuned on training
    folds only (GroupKFold by qid). Returns (heldout_acc, mean_tau)."""
    scores = np.array([r["top_score"] for r in rows])
    ans = [r["answer"] for r in rows]
    na_pred = [r["na_pred"] for r in rows]
    cb_pred = [r["cb_pred"] for r in rows]
    uniq = sorted(set(groups))
    fold_of = {g: i % n_splits for i, g in enumerate(uniq)}
    idx_fold = np.array([fold_of[g] for g in groups])

    def acc_on(idxs, tau):
        c = 0
        for i in idxs:
            pred = na_pred[i] if scores[i] >= tau else cb_pred[i]
            c += int(pred == ans[i])
        return c / len(idxs)

    heldout_correct, taus_used = [], []
    cand_taus = sorted(set(scores.tolist()))
    for f in range(n_splits):
        train = np.where(idx_fold != f)[0]
        test = np.where(idx_fold == f)[0]
        if len(test) == 0:
            continue
        best_tau, best_a = cand_taus[0], -1
        for tau in cand_taus:
            a = acc_on(train, tau)
            if a > best_a:
                best_a, best_tau = a, tau
        taus_used.append(best_tau)
        for i in test:
            pred = na_pred[i] if scores[i] >= best_tau else cb_pred[i]
            heldout_correct.append(int(pred == ans[i]))
    return float(np.mean(heldout_correct)), float(np.mean(taus_used))


def report(dataset, seeds, fh):
    rows = load(dataset, seeds)
    if not rows:
        return
    groups = [r["qid"] for r in rows]
    ans = [r["answer"] for r in rows]
    cb = [r["cb_correct"] for r in rows]
    na = [r["na_correct"] for r in rows]
    best_is_naive = np.mean(na) > np.mean(cb)
    bf = na if best_is_naive else cb  # per-question best-fixed correctness vector
    bf_name = "naive" if best_is_naive else "closed-book"

    def emit(s):
        print(s); fh.write(s + "\n")

    emit(f"\n=== {dataset}  (n={len(rows)}, seeds={seeds}) ===")
    emit(f"  best-fixed = {bf_name}  ({np.mean(bf):.3f})")

    # CAD rows
    for alpha in (0.5, 1.0):
        preds = [cad_pred(r.get("p_cb"), r.get("p_ctx"), alpha) or r["na_pred"] for r in rows]
        cc = [int(p == ans[i]) for i, p in enumerate(preds)]
        b01, b10, p = mcnemar_exact(bf, cc)
        emit(f"  CAD(a={alpha}) {np.mean(cc):.3f}  vs best-fixed: "
             f"b(bf-only-right)={b10} c(cad-only-right)={b01} McNemar p={p:.3g}")

    # retrieval-threshold: test-optimal + nested-CV honest
    scores = np.array([r["top_score"] for r in rows])
    na_pred = [r["na_pred"] for r in rows]
    cb_pred = [r["cb_pred"] for r in rows]
    def gate_correct(tau):
        return [int((na_pred[i] if scores[i] >= tau else cb_pred[i]) == ans[i]) for i in range(len(rows))]
    cand = sorted(set(scores.tolist()))
    best_tau, best_a = cand[0], -1
    for tau in cand:
        a = np.mean(gate_correct(tau))
        if a > best_a:
            best_a, best_tau = a, tau
    opt_correct = gate_correct(best_tau)
    b01, b10, p = mcnemar_exact(bf, opt_correct)
    emit(f"  retrieval-thresh test-optimal tau={best_tau:.3f}: {best_a:.3f}  "
         f"vs best-fixed McNemar p={p:.3g}")
    ho_acc, ho_tau = nested_cv_tau(rows, groups)
    emit(f"  retrieval-thresh nested-CV (held-out, tuned on train folds): "
         f"{ho_acc:.3f}  (mean tau={ho_tau:.3f})  [HONEST, F4]")

    # movement gate (MUG influence-only, same answerer)
    tau_m = 0.15
    mov_correct = [int((na_pred[i] if tv(rows[i].get("p_cb"), rows[i].get("p_ctx")) >= tau_m
                        else cb_pred[i]) == ans[i]) for i in range(len(rows))]
    b01, b10, p = mcnemar_exact(bf, mov_correct)
    emit(f"  movement gate (tau_m={tau_m}) {np.mean(mov_correct):.3f}  vs best-fixed: "
         f"b={b10} c={b01} McNemar p={p:.3g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    args = ap.parse_args()
    out = RESULTS_DIR.parent.parent / "ce_paper" / "reviews" / "round4" / "baselines_stats.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        fh.write("F4 (nested-CV tau) + F5 (McNemar) for practical baselines\n")
        for ds in ("medqa", "pubmedqa"):
            report(ds, args.seeds, fh)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
