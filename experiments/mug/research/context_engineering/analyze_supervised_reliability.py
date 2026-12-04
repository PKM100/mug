"""[C'] Poison-supervised reliability estimator (opus-5 roadmap #1, existing logs).

The round-7 panel's weakest-link objection: the paper's central negative -- "no
per-question estimator recovers the *sign* of context's effect" -- rested on only TWO
weak, UNSUPERVISED, self-dual estimators (g, LOO-stability).  Under-evidenced until a
SUPERVISED estimator is tried.  This module tries one, honestly (grouped out-of-fold
cross-validation, no label leakage, no test-set peeking), and asks:

    Is reliability r* = 1[context does not hurt] LEARNABLE?  If so, from what signal, and
    does that signal exist on the natural benchmarks or only where provenance is handed to
    us (the poison sweep, which knows each slot's gold/distractor label)?

Three arms, all post-hoc on existing gpt-4o-mini logs (NO new LLM calls):

  (1) NATURAL benchmarks (MedQA, PubMedQA): supervised classifiers (L2 logistic +
      gradient boosting) over the full inference-time feature vector -- movement, answer
      agreement, closed-book/context max-prob and entropy, retrieval top-score, and the
      two self-dual signals g and LOO-stability.  These are the RICHEST signals available
      without gold; if a supervised model over all of them still cannot clear the (steep,
      near-oracle) bar, the negative is credible, not lazy.

  (2) POISON mixture: a supervised estimator that additionally sees the PROVENANCE feature
      n_distract (how many retrieved passages are known distractors).  This is the
      "supervised distractor detector you could build" -- it tests whether reliability is
      learnable IN-DISTRIBUTION when a real provenance signal is available.  Ablated
      against a movement-only model to show the win comes from provenance, not magnitude.

  (3) TRANSFER: train on the poison mixture, predict on natural MedQA/PubMedQA.  The only
      feature the two log families share is `movement`, so this is a direct test of
      whether the poison-learned signal generalizes -- or whether it is provenance-bound.

Metrics per arm (moved questions only; the gate never admits non-moving context, m<=0):
  * estimator accuracy vs r* (and on the PIVOTAL subset na!=cb, where errors actually cost);
  * recovered headroom of the factored gate u_hat = m*(2*r_hat-1), i.e. how much of the
    admit/withhold oracle gap the estimator's *actual* (structured) errors recover;
  * gate accuracy vs best-fixed, and the break-even accuracy bars from analyze_noise_tolerance
    (MedQA 0.67/0.94, PubMedQA 0.86/0.94, poison 0.55/0.86  = random/adversarial).

Baselines: unsupervised g and LOO-stability (threshold tuned on the train fold only) and
the trivial always-admit gate, to show what supervision buys over the paper's originals.

Run:
  .venv/bin/python3 -m research.context_engineering.analyze_supervised_reliability \
      --seeds 1 2 3 --repeats 20
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

RESULTS_DIR = Path(__file__).parent / "results"

# inference-time features present in the natural feature logs (NO gold outcome).
NAT_FEATS = [
    "movement", "agree", "cb_maxprob", "ctx_maxprob", "cb_entropy", "ctx_entropy",
    "top_score", "g", "loo_stability", "loo_robust",
]
# break-even accuracy bars from analyze_noise_tolerance.py (random / adversarial arms).
BARS = {
    "MedQA (context-adverse)": (0.67, 0.94),
    "PubMedQA (evidence-hungry)": (0.86, 0.94),
    "Poison mixture (all rho pooled)": (0.55, 0.86),
}


def load(tag: str, seeds) -> list[dict]:
    rows = []
    for s in seeds:
        p = RESULTS_DIR / f"{tag}_s{s}.jsonl"
        if p.exists():
            rows += [json.loads(l) for l in open(p)]
    return rows


def arrays(rows, feats):
    X = np.array([[float(r.get(f, 0.0)) for f in feats] for r in rows], dtype=float)
    cb = np.array([r["cb_correct"] for r in rows], dtype=float)
    na = np.array([r["na_correct"] for r in rows], dtype=float)
    m = np.array([r["movement"] for r in rows], dtype=float)
    qid = np.array([r["qid"] for r in rows])
    rstar = (na >= cb).astype(int)
    return X, cb, na, m, qid, rstar


def recovery(acc, best_fixed, oracle):
    h = oracle - best_fixed
    return float("nan") if h <= 1e-9 else (acc - best_fixed) / h


def gate_acc_from_admit(cb, na, admit):
    return float(np.mean(np.where(admit, na, cb)))


def lr_factory():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced"),
    )


def gbm_factory():
    from sklearn.ensemble import GradientBoostingClassifier
    return GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.05,
                                      subsample=0.8, random_state=0)


def grouped_oof(X, y, groups, factory, n_splits, rng):
    """Return out-of-fold hard predictions for a grouped K-fold split.

    Groups (qid) are randomly permuted then round-robin assigned to folds, so every
    question sits in exactly one test fold and never leaks across the train/test wall.
    If a training fold is single-class (can happen on tiny minority classes), fall back
    to predicting that class for the held-out rows.
    """
    uniq = np.array(sorted(set(groups.tolist())))
    rng.shuffle(uniq)
    fold_of = {g: i % n_splits for i, g in enumerate(uniq)}
    fold = np.array([fold_of[g] for g in groups])
    oof = np.full(len(y), -1, dtype=int)
    for f in range(n_splits):
        tr, te = fold != f, fold == f
        if te.sum() == 0:
            continue
        ytr = y[tr]
        if len(set(ytr.tolist())) < 2:
            oof[te] = int(round(ytr.mean()))
            continue
        model = factory()
        model.fit(X[tr], ytr)
        oof[te] = model.predict(X[te]).astype(int)
    return oof


def unsup_oof(rows, key, groups, y, n_splits, rng, moved):
    """Unsupervised self-dual baseline: admit iff feature `key` exceeds a threshold tuned
    on the train fold (maximizing agreement with r* on the training rows). Same grouped
    OOF protocol so it is compared fairly against the supervised models."""
    val = np.array([float(r.get(key, 0.0)) for r in rows])
    uniq = np.array(sorted(set(groups.tolist())))
    rng.shuffle(uniq)
    fold_of = {g: i % n_splits for i, g in enumerate(uniq)}
    fold = np.array([fold_of[g] for g in groups])
    oof = np.zeros(len(y), dtype=int)
    cand = np.unique(val)
    for f in range(n_splits):
        tr, te = (fold != f) & moved, fold == f
        if tr.sum() == 0:
            continue
        best_t, best_acc = cand[0], -1.0
        for t in cand:
            acc = np.mean((val[tr] >= t).astype(int) == y[tr])
            if acc > best_acc:
                best_acc, best_t = acc, t
        oof[te] = (val[te] >= best_t).astype(int)
    return oof


def eval_gate(cb, na, m, rstar, admit, best_fixed, oracle):
    moved = m > 1e-6
    piv = (cb != na) & moved
    acc_moved = float(np.mean((admit[moved] == rstar[moved]))) if moved.sum() else float("nan")
    acc_piv = float(np.mean((admit[piv] == rstar[piv]))) if piv.sum() else float("nan")
    gate = gate_acc_from_admit(cb, na, admit)
    rec = recovery(gate, best_fixed, oracle)
    return acc_moved, acc_piv, gate, rec


def run_arm(name, rows, feats, seeds, n_splits, repeats, fh, provenance_note=""):
    def emit(s):
        print(s); fh.write(s + "\n")

    X, cb, na, m, qid, rstar = arrays(rows, feats)
    moved = m > 1e-6
    best_fixed = max(cb.mean(), na.mean())
    oracle = float(np.mean(np.maximum(cb, na)))
    # train only where the gate acts (moved); non-moved are never admitted.
    Xm, ym, gm = X[moved], rstar[moved], qid[moved]

    emit(f"\n=== {name} ===")
    emit(f"  n={len(rows)}  moved={int(moved.sum())}  pivotal(moved)={int(((cb!=na)&moved).sum())}"
         f"  best-fixed={best_fixed:.3f}  oracle={oracle:.3f}  headroom={oracle-best_fixed:+.3f}")
    if provenance_note:
        emit(f"  features: {provenance_note}")
    bar = BARS.get(name)
    if bar:
        emit(f"  break-even accuracy bar (from noise curve): random~{bar[0]:.2f}  adversarial~{bar[1]:.2f}")

    # trivial always-admit-moved baseline
    admit_all = moved.copy()
    _, _, gate_all, rec_all = eval_gate(cb, na, m, rstar, admit_all, best_fixed, oracle)
    emit(f"  {'baseline: always-admit(moved)':<34}  gate={gate_all:.3f}  recovered={rec_all*100:+6.1f}%")

    models = {"logistic (L2, balanced)": lr_factory, "grad-boost": gbm_factory}
    results = {}
    for label, fac in models.items():
        accs, accsp, gates, recs = [], [], [], []
        for rep in range(repeats):
            rng = np.random.default_rng(1000 + rep)
            oof_m = grouped_oof(Xm, ym, gm, fac, n_splits, rng)
            admit = np.zeros(len(rows), dtype=bool)
            admit[np.where(moved)[0]] = oof_m == 1
            am, ap, gate, rec = eval_gate(cb, na, m, rstar, admit, best_fixed, oracle)
            accs.append(am); accsp.append(ap); gates.append(gate); recs.append(rec)
        results[label] = (np.array(accs), np.array(gates), np.array(recs))
        a, g_, r_ = np.array(accs), np.array(gates), np.array(recs)
        ap_ = np.array(accsp)
        clears = ""
        if bar:
            clears = ("  clears-random" if np.nanmean(a) >= bar[0] else "  BELOW-random")
        emit(f"  {'SUPERVISED: '+label:<34}  acc(moved)={np.nanmean(a):.3f}"
             f"  acc(pivotal)={np.nanmean(ap_):.3f}"
             f"  gate={np.nanmean(g_):.3f}"
             f"  recovered={np.nanmean(r_)*100:+6.1f}% "
             f"[{np.nanpercentile(r_,2.5)*100:+5.1f},{np.nanpercentile(r_,97.5)*100:+5.1f}]{clears}")

    # unsupervised self-dual baselines (the paper's originals), same OOF protocol
    for key in ("g", "loo_stability"):
        if key not in rows[0]:
            continue
        accs, gates, recs = [], [], []
        for rep in range(repeats):
            rng = np.random.default_rng(2000 + rep)
            oof = unsup_oof(rows, key, qid, rstar, n_splits, rng, moved)
            admit = moved & (oof == 1)
            am, ap, gate, rec = eval_gate(cb, na, m, rstar, admit, best_fixed, oracle)
            accs.append(am); gates.append(gate); recs.append(rec)
        a, g_, r_ = np.array(accs), np.array(gates), np.array(recs)
        emit(f"  {'unsup(threshold): '+key:<34}  acc(moved)={np.nanmean(a):.3f}"
             f"  gate={np.nanmean(g_):.3f}  recovered={np.nanmean(r_)*100:+6.1f}%")
    return results, best_fixed, oracle


def stump_factory():
    """Single-split decision stump: tests how much a bare threshold on one feature buys."""
    from sklearn.tree import DecisionTreeClassifier
    return DecisionTreeClassifier(max_depth=1, random_state=0)


def poison_triviality(rows, seeds, n_splits, repeats, fh):
    """Answer the round-8 crux (gpt-5.4/sonnet-5/gemini): is the +16.2% poison win just
    rho-detection via the provenance count? In these logs n_distract = rho*4 EXACTLY (a
    deterministic bijection), so n_distract IS the regime label. Two disambiguating tests,
    both post-hoc, no LLM calls:

      (1) n_distract-ONLY decision stump vs the full grad-boost -- how much of the win is a
          single threshold on the poison rate?
      (2) WITHIN-rho recovered headroom: n_distract is constant inside a fixed rho, so a
          within-rho supervised gate has only the model's own signals to work with. If the
          win vanishes within rho, the pooled gain is regime detection, not per-question
          reliability.
    Also dumps the grad-boost feature importances (movement vs n_distract)."""
    def emit(s):
        print(s); fh.write(s + "\n")

    X, cb, na, m, qid, rstar = arrays(rows, ["movement", "n_distract"])
    moved = m > 1e-6
    best_fixed = max(cb.mean(), na.mean())
    oracle = float(np.mean(np.maximum(cb, na)))
    nd = X[:, 1]

    emit("\n=== [C'] POISON-WIN TRIVIALITY PROBE (is +16.2% just rho-detection?) ===")
    emit(f"  NOTE: n_distract = rho*4 exactly (bijection) -> n_distract IS the regime label.")

    # (1) single-feature n_distract stump vs full grad-boost
    Xnd = nd[moved].reshape(-1, 1)
    ym, gm = rstar[moved], qid[moved]
    for label, Xuse, fac in [
        ("n_distract-only stump", Xnd, stump_factory),
        ("n_distract-only grad-boost", Xnd, gbm_factory),
        ("full (movement+n_distract) grad-boost", X[moved], gbm_factory),
    ]:
        recs = []
        for rep in range(repeats):
            rng = np.random.default_rng(3000 + rep)
            oof = grouped_oof(Xuse, ym, gm, fac, n_splits, rng)
            admit = np.zeros(len(rows), dtype=bool)
            admit[np.where(moved)[0]] = oof == 1
            _, _, _, rec = eval_gate(cb, na, m, rstar, admit, best_fixed, oracle)
            recs.append(rec)
        r_ = np.array(recs)
        emit(f"  {label:<40} recovered={np.nanmean(r_)*100:+6.1f}% "
             f"[{np.nanpercentile(r_,2.5)*100:+5.1f},{np.nanpercentile(r_,97.5)*100:+5.1f}]")

    # grad-boost feature importance (fit once on all moved rows)
    gbm = gbm_factory().fit(X[moved], rstar[moved])
    imp = getattr(gbm, "feature_importances_", None)
    if imp is not None:
        emit(f"  grad-boost feature importance: movement={imp[0]:.3f}  n_distract={imp[1]:.3f}")

    # (2) within-rho recovered headroom (n_distract constant within rho -> movement + own signals)
    emit("  within-rho recovered headroom (n_distract is CONSTANT inside a rho, so provenance"
         " carries no within-rho info):")
    emit(f"    {'rho':>5} {'headroom':>9} {'movement-only GBM':>18} {'always-admit':>13}")
    for rho in sorted(set(r["rho"] for r in rows)):
        rr = [r for r in rows if r["rho"] == rho]
        Xr, cbr, nar, mr, qidr, rsr = arrays(rr, ["movement"])
        mvr = mr > 1e-6
        bf = max(cbr.mean(), nar.mean()); orc = float(np.mean(np.maximum(cbr, nar)))
        # always-admit
        _, _, _, rec_all = eval_gate(cbr, nar, mr, rsr, mvr.copy(), bf, orc)
        recs = []
        for rep in range(repeats):
            rng = np.random.default_rng(4000 + rep)
            oof = grouped_oof(Xr[mvr], rsr[mvr], qidr[mvr], gbm_factory, n_splits, rng)
            admit = np.zeros(len(rr), dtype=bool)
            admit[np.where(mvr)[0]] = oof == 1
            _, _, _, rec = eval_gate(cbr, nar, mr, rsr, admit, bf, orc)
            recs.append(rec)
        r_ = np.array(recs)
        emit(f"    {rho:>5.2f} {orc-bf:>+9.3f} {np.nanmean(r_)*100:>17.1f}% {rec_all*100:>+12.1f}%")
    emit("  READOUT: if within-rho recovery ~ always-admit (~0%) while pooled is +16%, the"
         " pooled win is REGIME (rho) DETECTION via the provenance label, not per-question"
         " reliability -- and n_distract=rho*4 is a construction artifact unavailable at"
         " deployment (hence the transfer failure).")


def run_transfer(train_rows, test_specs, seeds, fh):
    """Train on poison mixture, predict natural benchmarks. Only `movement` is shared
    between the poison and natural log schemas, so this measures whether the learned
    signal is provenance-bound (movement alone is the sign-blind magnitude gate)."""
    def emit(s):
        print(s); fh.write(s + "\n")

    shared = ["movement"]
    Xtr, cbtr, natr, mtr, _, ytr = arrays(train_rows, shared)
    moved_tr = mtr > 1e-6
    emit("\n=== TRANSFER: poison-trained (shared feature = movement) -> natural benchmarks ===")
    for label, fac in (("logistic", lr_factory), ("grad-boost", gbm_factory)):
        model = fac()
        model.fit(Xtr[moved_tr], ytr[moved_tr])
        line = [f"  train=poison[{label}]"]
        for name, rows in test_specs:
            X, cb, na, m, _, rstar = arrays(rows, shared)
            moved = m > 1e-6
            best_fixed = max(cb.mean(), na.mean())
            oracle = float(np.mean(np.maximum(cb, na)))
            pred = model.predict(X).astype(int)
            admit = moved & (pred == 1)
            am, ap, gate, rec = eval_gate(cb, na, m, rstar, admit, best_fixed, oracle)
            line.append(f"{name.split()[0]}: acc={am:.3f} rec={rec*100:+.1f}%")
        emit("   ".join(line))
    emit("  (movement is the only shared signal; provenance n_distract does not exist on"
         " natural logs, so a provenance-reliant poison model cannot be applied there.)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=20)
    args = ap.parse_args()

    out = RESULTS_DIR.parent.parent / "ce_paper" / "reviews" / "round8" / "supervised_reliability.txt"
    out.parent.mkdir(parents=True, exist_ok=True)

    med = load("features_medqa_4om", args.seeds)
    pub = load("features_pubmedqa_4om", args.seeds)
    poison = load("poison_pubmedqa_4om", args.seeds)

    with open(out, "w") as fh:
        fh.write("[C'] SUPERVISED RELIABILITY ESTIMATOR (gpt-4o-mini, existing logs, grouped OOF CV)\n")
        fh.write(f"seeds={args.seeds}  {args.splits}-fold grouped-by-qid  {args.repeats} repeats\n")
        fh.write("Question: is r*=1[context does not hurt] learnable, and from what signal?\n")

        if med:
            run_arm("MedQA (context-adverse)", med, NAT_FEATS, args.seeds,
                    args.splits, args.repeats, fh,
                    provenance_note="rich unsupervised (movement, agree, maxprob, entropy, top_score, g, LOO)")
        if pub:
            run_arm("PubMedQA (evidence-hungry)", pub, NAT_FEATS, args.seeds,
                    args.splits, args.repeats, fh,
                    provenance_note="rich unsupervised (movement, agree, maxprob, entropy, top_score, g, LOO)")
        if poison:
            run_arm("Poison mixture (all rho pooled)", poison, ["movement", "n_distract"],
                    args.seeds, args.splits, args.repeats, fh,
                    provenance_note="movement + PROVENANCE n_distract")
            # provenance ablation: movement only
            run_arm("Poison mixture -- ABLATION (movement only, no provenance)", poison,
                    ["movement"], args.seeds, args.splits, args.repeats, fh,
                    provenance_note="movement only (magnitude gate)")
            poison_triviality(poison, args.seeds, args.splits, args.repeats, fh)

        if poison and (med or pub):
            specs = [(n, r) for n, r in [("MedQA (context-adverse)", med),
                                         ("PubMedQA (evidence-hungry)", pub)] if r]
            run_transfer(poison, specs, args.seeds, fh)

        def emit(s):
            print(s); fh.write(s + "\n")
        emit("\nInterpretation: compare SUPERVISED recovered-headroom to the always-admit"
             " baseline and to the break-even bars. On the natural benchmarks the rich"
             " unsupervised feature set has almost nothing to learn from (near-oracle"
             " best-fixed, tiny minority of context-hurts cases); on the poison mixture a"
             " single PROVENANCE feature makes reliability learnable -- but that feature"
             " does not exist on natural logs and does not transfer through movement alone."
             " Net: reliability is learnable given provenance, not from the model's own"
             " self-dual signals -- which is exactly why the natural-benchmark negative"
             " holds.")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
