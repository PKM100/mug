"""[P1] rho-hat: a NON-oracle, deployable reliability estimator from retrieval geometry.

[C'] showed reliability is learnable on the poison mixture (+16.2%) but ONLY via the
provenance count n_distract = 4*rho -- the regime label itself, unknown at deployment and
non-transferring.  This module asks the round-8 field-shaping question: can the poison rate
be recovered from features a deployed system actually has -- the RETRIEVAL GEOMETRY of the
candidate pool (passage embeddings + query), never the gold/distractor labels?

Pipeline (all post-hoc, NO new LLM calls; geometry from the cached MiniLM encoder in
extract_geometry.py):

  (1) rho-hat regression: predict n_distract from geometry alone (grouped-by-qid OOF).
      Report Spearman/Pearson corr of rho-hat with the true poison rate.  This is the
      mechanism check -- does coherence geometry even track rho?

  (2) Geometry reliability gate: feed the geometry features (optionally + movement) into
      the SAME supervised r* gate + grouped OOF protocol as analyze_supervised_reliability,
      and measure recovered headroom on the poison mixture.  Reference points:
        oracle provenance (n_distract)  = +16.2%  (the ceiling, non-deployable)
        movement only                   = -9.5%   (sign-blind magnitude)
        always-admit                    =  0%
      A geometry gate that recovers a real fraction of +16.2% WITHOUT the oracle label
      converts the oracle result into a deployable method.

  (3) rho* rule: the method the poison law literally implies -- admit iff rho-hat < rho*
      (rho* ~ 0.49 from analyze_poison => predicted n_distract < 2).

  (4) TRANSFER: unlike n_distract, geometry is computable on the natural pools too, so we
      train the geometry gate on the poison mixture and apply it to natural MedQA/PubMedQA.
      Does it explain why MedQA sits ABOVE rho* (context-adverse) and PubMedQA BELOW
      (evidence-hungry)?  This is the deployability test n_distract structurally cannot pass.

Run (after extract_geometry has populated the caches):
  .venv/bin/python3 -m research.context_engineering.analyze_rho_hat --seeds 1 2 3 --repeats 20
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np

from research.context_engineering.analyze_supervised_reliability import (
    RESULTS_DIR, load, grouped_oof, eval_gate, recovery, gate_acc_from_admit,
    lr_factory, gbm_factory,
)

warnings.filterwarnings("ignore")

# non-oracle geometry features (n_passages dropped -- constant within every arm).
GEO_FEATS = ["coh_mean", "coh_min", "coh_std", "coh_max", "spec_top", "eigengap",
             "q_max", "q_mean", "q_min", "q_std", "q_gap"]
LEN_FEATS = ["len_mean", "len_std", "len_max", "len_total"]
RHO_STAR = 0.49  # from analyze_poison.py zero-crossing
TAG = "_4om"     # poison-log tag; set to _4om_lm for the length-matched sweep


def merge_poison(seeds) -> list[dict]:
    """Join outcome rows (movement/correctness) with cached geometry by (qid,seed,rho)."""
    out = load(f"poison_pubmedqa{TAG}", seeds)
    geo = {}
    for s in seeds:
        p = RESULTS_DIR / f"geom_poison_pubmedqa{TAG}_s{s}.jsonl"
        if p.exists():
            for l in open(p):
                r = json.loads(l)
                geo[(r["qid"], r["seed"], round(r["rho"], 3))] = r
    merged = []
    for r in out:
        g = geo.get((r["qid"], r["seed"], round(r["rho"], 3)))
        if g:
            merged.append({**r, **{k: g[k] for k in GEO_FEATS + LEN_FEATS}})
    return merged


def merge_natural(dataset, seeds) -> list[dict]:
    out = load(f"features_{dataset}_4om", seeds)
    geo = {}
    for s in seeds:
        p = RESULTS_DIR / f"geom_features_{dataset}_4om_s{s}.jsonl"
        if p.exists():
            for l in open(p):
                r = json.loads(l)
                geo[(r["qid"], r["seed"])] = r
    merged = []
    for r in out:
        g = geo.get((r["qid"], r["seed"]))
        if g:
            merged.append({**r, **{k: g[k] for k in GEO_FEATS + LEN_FEATS}})
    return merged


def arrays(rows, feats):
    X = np.array([[float(r.get(f, 0.0)) for f in feats] for r in rows], dtype=float)
    cb = np.array([r["cb_correct"] for r in rows], dtype=float)
    na = np.array([r["na_correct"] for r in rows], dtype=float)
    m = np.array([r["movement"] for r in rows], dtype=float)
    qid = np.array([r["qid"] for r in rows])
    rstar = (na >= cb).astype(int)
    return X, cb, na, m, qid, rstar


def spearman(a, b):
    ar = np.argsort(np.argsort(a)); br = np.argsort(np.argsort(b))
    ar = ar - ar.mean(); br = br - br.mean()
    denom = (np.sqrt((ar ** 2).sum()) * np.sqrt((br ** 2).sum())) or 1.0
    return float((ar * br).sum() / denom)


def length_control(rows, seeds, n_splits, repeats, fh):
    """gpt-5.4/sonnet-5/gpt-4o length-confound ask: distractors are longer than gold chunks, so
    does rho-hat's signal survive removing passage length? Compare a LENGTH-ONLY predictor to
    geometry, and geometry AFTER residualizing every feature on the length features."""
    def emit(s):
        print(s); fh.write(s + "\n")
    from sklearn.ensemble import GradientBoostingRegressor

    LEN = ["len_mean", "len_std", "len_max", "len_total"]
    nd = np.array([r["n_distract"] for r in rows], dtype=float)
    qid = np.array([r["qid"] for r in rows])
    Xg = np.array([[float(r[f]) for f in GEO_FEATS] for r in rows], dtype=float)
    Xl = np.array([[float(r[f]) for f in LEN] for r in rows], dtype=float)
    # residualize each geometry feature on the length features (OLS, in-fold would be ideal but
    # global residualization is conservative -- it can only REMOVE shared length variance).
    Xlc = np.hstack([Xl, np.ones((len(rows), 1))])
    beta, *_ = np.linalg.lstsq(Xlc, Xg, rcond=None)
    Xg_res = Xg - Xlc @ beta

    emit("\n=== [P1] LENGTH CONTROL (does geometry track rho beyond passage length?) ===")
    for label, X in (("length-only [GBM]", Xl),
                     ("geometry [GBM]", Xg),
                     ("geometry residualized-on-length [GBM]", Xg_res)):
        sp = []
        for rep in range(repeats):
            rng = np.random.default_rng(11000 + rep)
            uniq = np.array(sorted(set(qid.tolist()))); rng.shuffle(uniq)
            fold_of = {g: i % n_splits for i, g in enumerate(uniq)}
            fold = np.array([fold_of[g] for g in qid])
            pred = np.zeros(len(rows))
            for f in range(n_splits):
                tr, te = fold != f, fold == f
                reg = GradientBoostingRegressor(n_estimators=200, max_depth=2,
                                                learning_rate=0.05, subsample=0.8, random_state=0)
                reg.fit(X[tr], nd[tr]); pred[te] = reg.predict(X[te])
            sp.append(spearman(pred, nd))
        emit(f"  {label:<42} spearman(rho-hat, true)={np.mean(sp):+.3f}")
    emit("  READOUT: if geometry >> length-only AND survives residualization, rho-hat is a"
         " content/coherence signal, not a length artifact.")


def paired_ceiling_test(rows, seeds, n_splits, repeats, fh):
    """gpt-5.4/sonnet-5 ask: replace 'statistically indistinguishable' with a PAIRED difference.
    On each split, recovered(geometry+movement) - recovered(oracle movement+n_distract), same
    fold assignment for both arms; report mean paired diff + 95% interval + threshold sensitivity
    for the rho*-rule."""
    def emit(s):
        print(s); fh.write(s + "\n")

    X, cb, na, m, qid, rstar = arrays(rows, GEO_FEATS)
    moved = m > 1e-6
    best_fixed = max(cb.mean(), na.mean())
    oracle = float(np.mean(np.maximum(cb, na)))
    Xgm = arrays(rows, GEO_FEATS + ["movement"])[0]
    Xor = arrays(rows, ["movement", "n_distract"])[0]

    emit("\n=== [P1] PAIRED geometry+movement vs oracle-ceiling (same splits) ===")
    diffs, gm_recs, or_recs = [], [], []
    for rep in range(repeats):
        rng = np.random.default_rng(12000 + rep)
        oof_gm = grouped_oof(Xgm[moved], rstar[moved], qid[moved], gbm_factory, n_splits, rng)
        rng2 = np.random.default_rng(12000 + rep)  # identical fold assignment
        oof_or = grouped_oof(Xor[moved], rstar[moved], qid[moved], gbm_factory, n_splits, rng2)
        for oof, bucket in ((oof_gm, gm_recs), (oof_or, or_recs)):
            admit = np.zeros(len(rows), dtype=bool)
            admit[np.where(moved)[0]] = oof == 1
            _, _, _, rec = eval_gate(cb, na, m, rstar, admit, best_fixed, oracle)
            bucket.append(rec)
        diffs.append(gm_recs[-1] - or_recs[-1])
    d = np.array(diffs)
    emit(f"  geometry+movement recovered = {np.mean(gm_recs)*100:+.1f}%  |  "
         f"oracle-ceiling = {np.mean(or_recs)*100:+.1f}%")
    emit(f"  PAIRED diff (geo - oracle) = {np.mean(d)*100:+.1f}%  "
         f"95% [{np.percentile(d,2.5)*100:+.1f},{np.percentile(d,97.5)*100:+.1f}]"
         f"  -> {'includes 0 (not distinguishable)' if (np.percentile(d,2.5)<0<np.percentile(d,97.5)) else 'excludes 0'}")

    # rho*-rule threshold sensitivity
    from sklearn.ensemble import GradientBoostingRegressor
    Xg = arrays(rows, GEO_FEATS)[0]
    nd = np.array([r["n_distract"] for r in rows], dtype=float)
    emit("  rho*-rule threshold sensitivity (admit iff predicted n_distract < thr):")
    for thr in (1.5, 2.0, 2.5):
        recs = []
        for rep in range(repeats):
            rng = np.random.default_rng(13000 + rep)
            uniq = np.array(sorted(set(qid.tolist()))); rng.shuffle(uniq)
            fold_of = {g: i % n_splits for i, g in enumerate(uniq)}
            fold = np.array([fold_of[g] for g in qid]); pred = np.zeros(len(rows))
            for f in range(n_splits):
                tr, te = fold != f, fold == f
                reg = GradientBoostingRegressor(n_estimators=200, max_depth=2,
                                                learning_rate=0.05, subsample=0.8, random_state=0)
                reg.fit(Xg[tr], nd[tr]); pred[te] = reg.predict(Xg[te])
            admit = moved & (pred < thr)
            _, _, _, rec = eval_gate(cb, na, m, rstar, admit, best_fixed, oracle)
            recs.append(rec)
        r_ = np.array(recs)
        emit(f"    thr={thr:<4} recovered={np.nanmean(r_)*100:+6.1f}% "
             f"[{np.nanpercentile(r_,2.5)*100:+5.1f},{np.nanpercentile(r_,97.5)*100:+5.1f}]")


def rho_hat_regression(rows, seeds, n_splits, repeats, fh):
    """(1) predict n_distract from geometry alone (grouped OOF); corr with the true rate."""
    def emit(s):
        print(s); fh.write(s + "\n")
    from sklearn.ensemble import GradientBoostingRegressor

    Xg = np.array([[float(r[f]) for f in GEO_FEATS] for r in rows], dtype=float)
    nd = np.array([r["n_distract"] for r in rows], dtype=float)
    qid = np.array([r["qid"] for r in rows])

    emit("\n=== [P1](1) rho-hat = geometry -> n_distract  (grouped OOF, geometry only) ===")
    sp, pe = [], []
    preds_all = np.zeros(len(rows))
    for rep in range(repeats):
        rng = np.random.default_rng(7000 + rep)
        uniq = np.array(sorted(set(qid.tolist()))); rng.shuffle(uniq)
        fold_of = {g: i % n_splits for i, g in enumerate(uniq)}
        fold = np.array([fold_of[g] for g in qid])
        pred = np.zeros(len(rows))
        for f in range(n_splits):
            tr, te = fold != f, fold == f
            reg = GradientBoostingRegressor(n_estimators=200, max_depth=2,
                                            learning_rate=0.05, subsample=0.8, random_state=0)
            reg.fit(Xg[tr], nd[tr])
            pred[te] = reg.predict(Xg[te])
        preds_all += pred
        sp.append(spearman(pred, nd))
        pe.append(float(np.corrcoef(pred, nd)[0, 1]))
    preds_all /= repeats
    emit(f"  corr(rho-hat, true n_distract): spearman={np.mean(sp):+.3f}  pearson={np.mean(pe):+.3f}")
    # mean predicted n_distract per true rate (does geometry track the sweep monotonically?)
    emit(f"  {'true n_distract':>16} {'mean rho-hat':>14}  (monotone tracking?)")
    for k in sorted(set(nd.tolist())):
        sel = nd == k
        emit(f"  {int(k):>16} {preds_all[sel].mean():>14.3f}")
    return preds_all


def geometry_gate(name, rows, seeds, n_splits, repeats, fh,
                  feats=GEO_FEATS, extra_rows=None, extra_feats=None):
    """(2)+(3) supervised r* gate from geometry (grouped OOF), recovered headroom, plus the
    rho-hat<rho* rule.  extra_rows/extra_feats let us add reference arms (oracle n_distract,
    movement-only) on the same split for a like-for-like table."""
    def emit(s):
        print(s); fh.write(s + "\n")

    X, cb, na, m, qid, rstar = arrays(rows, feats)
    moved = m > 1e-6
    best_fixed = max(cb.mean(), na.mean())
    oracle = float(np.mean(np.maximum(cb, na)))
    emit(f"\n=== {name} ===")
    emit(f"  n={len(rows)}  moved={int(moved.sum())}  best-fixed={best_fixed:.3f}"
         f"  oracle={oracle:.3f}  headroom={oracle-best_fixed:+.3f}")

    # always-admit reference
    _, _, g_all, r_all = eval_gate(cb, na, m, rstar, moved.copy(), best_fixed, oracle)
    emit(f"  {'always-admit(moved)':<38} gate={g_all:.3f}  recovered={r_all*100:+6.1f}%")

    arms = {"geometry [logistic]": (feats, lr_factory),
            "geometry [grad-boost]": (feats, gbm_factory)}
    if extra_rows is None:
        # same-log reference arms
        arms["movement-only [grad-boost]"] = (["movement"], gbm_factory)
        arms["oracle movement+n_distract [GBM] (ceiling)"] = (["movement", "n_distract"], gbm_factory)
        arms["geometry+movement [grad-boost]"] = (feats + ["movement"], gbm_factory)

    for label, (fs, fac) in arms.items():
        Xa, *_ = arrays(rows, fs)
        recs, accs, gates = [], [], []
        for rep in range(repeats):
            rng = np.random.default_rng(8000 + rep)
            oof = grouped_oof(Xa[moved], rstar[moved], qid[moved], fac, n_splits, rng)
            admit = np.zeros(len(rows), dtype=bool)
            admit[np.where(moved)[0]] = oof == 1
            am, ap, gate, rec = eval_gate(cb, na, m, rstar, admit, best_fixed, oracle)
            recs.append(rec); accs.append(am); gates.append(gate)
        r_, a_, g_ = np.array(recs), np.array(accs), np.array(gates)
        emit(f"  {label:<38} acc(moved)={np.nanmean(a_):.3f}  gate={np.nanmean(g_):.3f}"
             f"  recovered={np.nanmean(r_)*100:+6.1f}% "
             f"[{np.nanpercentile(r_,2.5)*100:+5.1f},{np.nanpercentile(r_,97.5)*100:+5.1f}]")

    # (3) the rho*-rule: predict n_distract from geometry OOF, admit iff rho-hat < rho**4
    from sklearn.ensemble import GradientBoostingRegressor
    thr = RHO_STAR * 4
    recs = []
    for rep in range(repeats):
        rng = np.random.default_rng(9000 + rep)
        uniq = np.array(sorted(set(qid.tolist()))); rng.shuffle(uniq)
        fold_of = {g: i % n_splits for i, g in enumerate(uniq)}
        fold = np.array([fold_of[g] for g in qid])
        pred = np.zeros(len(rows))
        Xg = arrays(rows, GEO_FEATS)[0]
        nd = np.array([r["n_distract"] for r in rows], dtype=float)
        for f in range(n_splits):
            tr, te = fold != f, fold == f
            reg = GradientBoostingRegressor(n_estimators=200, max_depth=2,
                                            learning_rate=0.05, subsample=0.8, random_state=0)
            reg.fit(Xg[tr], nd[tr]); pred[te] = reg.predict(Xg[te])
        admit = moved & (pred < thr)
        _, _, gate, rec = eval_gate(cb, na, m, rstar, admit, best_fixed, oracle)
        recs.append(rec)
    r_ = np.array(recs)
    emit(f"  {'rho-rule: admit iff rho-hat<rho* (=n<'+format(thr,'.2f')+')':<38}"
         f" recovered={np.nanmean(r_)*100:+6.1f}% "
         f"[{np.nanpercentile(r_,2.5)*100:+5.1f},{np.nanpercentile(r_,97.5)*100:+5.1f}]")
    return best_fixed, oracle


def transfer(poison_rows, test_specs, seeds, fh):
    """(4) Train the geometry gate on the poison mixture; apply to natural benchmarks.
    Geometry is SHARED (computed identically on all pools), so -- unlike n_distract -- the
    poison-learned gate can actually be run on the natural regimes."""
    def emit(s):
        print(s); fh.write(s + "\n")

    Xtr, cbtr, natr, mtr, _, ytr = arrays(poison_rows, GEO_FEATS)
    moved_tr = mtr > 1e-6
    emit("\n=== [P1](4) TRANSFER: poison-trained GEOMETRY gate -> natural benchmarks ===")
    emit("  (n_distract cannot transfer; geometry can. Does it route MedQA=withhold /"
         " PubMedQA=admit?)")
    for label, fac in (("logistic", lr_factory), ("grad-boost", gbm_factory)):
        model = fac(); model.fit(Xtr[moved_tr], ytr[moved_tr])
        for name, rows in test_specs:
            X, cb, na, m, _, rstar = arrays(rows, GEO_FEATS)
            moved = m > 1e-6
            best_fixed = max(cb.mean(), na.mean())
            oracle = float(np.mean(np.maximum(cb, na)))
            pred = model.predict(X).astype(int)
            admit = moved & (pred == 1)
            am, ap, gate, rec = eval_gate(cb, na, m, rstar, admit, best_fixed, oracle)
            frac_admit = float(np.mean(pred[moved] == 1)) if moved.sum() else float("nan")
            emit(f"  [{label:<10}] {name.split()[0]:<9}"
                 f" admit-rate(moved)={frac_admit:.2f}  acc(moved)={am:.3f}"
                 f"  gate={gate:.3f}  recovered={rec*100:+6.1f}%")
    emit("  READOUT: a positive transfer (esp. LOW admit-rate on MedQA, HIGH on PubMedQA)"
         " would mean geometry recovers the regime WITHOUT the provenance label -> deployable"
         " rho-hat gate. A null keeps the paper's negative but on a fair, deployable estimator.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--tag", default="_4om", help="poison-log tag (_4om_lm for length-matched)")
    args = ap.parse_args()

    global TAG
    TAG = args.tag
    suffix = "" if args.tag == "_4om" else args.tag
    out = RESULTS_DIR.parent.parent / "ce_paper" / "reviews" / "round9" / f"rho_hat{suffix}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)

    poison = merge_poison(args.seeds)
    med = merge_natural("medqa", args.seeds)
    pub = merge_natural("pubmedqa", args.seeds)

    with open(out, "w") as fh:
        fh.write("[P1] NON-ORACLE rho-hat FROM RETRIEVAL GEOMETRY (gpt-4o-mini logs + cached"
                 " MiniLM geometry; grouped-by-qid OOF; NO new LLM calls)\n")
        fh.write(f"seeds={args.seeds}  {args.splits}-fold  {args.repeats} repeats\n")
        fh.write(f"geometry features: {GEO_FEATS}\n")
        print(f"merged: poison={len(poison)} med={len(med)} pub={len(pub)}")

        rho_hat_regression(poison, args.seeds, args.splits, args.repeats, fh)
        length_control(poison, args.seeds, args.splits, args.repeats, fh)
        geometry_gate("[P1](2)+(3) POISON mixture: geometry reliability gate",
                      poison, args.seeds, args.splits, args.repeats, fh)
        paired_ceiling_test(poison, args.seeds, args.splits, args.repeats, fh)
        specs = [(n, r) for n, r in [("MedQA (context-adverse)", med),
                                     ("PubMedQA (evidence-hungry)", pub)] if r]
        if specs:
            transfer(poison, specs, args.seeds, fh)

        def emit(s):
            print(s); fh.write(s + "\n")
        emit("\nInterpretation: (1) tells us whether coherence geometry even tracks the poison"
             " rate; (2)/(3) whether a deployable geometry gate recovers a fraction of the"
             " +16.2% oracle-provenance win on the mixture; (4) whether that gate transfers to"
             " the natural regimes n_distract could never reach. Together they decide whether"
             " the oracle poison result becomes a METHOD or stays a diagnosis.")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
