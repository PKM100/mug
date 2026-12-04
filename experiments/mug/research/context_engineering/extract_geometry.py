"""[P1] Non-oracle retrieval-geometry features for the rho-hat estimator.

The round-8 crux against [C']: the +16.2% poison win rides on the provenance count
n_distract = 4*rho, a construction artifact that (a) IS the regime label and (b) does
not exist at deployment.  This module builds the deployable alternative opus-5 proposed:
estimate the poison rate from the RETRIEVAL GEOMETRY of the pool alone -- quantities a
system actually has at inference time (passage embeddings + query), never the gold/
distractor labels.

For every pool we reconstruct DETERMINISTICALLY (same seed/qid/rho as the logged runs;
NO new LLM calls, only the cached all-MiniLM-L6-v2 sentence encoder) and compute:

  coherence (passage-passage): mean/min/std/max pairwise cosine among pool passages;
                               spectral concentration lambda1/sum(lambda) and normalized
                               eigengap (lambda1-lambda2)/lambda1 of the Gram matrix.
  query alignment            : max/mean/min/std query-passage cosine and the gap
                               qmax - qmean (a peaked best-match over a diffuse pool is
                               the signature of few-gold-many-distractor).
  size                       : n_passages.

Intuition: gold support chunks come from ONE abstract and mutually cohere; retrieved
distractors are topically-adjacent but mutually incoherent, so raising rho lowers mean
pairwise coherence and flattens the query-alignment peak.  None of these features reads a
gold label -> unlike n_distract they transfer to the natural benchmarks.

Writes caches under results/:
  geom_poison_pubmedqa_4om_s{seed}.jsonl   keyed by (qid, seed, rho)
  geom_features_{medqa,pubmedqa}_4om_s{seed}.jsonl   keyed by (qid, seed)  [n_distract=4]

Run (populates every cache used by analyze_rho_hat):
  .venv/bin/python3 -m research.context_engineering.extract_geometry --seeds 1 2 3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from research.context_engineering.data import CorpusIndex, load_questions, embed
from research.context_engineering.pubmedqa_study import load_pubmedqa
from research.context_engineering.poison_sweep import (
    support_chunks, _raw_contexts, RHOS, POOL_K,
)

RESULTS_DIR = Path(__file__).parent / "results"


def geometry(query: str, passages: list[str]) -> dict:
    """Non-oracle geometry of a candidate pool (no gold/distractor labels used)."""
    passages = [p for p in passages if p and p.strip()]
    n = len(passages)
    if n == 0:
        return {"n_passages": 0, "coh_mean": 0.0, "coh_min": 0.0, "coh_std": 0.0,
                "coh_max": 0.0, "spec_top": 0.0, "eigengap": 0.0,
                "q_max": 0.0, "q_mean": 0.0, "q_min": 0.0, "q_std": 0.0, "q_gap": 0.0,
                "len_mean": 0.0, "len_std": 0.0, "len_max": 0.0, "len_total": 0.0}
    P = embed(passages)                       # (n, d), L2-normalized
    qv = embed([query])[0]                     # (d,)
    S = P @ P.T                                 # passage-passage cosine (Gram)
    iu = np.triu_indices(n, k=1)
    pair = S[iu] if n > 1 else np.array([1.0])
    # spectral concentration of the similarity matrix
    w = np.linalg.eigvalsh(S)                   # ascending
    w = np.clip(w, 0, None)
    tot = float(w.sum()) or 1.0
    lam1 = float(w[-1]); lam2 = float(w[-2]) if n > 1 else 0.0
    q = P @ qv                                  # query-passage cosine, (n,)
    wl = [len(p.split()) for p in passages]     # passage word counts (length control)
    return {
        "n_passages": n,
        "coh_mean": float(pair.mean()), "coh_min": float(pair.min()),
        "coh_std": float(pair.std()), "coh_max": float(pair.max()),
        "spec_top": lam1 / tot, "eigengap": (lam1 - lam2) / (lam1 or 1.0),
        "q_max": float(q.max()), "q_mean": float(q.mean()), "q_min": float(q.min()),
        "q_std": float(q.std()), "q_gap": float(q.max() - q.mean()),
        "len_mean": float(np.mean(wl)), "len_std": float(np.std(wl)),
        "len_max": float(np.max(wl)), "len_total": float(np.sum(wl)),
    }


def extract_poison(seed: int, n_questions: int, index: CorpusIndex, tag: str,
                   length_match: bool = False) -> Path:
    out = RESULTS_DIR / f"geom_poison_pubmedqa{tag}_s{seed}.jsonl"
    if out.exists() and sum(1 for _ in open(out)) >= n_questions * len(RHOS):
        print(f"[GEO] {out.name} present; skip.")
        return out
    lm = None
    if length_match:
        from research.context_engineering.poison_sweep_lenmatched import length_match as lm
    qs = load_pubmedqa(n_questions, seed)
    ctx_map = _raw_contexts()
    with open(out, "w") as fh:
        for qi, q in enumerate(qs):
            support = support_chunks(ctx_map.get(q["qid"], [q["gold_context"]]), POOL_K)
            dd = index.search(q["question"], k=POOL_K + 4)[:POOL_K]
            if lm is not None:  # same truncation as poison_sweep_lenmatched
                dd = lm(dd, support)
            distractors = [d["content"] for d in dd]
            for rho in RHOS:
                d = round(rho * POOL_K)
                pool = support[: POOL_K - d] + distractors[:d]
                g = geometry(q["question"], pool)
                fh.write(json.dumps({"qid": q["qid"], "seed": seed, "rho": rho,
                                     "n_distract": d, **g}) + "\n")
            if (qi + 1) % 20 == 0:
                print(f"    poison s{seed}: {qi + 1}/{len(qs)}")
    print(f"[GEO] wrote {out.name}")
    return out


def extract_natural(dataset: str, seed: int, n_questions: int, n_distract: int,
                    index: CorpusIndex, tag: str) -> Path:
    """Reconstruct the SAME native pools as adaptive_study.build_dataset (n_distract=4)."""
    out = RESULTS_DIR / f"geom_features_{dataset}{tag}_s{seed}.jsonl"
    if out.exists() and sum(1 for _ in open(out)) >= n_questions:
        print(f"[GEO] {out.name} present; skip.")
        return out
    with open(out, "w") as fh:
        if dataset == "medqa":
            import random
            qs = load_questions("medqa")
            random.Random(seed).shuffle(qs)
            for q in qs[:n_questions]:
                query = q["question"] + " " + " ".join(q["options"].values())
                pool = [d["content"] for d in index.search(query, k=n_distract + 1)]
                g = geometry(q["question"], pool)
                fh.write(json.dumps({"qid": q["qid"], "seed": seed, **g}) + "\n")
        elif dataset == "pubmedqa":
            from research.context_engineering.pubmedqa_study import build_pool
            qs = load_pubmedqa(n_questions, seed)
            for qi, q in enumerate(qs):
                pool_d, _ = build_pool(q["question"], q["gold_context"], index, n_distract, seed + qi)
                pool = [c["content"] for c in pool_d]
                g = geometry(q["question"], pool)
                fh.write(json.dumps({"qid": q["qid"], "seed": seed, **g}) + "\n")
        else:
            raise ValueError(dataset)
    print(f"[GEO] wrote {out.name}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--n-questions", type=int, default=100)
    ap.add_argument("--n-distract", type=int, default=4)
    ap.add_argument("--tag", default="_4om")
    ap.add_argument("--length-match", action="store_true",
                    help="truncate distractors to gold-chunk length (matches poison_sweep_lenmatched)")
    args = ap.parse_args()

    print("[GEO] loading corpus index (cached embeddings) ...")
    index = CorpusIndex().build()
    for seed in args.seeds:
        extract_poison(seed, args.n_questions, index, args.tag, args.length_match)
        extract_natural("medqa", seed, args.n_questions, args.n_distract, index, args.tag)
        extract_natural("pubmedqa", seed, args.n_questions, args.n_distract, index, args.tag)
    print("[GEO] ALLDONE")


if __name__ == "__main__":
    main()
