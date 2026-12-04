"""Analyze the poison-rate sweep: r(movement, delta) as a function of rho, the
zero-crossing rho* (per-model "distractor tolerance"), and the sign-crossing figure.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

RESULTS_DIR = Path(__file__).parent / "results"
RHOS = [0.0, 0.25, 0.5, 0.75, 1.0]


def _pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return float("nan")
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0 or syy == 0:
        return float("nan")
    return sxy / math.sqrt(sxx * syy)


def load(tag: str, seeds: list[int]) -> list[dict]:
    rows = []
    for s in seeds:
        p = RESULTS_DIR / f"poison_pubmedqa{tag}_s{s}.jsonl"
        if not p.exists():
            print(f"  [warn] missing {p.name}")
            continue
        for line in open(p):
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def zero_crossing(rhos, rs):
    """Linear-interpolated rho where r(rho) crosses 0 (first sign change)."""
    for i in range(len(rhos) - 1):
        a, b = rs[i], rs[i + 1]
        if a == 0:
            return rhos[i]
        if (a > 0) != (b > 0) and not (math.isnan(a) or math.isnan(b)):
            return rhos[i] + (rhos[i + 1] - rhos[i]) * (a / (a - b))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_4om")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    rows = load(args.tag, args.seeds)
    print(f"loaded {len(rows)} rows (seeds {args.seeds})\n")

    per_rho = {r: [] for r in RHOS}
    for row in rows:
        per_rho[row["rho"]].append(row)

    rs, movs, bens = [], [], []
    print(f"{'rho':>5} {'n':>5} {'r(m,delta)':>11} {'mean_mov':>9} {'closed':>7} {'ctx':>7} {'benefit':>8}")
    for rho in RHOS:
        rr = per_rho[rho]
        n = len(rr)
        m = [x["movement"] for x in rr]
        d = [x["delta"] for x in rr]
        cb = sum(x["cb_correct"] for x in rr) / n
        na = sum(x["na_correct"] for x in rr) / n
        r = _pearson(m, d)
        rs.append(r)
        movs.append(sum(m) / n)
        bens.append(na - cb)
        print(f"{rho:>5.2f} {n:>5} {r:>11.3f} {sum(m)/n:>9.3f} {cb:>7.3f} {na:>7.3f} {na-cb:>+8.3f}")

    star = zero_crossing(RHOS, rs)
    print(f"\nzero-crossing rho* (r=0): {star if star is not None else 'none in range'}")
    print("=> movement predicts BENEFIT below rho*, HARM above it.")

    out = RESULTS_DIR.parent.parent / "ce_paper" / "reviews" / "round4" / "poison_sweep.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        f.write("POISON-RATE SWEEP (PubMedQA, gpt-4o-mini, pool K=4)\n")
        f.write(f"seeds {args.seeds}, {len(rows)} rows\n\n")
        f.write(f"{'rho':>5} {'n':>5} {'r(m,delta)':>11} {'mean_mov':>9} {'closed':>7} {'ctx':>7} {'benefit':>8}\n")
        for i, rho in enumerate(RHOS):
            rr = per_rho[rho]
            n = len(rr)
            cb = sum(x["cb_correct"] for x in rr) / n
            na = sum(x["na_correct"] for x in rr) / n
            f.write(f"{rho:>5.2f} {n:>5} {rs[i]:>11.3f} {movs[i]:>9.3f} {cb:>7.3f} {na:>7.3f} {bens[i]:>+8.3f}\n")
        f.write(f"\nzero-crossing rho* = {star}\n")
    print(f"\nwrote {out}")

    if args.plot:
        from research.context_engineering.plotstyle import PALETTE, apply_style, save
        apply_style()
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        ax.axhline(0, color=PALETTE["grey"], lw=0.9, ls=(0, (5, 3)))
        ax.plot(RHOS, rs, marker="o", ms=6, color=PALETTE["red"], lw=2,
                label=r"$r(m,\Delta)$", zorder=3)
        if star is not None:
            ax.axvline(star, color=PALETTE["blue"], lw=1.0, ls=":")
            ax.annotate(rf"$\rho^*\approx{star:.2f}$", (star, 0),
                        textcoords="offset points", xytext=(7, 9), fontsize=10,
                        color=PALETTE["blue"])
        ax.set_xlabel(r"poison rate $\rho$ (distractor fraction of pool)")
        ax.set_ylabel(r"$r(\mathrm{movement},\ \Delta\mathrm{correct})$")
        ax.legend(loc="upper right")
        fig.tight_layout()
        png = RESULTS_DIR / "poison_sign_crossing.png"
        save(fig, png)
        print(f"wrote {png}")


if __name__ == "__main__":
    main()
