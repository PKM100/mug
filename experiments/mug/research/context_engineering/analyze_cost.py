"""End-to-end cost accounting (reviewer request).

The paper's headline efficiency numbers describe RETAINED final-answer context. A
reviewer asked for true end-to-end accounting. Every gate runs multiple probes, so the
total INPUT tokens processed per question can exceed naive retrieval even when the gate
keeps little or no context.

Using the instrumented runs (tag _cost_s1) that log `in_tokens` (total prompt tokens
across ALL calls the gate makes for a question) and `calls`:

  - fixed closed_book : 1 call, Q-only prompt
  - fixed naive_all   : 1 call, Q + full pool
  - gate (flip/grounded): 2 probes (cb + full-pool) + evaluator/groundedness on trigger

We report mean end-to-end input tokens/question, retained context tokens, and calls
(the clean latency proxy, since calls are sequential).

Run: .venv/bin/python3 -m research.context_engineering.analyze_cost
"""
from __future__ import annotations

import json
from pathlib import Path

RESULTS_DIR = Path(__file__).parent / "results"
DATASETS = ["medqa", "pubmedqa"]
GATES = [("flip", "_flip"), ("grounded", "_grounded")]


def load(ds, suf, tag="_cost_s1"):
    p = RESULTS_DIR / f"adaptive_{ds}{suf}{tag}.jsonl"
    return [json.loads(l) for l in open(p)] if p.exists() else []


def mean(rows, cond, key):
    rs = [r for r in rows if r["condition"] == cond and r.get(key) is not None]
    return (sum(r[key] for r in rs) / len(rs)) if rs else None


def main():
    for ds in DATASETS:
        print("=" * 88)
        print(f"END-TO-END COST — {ds} (gpt-4o-mini, seed 1, n=50)")
        print("=" * 88)
        print(f"  {'gate/cond':22s} {'calls':>6s} {'in_tok(e2e)':>12s} {'retained_ctx':>13s} {'acc':>6s}")
        print("-" * 88)
        printed_fixed = False
        for gate, suf in GATES:
            rows = load(ds, suf)
            if not rows:
                print(f"  {gate:22s} (no data)"); continue
            if not printed_fixed:
                for cond in ["closed_book", "naive_all"]:
                    calls = mean(rows, cond, "calls")
                    intok = mean(rows, cond, "in_tokens")
                    ctx = mean(rows, cond, "tokens")
                    acc = mean(rows, cond, "correct")
                    f = lambda x, nd=0: "  -  " if x is None else f"{x:.{nd}f}"
                    print(f"  {('fixed '+cond):22s} {f(calls,2):>6s} {f(intok):>12s} "
                          f"{f(ctx):>13s} {f(acc,3):>6s}")
                printed_fixed = True
            calls = mean(rows, "adaptive", "calls")
            intok = mean(rows, "adaptive", "in_tokens")
            ctx = mean(rows, "adaptive", "tokens")
            acc = mean(rows, "adaptive", "correct")
            na_in = mean(rows, "naive_all", "in_tokens")
            ratio = (intok / na_in) if (intok and na_in) else None
            f = lambda x, nd=0: "  -  " if x is None else f"{x:.{nd}f}"
            extra = f"  (e2e input = {ratio:.2f}x naive)" if ratio else ""
            print(f"  {('gate '+gate):22s} {f(calls,2):>6s} {f(intok):>12s} "
                  f"{f(ctx):>13s} {f(acc,3):>6s}{extra}")
        print()


if __name__ == "__main__":
    main()
