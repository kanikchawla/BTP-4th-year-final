"""
bilingual_eval.py - score bilingual.py runs (added 2026-11-16). Every number comes from the jsonl files.

  python bilingual_eval.py <folder> [--backbone claude-haiku-5-5] [--data medmcqa_fresh_hi_bi]

For each consensus run: accuracy of consensus vs the two single-language zero-shot calls made inside
the same run (same questions), agreement statistics, tie-breaker accuracy on disagreements, cost,
and exact McNemar tests. If a selfcons3 run exists for the same data, it is compared too.
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import load_run, mcnemar, run_name, wilson  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("folder")
args = ap.parse_args()

runs = sorted({run_name(p) for p in glob.glob(os.path.join(args.folder, "*.jsonl"))})


def pct(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / n:.1f}% [95% CI {100 * lo:.1f}-{100 * hi:.1f}]"


def test(name_a, A, name_b, B):
    n, acc_a, acc_b, pval = mcnemar(A, B)
    print(f"    {name_a} vs {name_b}: n={n}  {acc_a:.1f}% vs {acc_b:.1f}%  exact McNemar p={pval:.4f}")


for rn in runs:
    rows = load_run(os.path.join(args.folder, rn))
    rows = [r for r in rows if not r.get("api_errors")]
    n = len(rows)
    mode = rows[0]["mode"]
    calls = sum(r["calls"] for r in rows) / n
    tok = sum(r["prompt_tokens"] + r["completion_tokens"] for r in rows) / n
    print(f"\n== {rn}   ({calls:.2f} calls, {tok:.0f} tokens per question; errors={sum(bool(r['error']) for r in rows)})")
    C = {r["id"]: r["correct"] for r in rows}
    print(f"  final answer       {pct(sum(C.values()), n)}")
    if mode.startswith("consensus"):
        H = {r["id"]: r["correct_hi"] for r in rows}
        E = {r["id"]: r["correct_en"] for r in rows}
        print(f"  Hindi zero-shot    {pct(sum(H.values()), n)}")
        print(f"  English (tt) zs    {pct(sum(E.values()), n)}")
        ag = [r for r in rows if r["agree"]]
        dis = [r for r in rows if not r["agree"]]
        print(f"  agree: {len(ag)} ({sum(r['correct'] for r in ag)} right)   disagree: {len(dis)}")
        if dis:
            print(f"  on disagreements: tie-breaker right {sum(r['correct'] for r in dis)}, "
                  f"Hindi call right {sum(r['correct_hi'] for r in dis)}, "
                  f"English call right {sum(r['correct_en'] for r in dis)}, "
                  f"ceiling (either right) {sum(r['correct_hi'] or r['correct_en'] for r in dis)}")
        print(f"  unparsed: Hindi {sum(r['pred_hi'] is None for r in rows)}, English {sum(r['pred_en'] is None for r in rows)}, final {sum(r['pred'] is None for r in rows)}")
        test("consensus", C, "Hindi-zs", H)
        test("consensus", C, "English-zs", E)
        sc = [x for x in runs if x != rn and x.split("__")[:2] == rn.split("__")[:2] and "__selfcons3__" in x]
        for x in sc:
            S = {r["id"]: r["correct"] for r in load_run(os.path.join(args.folder, x)) if not r.get("api_errors")}
            test("consensus", C, "selfcons3", S)
    elif mode == "selfcons3":
        F = {r["id"]: r["correct_first"] for r in rows}
        print(f"  first sample only  {pct(sum(F.values()), n)}")
        test("selfcons3", C, "first-sample", F)
