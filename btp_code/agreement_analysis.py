"""
agreement_analysis.py - ZERO-COST post-hoc analysis of the existing Hindi zero-shot runs (added 2026-11-16).
No API calls. Reads results/*.jsonl and data/medmcqa_translation_quality.jsonl only.

POST-HOC / EXPLORATORY: these 150 questions were already inspected in the main analysis, so nothing here
is a tuned method or a confirmatory result. No rule has a parameter fitted to correctness:

  A  Agreement as a confidence signal ("selective answering"): answer only when the Hindi reading and the
     back-translated English reading give the same letter; otherwise flag the question for a human.
  B  Translation-quality gate: when the two readings disagree, trust the English reading if the item's
     round-trip chrF++ is >= the mean over all 150 items (a label-free threshold), else the Hindi reading.
  C  Cross-model vote: majority of the 4 readings (Haiku Hindi, Haiku English, Sarvam Hindi, Sarvam English);
     unparsed answers do not vote; ties go to the Haiku Hindi reading.

  python agreement_analysis.py            (prints; save with  > results_posthoc/agreement_analysis.txt)
"""
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import load_run, mcnemar, wilson  # noqa: E402
from scipy.stats import fisher_exact  # noqa: E402

R = "results"
BB = {"Haiku": "claude-haiku-5-5", "Sarvam": "sarvam-105b"}


def run(bb, d):
    return {r["id"]: r for r in load_run(f"{R}/{bb}__medmcqa_hi_{d}__zeroshot-light__cf-none__s0")}


def pct(k, n):
    if n == 0:
        return "n=0"
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / n:.1f}% [95% CI {100 * lo:.1f}-{100 * hi:.1f}]"


Q = {json.loads(l)["id"]: json.loads(l)["chrf_all"] for l in open("data/medmcqa_translation_quality.jsonl")}
thr = sum(Q.values()) / len(Q)
runs = {name: (run(bb, "native"), run(bb, "tt")) for name, bb in BB.items()}
ids = sorted(set.intersection(*[set(h) & set(e) for h, e in runs.values()]))
gold = {i: runs["Haiku"][0][i]["label"] for i in ids}
print(f"POST-HOC analysis, no API calls. n={len(ids)} questions; label-free chrF++ threshold = mean = {thr:.1f}\n")

for name, (H, E) in runs.items():
    n = len(ids)
    agree = [i for i in ids if H[i]["pred"] is not None and H[i]["pred"] == E[i]["pred"]]
    dis = [i for i in ids if i not in set(agree)]
    k_hi = sum(H[i]["correct"] for i in ids)
    k_en = sum(E[i]["correct"] for i in ids)
    print(f"== {name}")
    print(f"  Hindi zero-shot (all)          {pct(k_hi, n)}")
    print(f"  English tt zero-shot (all)     {pct(k_en, n)}")
    # A
    k_ag = sum(H[i]["correct"] for i in agree)
    print(f"  A  readings agree on           {len(agree)}/{n} = {100 * len(agree) / n:.1f}% of questions")
    print(f"     accuracy when they agree    {pct(k_ag, len(agree))}")
    print(f"     Hindi reading when they disagree   {pct(sum(H[i]['correct'] for i in dis), len(dis))}")
    print(f"     English reading when they disagree {pct(sum(E[i]['correct'] for i in dis), len(dis))}")
    t = [[k_ag, len(agree) - k_ag],
         [sum(H[i]["correct"] for i in dis), len(dis) - sum(H[i]["correct"] for i in dis)]]
    print(f"     Hindi-reading accuracy, agree vs disagree: Fisher exact p={fisher_exact(t)[1]:.2g}")
    # B
    B = {i: (H[i]["correct"] if i in set(agree) else
             (E[i]["correct"] if Q[i] >= thr else H[i]["correct"])) for i in ids}
    n_en = sum(1 for i in dis if Q[i] >= thr)
    print(f"  B  quality gate (English used on {n_en}/{len(dis)} disagreements)   {pct(sum(B.values()), n)}")
    for lab, X in [("Hindi", H), ("English", E)]:
        m = mcnemar(B, {i: X[i]["correct"] for i in ids})
        print(f"     vs {lab} zero-shot: {m[1]:.1f}% vs {m[2]:.1f}%  exact McNemar p={m[3]:.4f}")
    print()

# C
votes_order = [("Haiku", 0), ("Haiku", 1), ("Sarvam", 0), ("Sarvam", 1)]
C = {}
for i in ids:
    preds = [runs[b][k][i]["pred"] for b, k in votes_order]
    c = Counter(p for p in preds if p)
    top = max(c.values())
    winners = [p for p in c if c[p] == top]
    pick = preds[0] if (len(winners) > 1 and preds[0] in winners) else winners[0] if len(winners) == 1 else \
        next(p for p in preds if p in winners)
    C[i] = pick == gold[i]
print(f"== C  cross-model 4-reading vote   {pct(sum(C.values()), len(ids))}")
for name in BB:
    for lab, k in [("Hindi", 0), ("English", 1)]:
        m = mcnemar(C, {i: runs[name][k][i]["correct"] for i in ids})
        print(f"     vs {name} {lab}: {m[1]:.1f}% vs {m[2]:.1f}%  exact McNemar p={m[3]:.4f}")
