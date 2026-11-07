"""
evaluate.py - turn results/*.jsonl into the numbers for the report.

  python evaluate.py summary results/                     -> results/summary.csv + summary.md
  python evaluate.py compare results/A.jsonl results/B.jsonl   -> paired McNemar test
  python evaluate.py rq4 --en results/X__medmcqa_en__... --hi results/X__medmcqa_hi_tt__... \
                         --quality data/medmcqa_translation_quality.jsonl

Metrics
  accuracy (+95% Wilson CI), macro-F1 over option letters, accuracy per routed difficulty,
  mean API calls / tokens per question, Silent-Agreement rate (MDT questions), share of
  MDT failures that were silent (failure attribution) + chi-squared test, Catfish
  interventions and helpful (wrong->right) / harmful (right->wrong) flips.
"""
import argparse
import csv
import glob
import json
import math
import os
import re
from collections import defaultdict

from scipy.stats import binomtest, chi2_contingency, mannwhitneyu, pointbiserialr
from sklearn.metrics import f1_score


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


SHARD = re.compile(r"__shard\d+of\d+$")


def run_name(path):
    return SHARD.sub("", os.path.basename(path)[:-6])


def load_run(path):
    """Load a run; shards written with --shard (run__shard1of4.jsonl ...) are merged."""
    base = path[:-6] if path.endswith(".jsonl") else path
    files = ([base + ".jsonl"] if os.path.exists(base + ".jsonl") else []) + sorted(glob.glob(base + "__shard*of*.jsonl"))
    rows, seen = [], set()
    for f in files:
        for r in load(f):
            if r["id"] not in seen:
                seen.add(r["id"]); rows.append(r)
    return rows


def all_runs(folder):
    names = sorted({run_name(p) for p in glob.glob(os.path.join(folder, "*.jsonl"))})
    return {n: load_run(os.path.join(folder, n)) for n in names}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def summarise(rows):
    n = len(rows)
    k = sum(r["correct"] for r in rows)
    lo, hi = wilson(k, n)
    preds = [r["pred"] or "None" for r in rows]
    gold = [r["label"] for r in rows]
    s = dict(n=n, acc=100 * k / n, ci_lo=100 * lo, ci_hi=100 * hi,
             macro_f1=100 * f1_score(gold, preds, labels=sorted(set(gold)), average="macro", zero_division=0),
             unparsed=sum(r["pred"] is None for r in rows), errors=sum(bool(r.get("error")) for r in rows),
             calls=sum(r["calls"] for r in rows) / n,
             tokens=sum(r["prompt_tokens"] + r["completion_tokens"] for r in rows) / n)
    by = defaultdict(list)
    for r in rows:
        by[r["difficulty"]].append(r["correct"])
    for d in ("basic", "intermediate", "advanced"):
        s[f"n_{d}"] = len(by[d])
        s[f"acc_{d}"] = 100 * sum(by[d]) / len(by[d]) if by[d] else float("nan")
    mdt = [r for r in rows if r.get("silent") is not None]
    if mdt:
        sil = [r for r in mdt if r["silent"]]
        fails = [r for r in mdt if not r["correct"]]
        s["silent_rate"] = 100 * len(sil) / len(mdt)
        s["failure_attr"] = 100 * sum(r["silent"] for r in fails) / len(fails) if fails else float("nan")
        table = [[sum(1 for r in mdt if r["silent"] and r["correct"]), sum(1 for r in mdt if r["silent"] and not r["correct"])],
                 [sum(1 for r in mdt if not r["silent"] and r["correct"]), sum(1 for r in mdt if not r["silent"] and not r["correct"])]]
        try:
            chi2, pval, _, _ = chi2_contingency(table)
            s["chi2_p"] = pval
        except ValueError:
            s["chi2_p"] = float("nan")
    ev = [(r, e) for r in rows for e in r.get("catfish_events", [])]
    if ev:
        s["cf_join_rate"] = 100 * sum(e["joined"] for _, e in ev) / len(ev)
        s["cf_helpful"] = sum(e["draft"] != r["label"] and e["final"] == r["label"] for r, e in ev)
        s["cf_harmful"] = sum(e["draft"] == r["label"] and e["final"] != r["label"] for r, e in ev)
    return s


def cmd_summary(folder):
    out = []
    for name, rows in all_runs(folder).items():
        if not rows:
            continue
        s = summarise(rows)
        s["run"] = name
        out.append(s)
    keys = ["run", "n", "acc", "ci_lo", "ci_hi", "macro_f1", "acc_basic", "acc_intermediate", "acc_advanced",
            "n_basic", "n_intermediate", "n_advanced", "calls", "tokens", "silent_rate", "failure_attr",
            "chi2_p", "cf_join_rate", "cf_helpful", "cf_harmful", "unparsed", "errors"]
    with open(os.path.join(folder, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for s in out:
            w.writerow({k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items()})
    fmt = lambda v: "-" if v is None or (isinstance(v, float) and math.isnan(v)) else (f"{v:.1f}" if isinstance(v, float) else str(v))
    md = ["| run | n | acc [95% CI] | macro-F1 | calls/q | tokens/q | silent % | fail. attr. % | catfish +/- |",
          "|---|---|---|---|---|---|---|---|---|"]
    for s in out:
        md.append(f"| {s['run']} | {s['n']} | {s['acc']:.1f} [{s['ci_lo']:.1f}, {s['ci_hi']:.1f}] | {s['macro_f1']:.1f} | "
                  f"{s['calls']:.1f} | {s['tokens']:.0f} | {fmt(s.get('silent_rate'))} | {fmt(s.get('failure_attr'))} | "
                  f"{fmt(s.get('cf_helpful'))}/{fmt(s.get('cf_harmful'))} |")
    open(os.path.join(folder, "summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


def mcnemar(A, B):
    """A, B: dict id -> correct. Returns (n, accA, accB, p)."""
    ids = sorted(set(A) & set(B))
    if not ids:
        return 0, float("nan"), float("nan"), float("nan")
    b01 = sum(1 for i in ids if not A[i] and B[i])
    b10 = sum(1 for i in ids if A[i] and not B[i])
    p = binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10 else 1.0
    return len(ids), 100 * sum(A[i] for i in ids) / len(ids), 100 * sum(B[i] for i in ids) / len(ids), p


def cmd_compare(a, b):
    A = {r["id"]: r["correct"] for r in load_run(a)}
    B = {r["id"]: r["correct"] for r in load_run(b)}
    ids = sorted(set(A) & set(B))
    b01 = sum(1 for i in ids if not A[i] and B[i])
    b10 = sum(1 for i in ids if A[i] and not B[i])
    p = binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10 else 1.0
    accA = 100 * sum(A[i] for i in ids) / len(ids)
    accB = 100 * sum(B[i] for i in ids) / len(ids)
    print(f"paired n={len(ids)}  A={accA:.1f}%  B={accB:.1f}%  delta={accB - accA:+.1f} pts")
    print(f"only-B-correct={b01}  only-A-correct={b10}  exact McNemar p={p:.4f}")


def cmd_rq4(en, hi, quality):
    E = {r["id"]: r["correct"] for r in load_run(en)}
    H = {r["id"]: r["correct"] for r in load_run(hi)}
    Q = {q["id"]: q["chrf_all"] for q in load(quality)}
    ids = sorted(set(E) & set(H) & set(Q))
    chrf = [Q[i] for i in ids]
    r, p = pointbiserialr([int(H[i]) for i in ids], chrf)
    print(f"n={len(ids)}  point-biserial r(chrF++, correct-in-Hindi) = {r:.3f} (p={p:.4f})")
    lost = [Q[i] for i in ids if E[i] and not H[i]]       # translation-induced errors
    kept = [Q[i] for i in ids if E[i] and H[i]]
    if lost and kept:
        u = mannwhitneyu(lost, kept)
        print(f"English-correct items: lost in Hindi n={len(lost)} (median chrF {sorted(lost)[len(lost)//2]:.1f}) vs "
              f"kept n={len(kept)} (median {sorted(kept)[len(kept)//2]:.1f}); Mann-Whitney p={u.pvalue:.4f}")
    qs = sorted(chrf)
    cuts = [qs[int(len(qs) * f)] for f in (0.25, 0.5, 0.75)]
    for lo, hi_, name in [(-1, cuts[0], "Q1 (worst)"), (cuts[0], cuts[1], "Q2"), (cuts[1], cuts[2], "Q3"), (cuts[2], 101, "Q4 (best)")]:
        sel = [i for i in ids if lo < Q[i] <= hi_]
        if sel:
            print(f"  chrF {name:10s}: n={len(sel):3d}  acc EN={100*sum(E[i] for i in sel)/len(sel):.1f}  "
                  f"acc HI={100*sum(H[i] for i in sel)/len(sel):.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s1 = sub.add_parser("summary"); s1.add_argument("folder")
    s2 = sub.add_parser("compare"); s2.add_argument("a"); s2.add_argument("b")
    s3 = sub.add_parser("rq4"); s3.add_argument("--en", required=True); s3.add_argument("--hi", required=True)
    s3.add_argument("--quality", required=True)
    a = ap.parse_args()
    if a.cmd == "summary":
        cmd_summary(a.folder)
    elif a.cmd == "compare":
        cmd_compare(a.a, a.b)
    else:
        cmd_rq4(a.en, a.hi, a.quality)
