"""
make_tables.py - build every results table and plot for the report from results/*.jsonl

  python make_tables.py results/ --out report_tables/

Produces report_tables/tables.tex (paste into Overleaf), tables.md, acc_vs_cost.pdf/png.

Run-name convention (written by run_experiment.py):
  <backbone>__<data>__<mode>__cf-<catfish>__s<seed>
Systems compared on the SAME questions:
  Zero-shot        mode=zeroshot                     (single call)
  MDAgents         mode=adaptive[-light], cf-none    (existing method, re-run on our backbone)
  Ours             mode=adaptive[-light], cf-both    (+ translate-test input for Hindi)

Safety: runs made with the offline 'mock' backbone are refused unless --demo is given,
and demo output is stamped DEMO / NOT REAL RESULTS on every table and the plot.
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import all_runs, mcnemar, summarise  # noqa: E402

# --------------------------------------------------------------------------
# Published numbers (copied from the papers; different question sets!)
# --------------------------------------------------------------------------
PUBLISHED = [
    # method, backbone, dataset, eval set, accuracy, source
    ("Zero-shot", "GPT-4", "MedQA", "50 Q x 3 seeds", "75.0", "MDAgents, NeurIPS'24, Tab. 2"),
    ("CoT-SC", "GPT-4", "MedQA", "50 Q x 3 seeds", "83.9", "MDAgents, NeurIPS'24, Tab. 2"),
    ("MedAgents", "GPT-4", "MedQA", "50 Q x 3 seeds", "79.1", "MDAgents, NeurIPS'24, Tab. 2"),
    ("ReConcile", "GPT-4", "MedQA", "50 Q x 3 seeds", "81.3", "MDAgents, NeurIPS'24, Tab. 2"),
    ("MDAgents", "GPT-4", "MedQA", "50 Q x 3 seeds", "88.7", "MDAgents, NeurIPS'24, Tab. 2"),
    ("MDAgents", "Gemma-3-4B", "MedQA", "full test", "39.6", "TeamMedAgents, arXiv'26, Tab. 1"),
    ("MedAgents", "Gemma-3-4B", "MedQA", "full test", "46.8", "TeamMedAgents, arXiv'26, Tab. 1"),
    ("TeamMedAgents", "Gemma-3-4B", "MedQA", "full test", "45.5", "TeamMedAgents, arXiv'26, Tab. 1"),
    ("MDAgents", "Gemma-3-4B", "MedMCQA", "1,000 Q", "38.5", "TeamMedAgents, arXiv'26, Tab. 1"),
    ("MedAgents", "Gemma-3-4B", "MedMCQA", "1,000 Q", "50.8", "TeamMedAgents, arXiv'26, Tab. 1"),
    ("TeamMedAgents", "Gemma-3-4B", "MedMCQA", "1,000 Q", "53.3", "TeamMedAgents, arXiv'26, Tab. 1"),
    ("MDAgents", "GPT-4o", "MedMCQA", "1,000 Q", "80.8", "TeamMedAgents, arXiv'26, Tab. 1"),
    ("TeamMedAgents", "GPT-4o", "MedMCQA", "1,000 Q", "85.4", "TeamMedAgents, arXiv'26, Tab. 1"),
    ("MDAgents", "GPT-4o", "MedQA (hard)", "MedAgentsBench hard", "36.0", "Catfish, arXiv'25, Tab. 3"),
    ("Catfish Agent", "GPT-4o", "MedQA (hard)", "MedAgentsBench hard", "50.0", "Catfish, arXiv'25, Tab. 3"),
]

PRETTY_BB = {"sarvam-30b": "Sarvam-30B", "sarvam-105b": "Sarvam-105B", "krutrim-2": "Krutrim-2-12B",
             "mistral-nemo-12b": "Mistral-NeMo-12B", "nemotron-3-ultra": "Nemotron-3-Ultra", "claude-haiku-5-5": "Claude-Haiku-5.5", "gpt-4o-mini": "GPT-4o-mini", "gpt-4o": "GPT-4o", "mock": "MOCK"}
PRETTY_DATA = {"medqa_en": "MedQA (En)", "medmcqa_en": "MedMCQA (En)",
               "medmcqa_hi_native": "MedMCQA (Hi, native)", "medmcqa_hi_tt": "MedMCQA (Hi, translate-test)"}


def parse(name):
    p = name.split("__")
    if len(p) < 5:
        return None
    return dict(backbone=p[0], data=p[1], mode=p[2], catfish=p[3].replace("cf-", ""), seed=p[4])


def fmt(x, d=1):
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def pfmt(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "--"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out", default="report_tables")
    ap.add_argument("--seed", default="s0")
    ap.add_argument("--demo", action="store_true", help="allow mock runs (output stamped NOT REAL RESULTS)")
    a = ap.parse_args()

    runs = {}
    for name, rows in all_runs(a.folder).items():
        meta = parse(name)
        if meta and rows and meta["seed"] == a.seed:
            runs[(meta["backbone"], meta["data"], meta["mode"], meta["catfish"])] = rows
    if not runs:
        sys.exit("no runs found")
    if any(k[0] == "mock" for k in runs) and not a.demo:
        sys.exit("Refusing: results contain the offline 'mock' backbone, which produces random answers. "
                 "Use --demo only to preview the table layout.")
    stamp = " DEMO LAYOUT FROM MOCK MODEL - NOT REAL RESULTS." if a.demo else ""
    os.makedirs(a.out, exist_ok=True)
    tex, md = [], []

    def get(bb, data, mode, cf):
        for m in (mode + "-light", mode):
            if (bb, data, m, cf) in runs:
                return runs[(bb, data, m, cf)]
        return None

    def acc(rows):
        return summarise(rows) if rows else None

    def corr(rows):
        return {r["id"]: r["correct"] for r in rows} if rows else {}

    backbones = sorted({k[0] for k in runs}, key=lambda b: list(PRETTY_BB).index(b) if b in PRETTY_BB else 99)

    # ---------------- Table 1: main comparison on the same questions ----------------
    datasets = [d for d in PRETTY_DATA if any(k[1] == d for k in runs)]
    md += [f"### Table 1. Accuracy (%) on identical questions: Zero-shot vs MDAgents vs Ours.{stamp}", "",
           "| Backbone | Dataset | n | Zero-shot | MDAgents | Ours | Ours - MDAgents | p (McNemar) |",
           "|---|---|---|---|---|---|---|---|"]
    tex += [r"\begin{table}[h]\centering\small",
            r"\caption{Accuracy (\%) on identical questions. MDAgents = complexity-adaptive pipeline without dissent check; "
            r"Ours = adaptive + Catfish (team and moderator); for Hindi, Ours uses the IndicTrans2 translate-test input. "
            r"$p$: exact McNemar test, Ours vs MDAgents." + stamp + r"}\label{tab:main}",
            r"\begin{tabular}{@{}llrrrrrr@{}}\toprule",
            r"Backbone & Dataset & $n$ & Zero-shot & MDAgents & \textbf{Ours} & $\Delta$ & $p$\\\midrule"]
    for bb in backbones:
        for d in datasets:
            zs = get(bb, d, "zeroshot", "none")
            data_ours = "medmcqa_hi_tt" if d == "medmcqa_hi_native" else d
            mda = get(bb, d, "adaptive", "none")
            ours = get(bb, data_ours, "adaptive", "both")
            if not (zs or mda or ours):
                continue
            # Bug fix (2026-11-14): runs can have different n (e.g. 150 zero-shot vs 40 adaptive); the table
            # promises identical questions, so keep only ids answered by every system in this row.
            present = [r for r in (zs, mda, ours) if r]
            common = set.intersection(*[{x["id"] for x in r} for r in present])
            zs, mda, ours = [[x for x in r if x["id"] in common] if r else r for r in (zs, mda, ours)]
            sz, sm, so = acc(zs), acc(mda), acc(ours)
            n, _, _, p = mcnemar(corr(mda), corr(ours)) if (mda and ours) else (None, 0, 0, None)
            delta = so["acc"] - sm["acc"] if (so and sm) else None
            nn = max((s["n"] for s in (sz, sm, so) if s), default=0)
            row = [PRETTY_BB.get(bb, bb), PRETTY_DATA[d], str(nn), fmt(sz and sz["acc"]), fmt(sm and sm["acc"]),
                   fmt(so and so["acc"]), (f"{delta:+.1f}" if delta is not None else "--"), pfmt(p)]
            md.append("| " + " | ".join(row) + " |")
            tex.append(" & ".join(row).replace("%", r"\%") + r"\\")
    tex += [r"\bottomrule\end{tabular}\end{table}", ""]
    md.append("")

    # ---------------- Table 2: language (RQ2) ----------------
    md += [f"### Table 2. Hindi input: native vs translate-test (MedMCQA).{stamp}", "",
           "| Backbone | Setup | English | Hindi native | Hindi translate-test | p (native vs TT) |", "|---|---|---|---|---|---|"]
    tex += [r"\begin{table}[h]\centering\small",
            r"\caption{MedMCQA accuracy (\%) for English input, Hindi given directly to the backbone (native), and Hindi "
            r"translated back to English with IndicTrans2 (translate-test). $p$: McNemar, native vs translate-test." + stamp
            + r"}\label{tab:lang}",
            r"\begin{tabular}{@{}llrrrr@{}}\toprule",
            r"Backbone & Setup & English & Hindi native & Hindi translate-test & $p$\\\midrule"]
    for bb in backbones:
        for mode, cf, label in [("zeroshot", "none", "Zero-shot"), ("adaptive", "none", "MDAgents"), ("adaptive", "both", "Ours")]:
            en, hn, tt = get(bb, "medmcqa_en", mode, cf), get(bb, "medmcqa_hi_native", mode, cf), get(bb, "medmcqa_hi_tt", mode, cf)
            if not (hn or tt):
                continue
            _, _, _, p = mcnemar(corr(hn), corr(tt)) if (hn and tt) else (0, 0, 0, None)
            row = [PRETTY_BB.get(bb, bb), label, fmt(en and acc(en)["acc"]), fmt(hn and acc(hn)["acc"]),
                   fmt(tt and acc(tt)["acc"]), pfmt(p)]
            md.append("| " + " | ".join(row) + " |")
            tex.append(" & ".join(row) + r"\\")
    tex += [r"\bottomrule\end{tabular}\end{table}", ""]
    md.append("")

    # ---------------- Table 3: dissent check (RQ3) ----------------
    md += [f"### Table 3. Effect of the Catfish dissent check (adaptive pipeline).{stamp}", "",
           "| Backbone | Dataset | Acc. w/o | Acc. with | Silent % w/o | Silent % with | Fail. attr. % w/o | Fail. attr. % with | Helpful / harmful flips |",
           "|---|---|---|---|---|---|---|---|---|"]
    tex += [r"\begin{table}[h]\centering\small",
            r"\caption{Catfish dissent check. Silent: share of MDT questions in which no expert ever spoke; failure attribution: "
            r"share of MDT errors that were silent; flips: Catfish interventions that turned a wrong draft right / a right draft wrong."
            + stamp + r"}\label{tab:catfish}",
            r"\begin{tabular}{@{}llrrrrrrc@{}}\toprule",
            r"Backbone & Dataset & Acc.\ w/o & Acc.\ with & Silent w/o & Silent with & F.A.\ w/o & F.A.\ with & $+/-$\\\midrule"]
    for bb in backbones:
        for d in datasets:
            wo, wi = get(bb, d, "adaptive", "none"), get(bb, d, "adaptive", "both")
            if not (wo and wi):
                continue
            s0, s1 = acc(wo), acc(wi)
            row = [PRETTY_BB.get(bb, bb), PRETTY_DATA[d], fmt(s0["acc"]), fmt(s1["acc"]), fmt(s0.get("silent_rate")),
                   fmt(s1.get("silent_rate")), fmt(s0.get("failure_attr")), fmt(s1.get("failure_attr")),
                   f"{s1.get('cf_helpful', 0)} / {s1.get('cf_harmful', 0)}"]
            md.append("| " + " | ".join(row) + " |")
            tex.append(" & ".join(row) + r"\\")
    tex += [r"\bottomrule\end{tabular}\end{table}", ""]
    md.append("")

    # ---------------- Table 4: published results (context only) ----------------
    md += ["### Table 4. Published results of existing methods (different question sets - context, not head-to-head).", "",
           "| Method | Backbone | Dataset | Eval set | Acc. | Source |", "|---|---|---|---|---|---|"]
    tex += [r"\begin{table}[h]\centering\footnotesize",
            r"\caption{Published accuracy (\%) of existing methods, as reported by their authors on their own question "
            r"sets and backbones. These numbers give context only; the head-to-head comparison is Table~\ref{tab:main}, "
            r"where existing methods are re-run on our questions and backbones.}\label{tab:published}",
            r"\begin{tabular}{@{}llllrl@{}}\toprule", r"Method & Backbone & Dataset & Eval.\ set & Acc. & Source\\\midrule"]
    for m, b, d, e, x, src in PUBLISHED:
        md.append(f"| {m} | {b} | {d} | {e} | {x} | {src} |")
        tex.append(f"{m} & {b} & {d} & {e} & {x} & {src}" + r"\\")
    tex += [r"\bottomrule\end{tabular}\end{table}", ""]

    # ---------------- Plot: accuracy vs cost ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        marks = {"zeroshot": "o", "adaptive": "s"}
        for (bb, d, mode, cf), rows in runs.items():
            s = summarise(rows)
            base = mode.replace("-light", "")
            ax.scatter(s["tokens"], s["acc"], marker=marks.get(base, "^"),
                       color="tab:red" if cf == "both" else "tab:blue", alpha=0.8)
            ax.annotate(f"{PRETTY_BB.get(bb, bb)}\n{d}", (s["tokens"], s["acc"]), fontsize=5, alpha=0.7)
        ax.set_xscale("log"); ax.set_xlabel("tokens per question (log)"); ax.set_ylabel("accuracy (%)")
        ax.set_title("Accuracy vs cost (red = with Catfish; circle = zero-shot, square = adaptive)", fontsize=8)
        if a.demo:
            ax.text(0.5, 0.5, "DEMO - NOT REAL RESULTS", transform=ax.transAxes, fontsize=22, color="red",
                    alpha=0.35, ha="center", va="center", rotation=25)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(a.out, f"acc_vs_cost.{ext}"), dpi=200)
    except Exception as e:  # plotting is optional
        print("plot skipped:", e)

    open(os.path.join(a.out, "tables.tex"), "w").write("\n".join(tex))
    open(os.path.join(a.out, "tables.md"), "w").write("\n".join(md))
    print("\n".join(md))
    print(f"\nwrote {a.out}/tables.tex, tables.md, acc_vs_cost.pdf/png")


if __name__ == "__main__":
    main()
