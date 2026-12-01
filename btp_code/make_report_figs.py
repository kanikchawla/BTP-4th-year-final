"""
make_report_figs.py - figures for the end-semester report (added 2026-12-01). Reads results/*.jsonl only.

  report/figs/main_accuracy.pdf   accuracy of every main run, grouped by condition
  report/figs/agreement.pdf       Hindi zero-shot accuracy: all questions / Hindi & English readings agree / disagree
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import load_run  # noqa: E402

OUT = "report/figs"
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "font.family": "serif"})


def acc(run):
    rows = load_run(f"results/{run}")
    return 100 * sum(r["correct"] for r in rows) / len(rows), len(rows)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Accuracy (%)")


# ---- Figure: main accuracy -------------------------------------------------------------
conds = [("MedQA (En)\nzero-shot", "medqa_en__zeroshot-light__cf-none"),
         ("MedQA (En)\nMDAgents", "medqa_en__adaptive-light__cf-none"),
         ("MedQA (En)\nOurs", "medqa_en__adaptive-light__cf-both"),
         ("Hindi native\nzero-shot", "medmcqa_hi_native__zeroshot-light__cf-none"),
         ("Hindi transl.\nzero-shot", "medmcqa_hi_tt__zeroshot-light__cf-none"),
         ("Hindi transl.\nOurs", "medmcqa_hi_tt__adaptive-light__cf-both")]
bbs = [("Sarvam-105B", "sarvam-105b", BLUE), ("Claude Haiku 5.5", "claude-haiku-5-5", ORANGE)]
fig, ax = plt.subplots(figsize=(6.6, 3.2))
w = 0.38
for j, (label, bb, col) in enumerate(bbs):
    for i, (_, c) in enumerate(conds):
        a, n = acc(f"{bb}__{c}__s0")
        x = i + (j - 0.5) * (w + 0.02)
        ax.bar(x, a, w, color=col, label=label if i == 0 else None)
        ax.text(x, a + 1.2, f"{a:.1f}" + ("\n(n=40)" if n == 40 else ""), ha="center", va="bottom",
                fontsize=6.5, color=INK)
ax.set_xticks(range(len(conds)), [c[0] for c in conds], fontsize=7.5)
style(ax)
ax.legend(frameon=False, loc="lower left", fontsize=8)
fig.tight_layout()
fig.savefig(f"{OUT}/main_accuracy.pdf")
fig.savefig(f"{OUT}/main_accuracy.png", dpi=200)

# ---- Figure: agreement ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.2, 3.0))
series = [("All 150 questions", BLUE), ("Readings agree", ORANGE), ("Readings disagree", AQUA)]
w = 0.26
for j, (label, bb, _) in enumerate(bbs):
    H = {r["id"]: r for r in load_run(f"results/{bb}__medmcqa_hi_native__zeroshot-light__cf-none__s0")}
    E = {r["id"]: r for r in load_run(f"results/{bb}__medmcqa_hi_tt__zeroshot-light__cf-none__s0")}
    ids = sorted(set(H) & set(E))
    ag = [i for i in ids if H[i]["pred"] is not None and H[i]["pred"] == E[i]["pred"]]
    dis = [i for i in ids if i not in set(ag)]
    vals = [(ids, "all"), (ag, "agree"), (dis, "disagree")]
    for k, (subset, _) in enumerate(vals):
        a = 100 * sum(H[i]["correct"] for i in subset) / len(subset)
        x = j + (k - 1) * (w + 0.02)
        ax.bar(x, a, w, color=series[k][1], label=series[k][0] if j == 0 else None)
        ax.text(x, a + 1.2, f"{a:.1f}\n(n={len(subset)})", ha="center", va="bottom", fontsize=6.5, color=INK)
ax.set_xticks([0, 1], [b[0] for b in bbs])
style(ax)
ax.set_ylabel("Hindi zero-shot accuracy (%)")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=7.5)
fig.tight_layout()
fig.savefig(f"{OUT}/agreement.pdf")
fig.savefig(f"{OUT}/agreement.png", dpi=200)
print("wrote", os.listdir(OUT))
