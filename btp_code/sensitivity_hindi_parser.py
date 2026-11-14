"""
sensitivity_hindi_parser.py - POST-HOC sensitivity check (not the official score).

The frozen parser (backend.extract_letter) does not read answers written as 'जवाब: B', 'Uttar: D' or
'उत्तर: डी' (Hindi letter names). Official accuracies keep the frozen parser. This script only reports how
much the Hindi-native result would change if those formats were read, for the Threats-to-validity section.
  python sensitivity_hindi_parser.py results/<native run> [results/<translate-test run>]
"""
import re
import sys

from evaluate import load_run, mcnemar, wilson

HI_LETTER = {"ए": "A", "बी": "B", "सी": "C", "डी": "D"}
PAT = re.compile(r"(?:जवाब|उत्तर|uttar|jawab)\s*[:：]\s*\(?\s*([A-D]\b|ए|बी|सी|डी)", re.I)

rows = load_run(sys.argv[1])
n = len(rows)
official = sum(r["correct"] for r in rows)
recovered = right = 0
fixed = {r["id"]: r["correct"] for r in rows}
for r in rows:
    if r["pred"] is None and r["final_text"]:
        hits = PAT.findall(r["final_text"])
        if hits:
            letter = HI_LETTER.get(hits[-1], hits[-1].upper())
            recovered += 1
            right += letter == r["label"]
            fixed[r["id"]] = letter == r["label"]
print(f"n={n}  official acc {100*official/n:.1f}%  unparsed {sum(r['pred'] is None for r in rows)}")
print(f"post-hoc: {recovered} unparsed answers readable in Hindi format, {right} of them correct")
lo, hi = wilson(official + right, n)
print(f"post-hoc acc {100*(official+right)/n:.1f}% [95% CI {100*lo:.1f}, {100*hi:.1f}]  (NOT the official score)")
if len(sys.argv) > 2:   # paired McNemar vs another run (e.g. translate-test), post-hoc
    other = {r["id"]: r["correct"] for r in load_run(sys.argv[2])}
    k, a, b, p = mcnemar(fixed, other)
    print(f"post-hoc McNemar vs {sys.argv[2].split('/')[-1]}: n={k} {a:.1f}% vs {b:.1f}%  p={p:.4f}")
