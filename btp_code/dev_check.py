"""
dev_check.py - sanity checks on DEV runs only (results_dev/): parse rate, errors, cost, and a parser audit.

  python dev_check.py results_dev/            # one block per run
  python dev_check.py results_dev/ --show 5   # also print the final text of up to 5 suspicious items

Parser audit: for every item, compare backend.extract_letter (what the harness scores) with the LAST
occurrence of an explicit 'Answer: X' / 'Answer: (X)' / '**Answer:** X' in the final text. Disagreements
and unparsed items are listed so a human can read them; they are the evidence for any parser change.
"""
import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from backend import extract_letter  # noqa: E402
from evaluate import all_runs  # noqa: E402

LAST_ANS = re.compile(r"answer\s*(?:is)?\s*\**\s*[:：]\s*\**\s*\(?\s*\**\s*([A-E])\b", re.I)


def last_explicit(text):
    hits = LAST_ANS.findall(text or "")
    return hits[-1].upper() if hits else None


ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("--show", type=int, default=0)
a = ap.parse_args()
for name, rows in all_runs(a.folder).items():
    n = len(rows)
    if not n:
        continue
    unparsed = [r for r in rows if r["pred"] is None]
    exc = [r for r in rows if r.get("error")]
    apierr = sum(r.get("api_errors", 0) for r in rows)
    disagree = [r for r in rows if r["final_text"] and last_explicit(r["final_text"]) not in (None, r["pred"])]
    empty = [r for r in rows if r["final_text"] is not None and not r["final_text"].strip()]
    diff = {}
    for r in rows:
        diff[r["difficulty"]] = diff.get(r["difficulty"], 0) + 1
    m = lambda k: sum(r[k] for r in rows) / n
    print(f"\n== {name}  (n={n})")
    print(f"  accuracy {100*sum(r['correct'] for r in rows)/n:.1f}%   routing {diff}")
    print(f"  unparsed {len(unparsed)} ({100*len(unparsed)/n:.1f}%)   empty final text {len(empty)}   "
          f"exceptions {len(exc)}   api_errors {apierr}   parser disagreements {len(disagree)}")
    print(f"  per question: calls {m('calls'):.1f}  prompt tok {m('prompt_tokens'):.0f}  "
          f"completion tok {m('completion_tokens'):.0f}  seconds {m('seconds'):.0f}")
    g = lambda k: sum(r.get(k) or 0 for r in rows)
    mdt = [r for r in rows if r["difficulty"] == "intermediate"]
    if "length_cutoffs" not in rows[0]:
        print("  (max_tokens / empty-reply / reasoning counters not logged in this run)")
    else:
        print(f"  calls hitting max_tokens {g('length_cutoffs')}   empty replies {g('empty_replies')}   "
              f"reasoning tok/q {g('reasoning_tokens')/n:.0f}")
    print(f"  MDT questions with no debate (0 polls) {sum(1 for r in mdt if not r['n_polls'])}/{len(mdt)}")
    for d in sorted(diff):
        sub = [r for r in rows if r["difficulty"] == d]
        k = len(sub)
        print(f"    {d:12s} n={k:2d}  calls {sum(r['calls'] for r in sub)/k:.1f}  "
              f"tok {sum(r['prompt_tokens']+r['completion_tokens'] for r in sub)/k:.0f}  "
              f"sec {sum(r['seconds'] for r in sub)/k:.0f}")
    for r in exc:
        print(f"  EXC {r['id']}: {r['error'][:160]}")
    for r in (unparsed + disagree)[: a.show]:
        print(f"  --- {r['id']} pred={r['pred']} last_explicit={last_explicit(r['final_text'])} gold={r['label']}\n"
              f"  {(r['final_text'] or '')[-700:]!r}")
