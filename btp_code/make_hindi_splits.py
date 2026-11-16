"""
make_hindi_splits.py - NEW English MedMCQA samples for the bilingual-consensus study (added 2026-11-16).

  data/medmcqa_bdev_en/test.jsonl    --n_dev questions: DEV set for designing/tuning the method
  data/medmcqa_fresh_en/test.jsonl   --n_test questions: FRESH test set, never looked at before the freeze

Both are drawn from the MedMCQA validation split (single-answer items, as in prepare_data.py) and
EXCLUDE every question already in data/medmcqa_en/test.jsonl (the 150 items whose results were
inspected during the main analysis). train.jsonl is a copy of data/medmcqa_en/train.jsonl (unused by
zero-shot prompts; kept so the folder layout matches the harness).

Then translate each folder with translate_indictrans2.py --src <folder> --name <prefix>.

Usage:  python make_hindi_splits.py --n_dev 100 --n_test 150 --seed 2026
"""
import argparse
import json
import os
import random
import shutil

from datasets import load_dataset

p = argparse.ArgumentParser()
p.add_argument("--n_dev", type=int, default=100)
p.add_argument("--n_test", type=int, default=150)
p.add_argument("--seed", type=int, default=2026)
p.add_argument("--used", default="data/medmcqa_en/test.jsonl")
p.add_argument("--fewshot", default="data/medmcqa_en/train.jsonl")
args = p.parse_args()

used = [json.loads(l) for l in open(args.used, encoding="utf-8")]
used_ids = {r["id"] for r in used}
used_q = {r["question"].strip() for r in used}

mm = load_dataset("openlifescienceai/medmcqa")
L = "ABCD"
pool, seen_q = [], set()
for r in mm["validation"]:
    if r["choice_type"] != "single":
        continue
    q = r["question"].strip()
    if f"medmcqa-{r['id']}" in used_ids or q in used_q or q in seen_q:
        continue
    seen_q.add(q)
    opts = {"A": r["opa"], "B": r["opb"], "C": r["opc"], "D": r["opd"]}
    pool.append(dict(id=f"medmcqa-{r['id']}", question=r["question"], options=opts,
                     answer_idx=L[r["cop"]], answer=opts[L[r["cop"]]], subject=r["subject_name"]))

rng = random.Random(args.seed + 2)          # different stream from prepare_data.py / make_dev_set.py
rng.shuffle(pool)
dev, test = pool[: args.n_dev], pool[args.n_dev: args.n_dev + args.n_test]
assert not ({r["id"] for r in dev} & {r["id"] for r in test})
for name, rows in [("medmcqa_bdev_en", dev), ("medmcqa_fresh_en", test)]:
    d = os.path.join("data", name); os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "test.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    shutil.copy(args.fewshot, os.path.join(d, "train.jsonl"))
    print(f"wrote {len(rows)} -> {d}/test.jsonl")
print(f"pool after exclusions: {len(pool)} (excluded {len(used_ids)} already-used test items)")
