"""
make_dev_set.py - development set for prompt/parser checks (NEVER the test questions).

  data/dev_medqa/test.jsonl   --n questions from the MedQA-USMLE *train* split that are NOT in
                              data/medqa_en/train.jsonl (the few-shot pool), seeded sample
  data/dev_medqa/train.jsonl  copy of data/medqa_en/train.jsonl (same few-shot pool as the test runs)

Usage:  python make_dev_set.py --n 30 --seed 2026
"""
import argparse
import json
import os
import random
import shutil

from datasets import load_dataset

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=30)
p.add_argument("--seed", type=int, default=2026)
p.add_argument("--fewshot", default="data/medqa_en/train.jsonl")
p.add_argument("--test", default="data/medqa_en/test.jsonl")
p.add_argument("--out", default="data/dev_medqa")
args = p.parse_args()

excluded = {json.loads(l)["id"] for l in open(args.fewshot, encoding="utf-8")}
test_q = {json.loads(l)["question"] for l in open(args.test, encoding="utf-8")}
mq = load_dataset("GBaker/MedQA-USMLE-4-options")
pool = [dict(id=f"medqa-train-{i}", question=r["question"], options=r["options"],
             answer_idx=r["answer_idx"], answer=r["answer"], subject=r.get("meta_info"))
        for i, r in enumerate(mq["train"])]
pool = [r for r in pool if r["id"] not in excluded and r["question"] not in test_q]
rng = random.Random(args.seed + 1)          # different stream from prepare_data.py
rng.shuffle(pool)
dev = pool[: args.n]
os.makedirs(args.out, exist_ok=True)
with open(os.path.join(args.out, "test.jsonl"), "w", encoding="utf-8") as f:
    for r in dev:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
shutil.copy(args.fewshot, os.path.join(args.out, "train.jsonl"))
print(f"wrote {len(dev)} dev questions -> {args.out}/test.jsonl (excluded {len(excluded)} few-shot ids)")
