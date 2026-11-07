"""
prepare_data.py - build fixed, seeded evaluation samples in MDAgents' MedQA format
    {"id", "question", "options": {"A":..,"B":..,"C":..,"D":..}, "answer_idx", "answer", "subject"}

  data/medqa_en/test.jsonl      MedQA-USMLE 4-option test split (1,273 items) -> sample of --n
  data/medmcqa_en/test.jsonl    MedMCQA *validation* split (4,183 items; the official test
                                split has no public answers) -> single-answer items only -> sample of --n
  */train.jsonl                 100 items from the train split, used only as few-shot examples

Usage:  pip install datasets && python prepare_data.py --n 300 --seed 2026
(--n 0 keeps the full split.)
"""
import argparse
import json
import os
import random

from datasets import load_dataset

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=300)
p.add_argument("--n_train", type=int, default=100)
p.add_argument("--seed", type=int, default=2026)
p.add_argument("--out", default="data")
args = p.parse_args()
rng = random.Random(args.seed)


def write(folder, name, rows):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows):5d} -> {os.path.join(folder, name)}")


def sample(rows, n):
    rows = list(rows)
    rng.shuffle(rows)
    return rows if n <= 0 else rows[:n]


# ---------------- MedQA (USMLE, 4 options) ----------------
mq = load_dataset("GBaker/MedQA-USMLE-4-options")


def medqa_row(r, split, i):
    return dict(id=f"medqa-{split}-{i}", question=r["question"], options=r["options"],
                answer_idx=r["answer_idx"], answer=r["answer"], subject=r.get("meta_info"))


test = [medqa_row(r, "test", i) for i, r in enumerate(mq["test"])]
train = [medqa_row(r, "train", i) for i, r in enumerate(mq["train"])]
write(f"{args.out}/medqa_en", "test.jsonl", sample(test, args.n))
write(f"{args.out}/medqa_en", "train.jsonl", sample(train, args.n_train))

# ---------------- MedMCQA (Indian AIIMS / NEET-PG) ----------------
mm = load_dataset("openlifescienceai/medmcqa")
L = "ABCD"


def medmcqa_row(r):
    opts = {"A": r["opa"], "B": r["opb"], "C": r["opc"], "D": r["opd"]}
    return dict(id=f"medmcqa-{r['id']}", question=r["question"], options=opts,
                answer_idx=L[r["cop"]], answer=opts[L[r["cop"]]], subject=r["subject_name"])


val = [medmcqa_row(r) for r in mm["validation"] if r["choice_type"] == "single"]
tr = [medmcqa_row(r) for r in mm["train"] if r["choice_type"] == "single"]
write(f"{args.out}/medmcqa_en", "test.jsonl", sample(val, args.n))
write(f"{args.out}/medmcqa_en", "train.jsonl", sample(tr, args.n_train))
