"""
bilingual.py - Bilingual Consensus for Hindi medical MCQs (new method, added 2026-11-16), plus a
cost-matched control. One JSON line per question; resumable; --shard like run_experiment.py.

  --method consensus   call 1: zero-shot on the Hindi question       (same prompt as run_experiment zeroshot
                                                                       + --respond_in_english suffix)
                       call 2: zero-shot on the back-translated English (same prompt, no suffix)
                       if the two letters agree -> that answer (2 calls)
                       else call 3: tie-breaker that reads BOTH versions (--tiebreak variant)
  --method selfcons    control: 3 independent zero-shot samples on the Hindi question, majority vote
                       (ties -> first sample). Same or higher call budget as consensus, no translation.

Each record also stores the individual call answers (pred_hi, pred_en, samples), so the two
single-language zero-shot baselines are scored on exactly the same questions from the same run.

  python bilingual.py --backbone claude-haiku-5-5 --hi data/medmcqa_bdev_hi_native \
      --en data/medmcqa_bdev_hi_tt --method consensus --tiebreak blind --out_dir results_bdev
"""
import argparse
import json
import os
import random
import sys
import time
import types
import zlib
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

p = argparse.ArgumentParser()
p.add_argument("--backbone", required=True)
p.add_argument("--hi", required=True, help="folder with the Hindi test.jsonl")
p.add_argument("--en", required=True, help="folder with the back-translated English test.jsonl (same ids)")
p.add_argument("--method", required=True, choices=["consensus", "selfcons"])
p.add_argument("--tiebreak", default="blind", choices=["blind", "hinted"])
p.add_argument("--n", type=int, default=10**9)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out_dir", required=True)
p.add_argument("--shard", default=None)
p.add_argument("--mdagents_dir", default=os.path.join(HERE, "third_party", "MDAgents"))
args = p.parse_args()

try:
    import google.generativeai  # noqa: F401
except Exception:
    g = types.ModuleType("google"); ga = types.ModuleType("google.generativeai")
    g.generativeai = ga; sys.modules["google"] = g; sys.modules["google.generativeai"] = ga
sys.path.insert(0, args.mdagents_dir)
import utils as md          # noqa: E402  (only create_question is used: identical option shuffling)
import backend              # noqa: E402
from backend import LEDGER, extract_letter  # noqa: E402

EN_SUFFIX = "\nAlways reason and respond in English, and always state the final option letter as 'Answer: X'."
SYSTEM = "You are a medical expert answering multiple-choice questions."
ZS_TAIL = "\n\nThink briefly, then give the final answer as 'Answer: X'."
TIE_BLIND = ("Below is the same multiple-choice medical question in two versions: the Hindi question and an "
             "automatic English translation of it. The translation may contain errors (for example a wrong "
             "medical term), and the Hindi may use unfamiliar terminology. Use both versions to work out what "
             "is really being asked. The option letters are the same in both versions.\n\n"
             "Hindi version:\n{hi}\n\nEnglish translation:\n{en}")
TIE_HINT = "\n\nTwo earlier readings disagreed: reading the Hindi gave {a}; reading the English translation gave {b}."
backend.configure(args.backbone, seed=args.seed, system_suffix="")


def call(prompt, suffix):
    backend.CFG.system_suffix = suffix
    a = backend.BackboneAgent(SYSTEM, "medical expert")
    reply = a.ask(prompt + ZS_TAIL, backend.CFG.final_temperature)
    return reply, extract_letter(reply)


def load(folder):
    with open(os.path.join(folder, "test.jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


HI = load(args.hi)[: args.n]
EN = {r["id"]: r for r in load(args.en)}
assert all(r["id"] in EN and EN[r["id"]]["answer_idx"] == r["answer_idx"] for r in HI), "hi/en folders do not match"
shard_tag = ""
if args.shard:
    k, K = map(int, args.shard.split("/"))
    HI = [s for i, s in enumerate(HI) if i % K == k - 1]
    shard_tag = f"__shard{k}of{K}"
data_name = os.path.basename(os.path.normpath(args.hi)).replace("_hi_native", "_hi_bi")
mode_tag = "consensus-" + args.tiebreak if args.method == "consensus" else "selfcons3"
run_name = f"{args.backbone}__{data_name}__{mode_tag}__cf-none__s{args.seed}{shard_tag}"
os.makedirs(args.out_dir, exist_ok=True)
out_path = os.path.join(args.out_dir, run_name + ".jsonl")
done = {json.loads(l)["id"] for l in open(out_path, encoding="utf-8")} if os.path.exists(out_path) else set()
print(f"[run] {run_name}: {len(HI)} questions, {len(done)} already done -> {out_path}")


def question_text(sample, qid):
    random.seed(args.seed * 100003 + zlib.crc32(str(qid).encode()))   # same shuffle as run_experiment.py
    return md.create_question(sample, "medqa")[0]


for s in HI:
    qid = s["id"]
    if qid in done:
        continue
    LEDGER.reset(qid)
    t0 = time.time()
    q_hi, q_en = question_text(s, qid), question_text(EN[qid], qid)
    rec_extra, texts, error = {}, [], None
    try:
        if args.method == "consensus":
            t_hi, a_hi = call(q_hi, EN_SUFFIX)
            t_en, a_en = call(q_en, "")
            texts += [t_hi, t_en]
            agree = a_hi is not None and a_hi == a_en
            if agree:
                pred, final_text = a_hi, t_hi
            else:
                prompt = TIE_BLIND.format(hi=q_hi, en=q_en)
                if args.tiebreak == "hinted":
                    prompt += TIE_HINT.format(a=a_hi or "no clear answer", b=a_en or "no clear answer")
                final_text, pred = call(prompt, EN_SUFFIX)
                texts.append(final_text)
            rec_extra = dict(pred_hi=a_hi, pred_en=a_en, agree=agree,
                             correct_hi=a_hi == s["answer_idx"], correct_en=a_en == s["answer_idx"])
        else:
            samples = []
            for _ in range(3):
                t, a = call(q_hi, EN_SUFFIX)
                texts.append(t); samples.append(a)
            votes = Counter(a for a in samples if a)
            top = max(votes.values()) if votes else 0
            pred = next((a for a in samples if a and votes[a] == top), None)
            final_text = texts[samples.index(pred)] if pred else texts[0]
            rec_extra = dict(samples=samples, correct_first=samples[0] == s["answer_idx"])
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        pred, final_text = None, None
    if LEDGER.errors:
        print(f"[run] ABORTED at {qid}: backbone unavailable ({error}). Nothing recorded; rerun to resume.")
        sys.exit(3)
    rec = dict(id=qid, label=s["answer_idx"], pred=pred, correct=(pred == s["answer_idx"]),
               difficulty="none", backbone=args.backbone, data=data_name, mode=mode_tag, catfish="none",
               seed=args.seed, calls=LEDGER.calls, prompt_tokens=LEDGER.prompt_tokens,
               completion_tokens=LEDGER.completion_tokens, seconds=round(time.time() - t0, 1),
               api_errors=LEDGER.errors, error=error, reasoning_tokens=LEDGER.reasoning_tokens,
               length_cutoffs=LEDGER.length_cutoffs, empty_replies=LEDGER.empty_replies,
               silent=None, silent_first_poll=None, n_polls=0, initial_opinions=[], agent_finals=[],
               catfish_events=[], **rec_extra, call_texts=texts, final_text=final_text, subject=s.get("subject"))
    with open(out_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[{qid}] pred={pred} gold={s['answer_idx']} calls={LEDGER.calls} {rec_extra.get('agree', '')} "
          f"{'ERR ' + error if error else ''}")
