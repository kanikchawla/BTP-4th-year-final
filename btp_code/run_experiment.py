"""
run_experiment.py - run ONE cell of the factorial design and write one JSON line
per question (resumable: re-running the same command skips finished questions).

Example
  python run_experiment.py --backbone sarvam-105b --data data/medmcqa_hi_tt \
      --mode adaptive --catfish both --n 300 --seed 0

--mode  zeroshot    one call, direct answer (cheapest anchor)
        solo        MDAgents 'basic' tier for every question (single agent + few-shot CoT)
        mdt         MDAgents 'intermediate' tier for every question (fixed team)
        ict         MDAgents 'advanced' tier for every question
        adaptive    MDAgents complexity routing (the proposed system)
"""
import argparse
import contextlib
import io
import json
import os
import random
import sys
import time
import types
import zlib
from argparse import Namespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

p = argparse.ArgumentParser()
p.add_argument("--backbone", required=True)
p.add_argument("--data", required=True, help="folder with test.jsonl and train.jsonl")
p.add_argument("--mode", default="adaptive", choices=["zeroshot", "solo", "mdt", "ict", "adaptive"])
p.add_argument("--catfish", default="none", choices=["none", "moderator", "team", "both"])
p.add_argument("--n", type=int, default=300)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--mdagents_dir", default=os.path.join(HERE, "third_party", "MDAgents"))
p.add_argument("--out_dir", default=os.path.join(HERE, "results"))
p.add_argument("--respond_in_english", action="store_true",
               help="append an 'answer in English' instruction to every system prompt (use for Hindi-native input)")
p.add_argument("--show_trace", action="store_true", help="print MDAgents' console output")
p.add_argument("--light", action="store_true",
               help="lighter MDAgents debate: 3 experts, 3 rounds x 3 turns, 3 few-shot examples (report as a deviation)")
p.add_argument("--shard", default=None, help="e.g. 2/4 = process every 4th question starting at the 2nd (run shards in parallel)")
args = p.parse_args()

# MDAgents imports google.generativeai at module level; stub it if not installed.
try:
    import google.generativeai  # noqa: F401
except Exception:
    g = types.ModuleType("google"); ga = types.ModuleType("google.generativeai")
    g.generativeai = ga; sys.modules["google"] = g; sys.modules["google.generativeai"] = ga

sys.path.insert(0, args.mdagents_dir)
if args.light:
    # Load MDAgents/utils.py with smaller team/debate sizes, without editing the file on disk.
    _path = os.path.join(args.mdagents_dir, "utils.py")
    _src = open(_path, encoding="utf-8").read()
    for a, b in [("num_agents = 5 ", "num_agents = 3 "), ("num_rounds = 5", "num_rounds = 3"),
                 ("num_turns = 5", "num_turns = 3"), ("examplers[:5]", "examplers[:3]")]:
        assert a in _src, f"MDAgents source changed; could not find '{a}'"
        _src = _src.replace(a, b)
    md = types.ModuleType("utils"); md.__file__ = _path
    exec(compile(_src, _path, "exec"), md.__dict__)
    sys.modules["utils"] = md
else:
    import utils as md      # noqa: E402  (MDAgents/utils.py)
import backend              # noqa: E402
from backend import LEDGER, extract_letter, silent_agreement, silent_first_poll  # noqa: E402

suffix = ("\nAlways reason and respond in English, and always state the final option letter as 'Answer: X'."
          if args.respond_in_english else "")
backend.configure(args.backbone, catfish=args.catfish, seed=args.seed, system_suffix=suffix)
md.Agent = backend.BackboneAgent                    # every MDAgents call now uses our backbone
md.determine_difficulty = backend.determine_difficulty


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


test = load_jsonl(os.path.join(args.data, "test.jsonl"))[: args.n]
shard_tag = ""
if args.shard:
    k, K = map(int, args.shard.split("/"))
    test = [s for i, s in enumerate(test) if i % K == k - 1]
    shard_tag = f"__shard{k}of{K}"
train = load_jsonl(os.path.join(args.data, "train.jsonl"))
data_name = os.path.basename(os.path.normpath(args.data))
mode_tag = args.mode + ("-light" if args.light else "")
run_name = f"{args.backbone}__{data_name}__{mode_tag}__cf-{args.catfish}__s{args.seed}{shard_tag}"
os.makedirs(args.out_dir, exist_ok=True)
out_path = os.path.join(args.out_dir, run_name + ".jsonl")
log_path = os.path.join(args.out_dir, run_name + ".trace.log")
done = {json.loads(l)["id"] for l in open(out_path, encoding="utf-8")} if os.path.exists(out_path) else set()
print(f"[run] {run_name}: {len(test)} questions, {len(done)} already done -> {out_path}")

md_args = Namespace(dataset="medqa")    # all our data is in MedQA format -> few-shot path is used


def zeroshot(question):
    a = backend.BackboneAgent("You are a medical expert answering multiple-choice questions.", "medical expert")
    reply = a.ask(f"{question}\n\nThink briefly, then give the final answer as 'Answer: X'.",
                  backend.CFG.final_temperature)
    LEDGER.final_texts.append(reply)
    return reply


for sample in test:
    qid = sample["id"]
    if qid in done:
        continue
    random.seed(args.seed * 100003 + zlib.crc32(str(qid).encode()))   # reproducible option shuffling
    LEDGER.reset(qid)
    question, _ = md.create_question(sample, "medqa")
    t0 = time.time()
    trace = io.StringIO()
    error = None
    difficulty = {"zeroshot": "none", "solo": "basic", "mdt": "intermediate", "ict": "advanced"}.get(args.mode)
    try:
        with contextlib.redirect_stdout(sys.stdout if args.show_trace else trace):
            if args.mode == "zeroshot":
                zeroshot(question)
            else:
                if args.mode == "adaptive":
                    difficulty = md.determine_difficulty(question, "adaptive")
                if difficulty == "basic":
                    md.process_basic_query(question, train, args.backbone, md_args)
                elif difficulty == "intermediate":
                    md.process_intermediate_query(question, train, args.backbone, md_args)
                else:
                    # NB: MDAgents' process_advanced_query has no `return`; the answer is
                    # captured from LEDGER.final_texts instead.
                    md.process_advanced_query(question, args.backbone, md_args)
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
    if LEDGER.errors:
        # The backbone stopped answering (quota, rate limit, outage). Recording this question would
        # score it as wrong and resume would skip it, so stop here WITHOUT writing it.
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"\n===== {qid} (ABORTED, not recorded: {error}) =====\n{trace.getvalue()}")
        print(f"[run] ABORTED at {qid}: backbone unavailable ({error}). Nothing recorded for this question; "
              f"rerun the same command to resume.")
        sys.exit(3)
    final_text = LEDGER.final_texts[-1] if LEDGER.final_texts else None
    pred = extract_letter(final_text)
    rec = dict(
        id=qid, label=sample["answer_idx"], pred=pred, correct=(pred == sample["answer_idx"]),
        difficulty=difficulty, backbone=args.backbone, data=data_name, mode=mode_tag,
        catfish=args.catfish, seed=args.seed,
        calls=LEDGER.calls, prompt_tokens=LEDGER.prompt_tokens, completion_tokens=LEDGER.completion_tokens,
        seconds=round(time.time() - t0, 1), api_errors=LEDGER.errors, error=error,
        reasoning_tokens=LEDGER.reasoning_tokens, length_cutoffs=LEDGER.length_cutoffs,
        empty_replies=LEDGER.empty_replies,
        silent=silent_agreement(), silent_first_poll=silent_first_poll(),
        n_polls=len(LEDGER.participation), initial_opinions=LEDGER.initial_opinions,
        agent_finals=LEDGER.agent_finals, catfish_events=LEDGER.catfish_events,
        final_text=final_text, subject=sample.get("subject"),
    )
    with open(out_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"\n===== {qid} =====\n{trace.getvalue()}")
    print(f"[{qid}] {difficulty:12s} pred={pred} gold={sample['answer_idx']} "
          f"calls={LEDGER.calls} tok={LEDGER.prompt_tokens + LEDGER.completion_tokens} {'ERR ' + error if error else ''}")
