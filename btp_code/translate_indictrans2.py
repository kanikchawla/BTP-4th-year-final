"""
translate_indictrans2.py - build the two Hindi conditions from data/medmcqa_en

  data/medmcqa_hi_native/   Hindi question + Hindi options (En->Hi with IndicTrans2).
                            The backbone reads Hindi directly.
  data/medmcqa_hi_tt/       "translate-test": the Hindi item translated back to English
                            (Hi->En with IndicTrans2) - what the agents read in the
                            proposed translate-then-reason pipeline.
  data/medmcqa_translation_quality.jsonl
                            per-item round-trip chrF++ / BLEU (original English vs
                            back-translation). This is the PER-ITEM translation-quality
                            score needed for RQ4 (IndicTrans2's published IN22 scores are
                            corpus-level and cannot be correlated with individual items).
  data/medmcqa_spotcheck.csv
                            50 random items for a Hindi-speaking team member to rate.

Options are translated one by one so the A/B/C/D labels can never be shuffled.
Few-shot examples (train.jsonl) are copied unchanged (English) to both folders.

Needs a GPU (Colab T4 is enough for the 1B models in fp16; use the -dist-200M models
if memory is short):
  pip install torch transformers sentencepiece sacrebleu IndicTransToolkit
  python translate_indictrans2.py --src data/medmcqa_en
(The ai4bharat models are gated on Hugging Face: accept the licence on the model
page and run `huggingface-cli login` first.)
"""
import argparse
import csv
import json
import os
import random
import re
import shutil

import torch
from sacrebleu.metrics import BLEU, CHRF
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

try:
    from IndicTransToolkit.processor import IndicProcessor
except ImportError:  # older toolkit versions
    from IndicTransToolkit import IndicProcessor

p = argparse.ArgumentParser()
p.add_argument("--src", default="data/medmcqa_en")
p.add_argument("--out_root", default="data")
p.add_argument("--en_indic", default="ai4bharat/indictrans2-en-indic-1B")
p.add_argument("--indic_en", default="ai4bharat/indictrans2-indic-en-1B")
p.add_argument("--tgt", default="hin_Deva")
p.add_argument("--batch", type=int, default=16)
p.add_argument("--name", default="medmcqa",
               help="output prefix: <name>_hi_native, <name>_hi_tt, <name>_translation_quality.jsonl, <name>_spotcheck.csv")
args = p.parse_args()
DEV = "cuda" if torch.cuda.is_available() else "cpu"
ip = IndicProcessor(inference=True)


def load(name):
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    mod = AutoModelForSeq2SeqLM.from_pretrained(name, trust_remote_code=True,
                                                torch_dtype=torch.float16 if DEV == "cuda" else torch.float32).to(DEV)
    return tok, mod.eval()


def split_sents(text):
    # IndicTrans2 is trained on sentences; long vignettes are split and re-joined.
    parts = re.split(r"(?<=[.?!।])\s+", text.strip())
    return [s for s in parts if s] or [text]


def translate(texts, tok, mod, src, tgt):
    flat, owner = [], []
    for i, t in enumerate(texts):
        for s in split_sents(t):
            flat.append(s); owner.append(i)
    outs = []
    for b in range(0, len(flat), args.batch):
        batch = ip.preprocess_batch(flat[b:b + args.batch], src_lang=src, tgt_lang=tgt)
        enc = tok(batch, truncation=True, padding="longest", return_tensors="pt").to(DEV)
        with torch.no_grad():
            gen = mod.generate(**enc, use_cache=True, min_length=0, max_length=256, num_beams=5)
        dec = tok.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        outs += ip.postprocess_batch(dec, lang=tgt)
    joined = [[] for _ in texts]
    for o, i in zip(outs, owner):
        joined[i].append(o)
    return [" ".join(j) for j in joined]


rows = [json.loads(l) for l in open(os.path.join(args.src, "test.jsonl"), encoding="utf-8")]
fields = [r["question"] for r in rows] + [r["options"][k] for r in rows for k in "ABCD"]

tok, mod = load(args.en_indic)
hi = translate(fields, tok, mod, "eng_Latn", args.tgt)
del mod; torch.cuda.empty_cache() if DEV == "cuda" else None
tok, mod = load(args.indic_en)
back = translate(hi, tok, mod, args.tgt, "eng_Latn")

n = len(rows)
chrf, bleu = CHRF(word_order=2), BLEU(effective_order=True)
native, tt, quality = [], [], []
for i, r in enumerate(rows):
    o = slice(n + 4 * i, n + 4 * i + 4)
    hi_opts = dict(zip("ABCD", hi[o])); en_opts = dict(zip("ABCD", back[o]))
    native.append({**r, "question": hi[i], "options": hi_opts, "answer": hi_opts[r["answer_idx"]], "lang": "hi"})
    tt.append({**r, "question": back[i], "options": en_opts, "answer": en_opts[r["answer_idx"]], "lang": "hi->en"})
    src_all = r["question"] + " " + " ".join(r["options"][k] for k in "ABCD")
    bt_all = back[i] + " " + " ".join(en_opts[k] for k in "ABCD")
    quality.append(dict(id=r["id"],
                        chrf_q=chrf.sentence_score(back[i], [r["question"]]).score,
                        chrf_all=chrf.sentence_score(bt_all, [src_all]).score,
                        bleu_all=bleu.sentence_score(bt_all, [src_all]).score))

for name, data in [(f"{args.name}_hi_native", native), (f"{args.name}_hi_tt", tt)]:
    d = os.path.join(args.out_root, name); os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "test.jsonl"), "w", encoding="utf-8") as f:
        for r in data:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    shutil.copy(os.path.join(args.src, "train.jsonl"), os.path.join(d, "train.jsonl"))
with open(os.path.join(args.out_root, f"{args.name}_translation_quality.jsonl"), "w") as f:
    for q in quality:
        f.write(json.dumps(q) + "\n")

with open(os.path.join(args.out_root, f"{args.name}_spotcheck.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["id", "english", "hindi", "back_translation", "adequacy_1to5", "clinically_meaningful_error_Y_N", "notes"])
    for i in random.Random(0).sample(range(n), min(50, n)):
        w.writerow([rows[i]["id"], rows[i]["question"], hi[i], back[i], "", "", ""])
mean = sum(q["chrf_all"] for q in quality) / n
print(f"done: {n} items, mean round-trip chrF++ = {mean:.1f}")
