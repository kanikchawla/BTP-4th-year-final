# BTP experiment harness: Indian-LLM, translation-aware, dissent-checked MDAgents

This folder turns the official MDAgents code into a controllable experiment
pipeline **without editing MDAgents itself**. It swaps in our own `Agent`
class so that *every* call goes to the backbone you choose, logs cost and
debate behaviour, adds the Catfish dissent check, and writes one JSON line per
question so long runs can be resumed.

```
btp_code/
├── backend.py                 backbones (Sarvam / Krutrim / Mistral / OpenAI / mock) + drop-in Agent
├── catfish.py                 Catfish dissent check (moderator / team / both)
├── run_experiment.py          runs ONE cell of the design, resumable
├── prepare_data.py            fixed seeded samples of MedQA and MedMCQA (MDAgents format)
├── translate_indictrans2.py   Hindi-native + translate-test conditions + per-item quality (GPU)
├── evaluate.py                summary table, McNemar comparisons, RQ4 analysis
├── run_grid.sh                the full run order (phases 0-4)
└── third_party/MDAgents       git clone https://github.com/mitmedialab/MDAgents
```

## 1. Setup (Python 3.12 — MDAgents' utils.py does not parse on 3.10/3.11)

```bash
conda create -n btp python=3.12 -y && conda activate btp
pip install -r requirements.txt
git clone https://github.com/mitmedialab/MDAgents third_party/MDAgents
export SARVAM_API_KEY=...        # dashboard.sarvam.ai
export OPENAI_API_KEY=...        # only for the Western API baseline
```

Self-hosted backbones (Krutrim-2, Mistral-NeMo control) on a GPU machine:
```bash
pip install vllm
vllm serve krutrim-ai-labs/Krutrim-2-instruct --max-model-len 32768 --port 8000
export VLLM_URL=http://<gpu-host>:8000/v1
```
(12B in fp16 needs ~24 GB of GPU memory for weights; use an A100/L4, two T4s with
`--tensor-parallel-size 2`, or Krutrim Cloud's hosted inference.)

## 2. Free dry run first (no API key, no cost)

```bash
python run_experiment.py --backbone mock --data data/toy --mode adaptive --catfish both --n 6
python evaluate.py summary results/
```

## 3. Data

```bash
python prepare_data.py --n 300 --seed 2026            # data/medqa_en, data/medmcqa_en
python translate_indictrans2.py --src data/medmcqa_en  # data/medmcqa_hi_native, data/medmcqa_hi_tt (GPU, e.g. Colab)
```
Then have a Hindi-speaking team member fill in `data/medmcqa_spotcheck.csv`.

## 4. Run the grid

See `run_grid.sh`. Each line is one independent, resumable run; run several in
parallel (`bash run_grid.sh phase1 | xargs -P 4 -I{} sh -c "{}"`).

## 5. What the harness fixes in the official MDAgents code (applied to ALL conditions)

| Issue in MDAgents | Effect if left alone | What we do |
|---|---|---|
| complexity check hard-coded to `gpt-3.5`; recruiters / ICT members to `gpt-4o-mini`; `gpt-4o` mapped to `gpt-4o-mini` | an "Indian-LLM" run is mostly OpenAI calls | every call goes to the chosen backbone |
| `process_advanced_query` has no `return` | every ICT answer is `None` (counted wrong) | answer captured from the final decision call |
| final ICT decision only sees the initial-assessment team | other teams' work is ignored | all team reports passed to the decision maker |
| debate stops early → moderator shown `None` | moderator decides blind | post-discussion answers collected (or initial opinions if fully silent) |
| difficulty parser checks "basic" first, may return `None` | mis-routing / crash | explicit `Difficulty:` line, default intermediate |
| results only saved for `medqa` | MedMCQA runs save nothing | own per-question JSONL writer |

State these fixes in the report's implementation section so the comparison
with the published MDAgents numbers is honest.

## 6. One-week workflow (v2)

```bash
# light debate (3 experts, 3x3 rounds/turns) + 150 questions, priority-ordered grid
bash run_grid.sh week | xargs -P 6 -I{} sh -c "{}"

# speed up one slow run by splitting it into shards that run in parallel
for k in 1 2 3 4; do python run_experiment.py --backbone sarvam-105b --data data/medqa_en \
  --mode adaptive --catfish both --n 150 --light --shard $k/4 & done; wait

python evaluate.py summary results/          # per-run numbers (shards merged automatically)
python make_tables.py results/ --out report_tables/   # Tables 1-4 (LaTeX + Markdown) + accuracy-vs-cost plot
```

`make_tables.py` refuses runs made with the `mock` backbone (random answers). `--demo`
only previews the layout and stamps every table "NOT REAL RESULTS".

**Reading the tables honestly.** Table 1 is the real comparison: existing methods
(zero-shot, MDAgents) re-run on the same questions and backbone as "Ours", with a paired
McNemar p-value. Table 4 lists numbers *published* by other authors on different question
sets and backbones; use it for context, never as a head-to-head claim.
