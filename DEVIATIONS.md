# Deviations from the original MDAgents / Catfish setups

Every way this study's setup differs from the published MDAgents (Kim et al., NeurIPS 2024)
and Catfish Agent (Wang et al., 2025) setups. Kept up to date during the project.

## Environment
- MDAgents code: official repo https://github.com/mitmedialab/MDAgents, commit
  `3adbd760ca809b4e7b0c1085d68314b6e7d91e1b` (2024-11-10), cloned into `btp_code/third_party/MDAgents`
  and **not edited on disk**; the harness swaps in its own `Agent` class at import time.
- Python 3.12.0 on an Apple M1 laptop (8 GB RAM, no CUDA GPU). Two venvs inside the project:
  `.venv` = harness (`requirements.txt` + matplotlib for the plot);
  `.venv-translate` = translation only (torch, `transformers==4.46.3`, sentencepiece, sacrebleu,
  IndicTransToolkit 1.1.1). transformers is pinned because IndicTransToolkit 1.1.1 fails to import with
  transformers 5.x; it lives in a separate venv because the pin downgrades huggingface-hub and breaks
  `datasets` 5.x, which the harness needs. `prepare_data.py` was re-run after the venv rebuild and
  reproduced byte-identical data files.

## Harness fixes to MDAgents (applied identically to every condition)
(from btp_code/README.md, section 5)
1. Every LLM call goes to the chosen backbone. Original code hard-codes `gpt-3.5` for the complexity
   check, `gpt-4o-mini` for recruiters and ICT members, and maps `gpt-4o` to `gpt-4o-mini`.
2. `process_advanced_query` has no `return`: the ICT answer is captured from the final decision call.
3. The final ICT decision maker is given every team's report, not only the initial-assessment team's.
4. When the debate stops early MDAgents shows the moderator `None`; the harness instead collects each
   expert's post-discussion answer (or their initial opinions if nobody ever spoke).
5. Complexity classification uses an explicit `Difficulty:` line (defaults to intermediate) instead of
   MDAgents' substring check that tests "basic" first and can return `None`.
6. Own per-question JSONL writer (MDAgents only saves MedQA results).

## Scale / protocol
- **Light debate** (`--light`): 3 experts instead of 5, 3 rounds x 3 turns instead of 5 x 5, 3 few-shot
  examples instead of 5. Chosen to fit the one-week budget.
- **n = 150 questions per dataset** (seeded sample, seed 2026), not the full test sets.
  MedMCQA uses the public *validation* split (official test answers are not public), single-answer items only.
- **One seed** (seed 0) per run; no repeated runs, so no across-seed variance is reported.
- Sampling temperature 0.7 for discussion calls and 0.0 for final decisions, same for every backbone.
- Catfish is re-implemented on top of MDAgents (`catfish.py`), not the authors' code; modes: team critic
  inside the MDT debate + moderator-level critic on each tier's final decision ("both").
- **Indian backbone changed from Sarvam-30B to Sarvam-105B** (decided by the student on 2026-11-13,
  before any API call). Reason: as of 2026-11-07 Sarvam's docs mark `sarvam-30b` as deprecated, and the
  `/v1/chat/completions` reference says the endpoint serves only `sarvam-105b` and
  `sarvam-105b-conversations`. `run_grid.sh` now uses `sarvam-105b`. Confirmed on 2026-11-13: the API answers a `sarvam-30b` request with
  `400 ... Model 'sarvam-30b' has been deprecated`. The report's RQ1 is therefore about
  Sarvam-105B vs GPT-4o-mini, which also differ much more in size than the original plan.
- **GPT-4o-mini is called through OpenRouter** (`openai/gpt-4o-mini`, provider pinned to OpenAI with
  fallbacks disabled), not the OpenAI API directly, because the student has no OpenAI API key. Same model;
  OpenRouter may add its own request handling, so latency/cost figures are OpenRouter's.
- **Western backbone changed from GPT-4o-mini to NVIDIA Nemotron 3 Ultra** (decided by the student on
  2026-11-13, no budget for paid credits): `nvidia/nemotron-3-ultra-550b-a55b:free` on OpenRouter's free tier,
  pinned to the NVIDIA provider. It is an open-weights 550B-parameter MoE (55B active) *reasoning* model, far
  larger than GPT-4o-mini and not a closed API model, so RQ1 compares Sarvam-105B with Nemotron 3 Ultra.
  Free-tier limits: 20 requests/min and 50 requests/day (1000/day after a one-off $10 credit purchase).
  `run_grid.sh` takes the Western backbone from `WEST` (default `nemotron-3-ultra`; `WEST=gpt-4o-mini`
  restores the original plan).
- Backbones: Sarvam-105B (Indian, API) and one Western model only; MDAgents' paper used
  GPT-4/GPT-4V/Gemini, Catfish used GPT-4o.
- Hindi conditions are machine-translated from English MedMCQA with IndicTrans2, not native Hindi exam items.

## Development set (prompt/parser checks only)
- `data/dev_medqa`: 30 questions from the MedQA-USMLE **train** split, excluding the 100 few-shot items in
  `data/medqa_en/train.jsonl` and any question text in the test set (`make_dev_set.py --n 30 --seed 2026`).
  Dev runs go to `results_dev/` and are never reported as results.

## Changes made on the dev set (before the code freeze)
1. **`max_tokens` raised from 2048 to 8192 for every backbone** (`backend.Config.max_tokens`).
   Dev run 1 (sarvam-105b, default reasoning, `results_dev/`): 14/30 answers unparsed (46.7%), 13 of them
   with an empty final text, and 14/17 MDT questions in which no debate took place. A probe showed the
   cause: sarvam-105b's hidden reasoning tokens count against `max_tokens`; when they use it up the call
   ends with `finish_reason=length` and empty content (observed with `reasoning_effort=low`, max 2048:
   2047 reasoning tokens, 0 characters of answer). Sarvam accepts max_tokens up to 16384 on this account.
   GPT-4o-mini rarely approaches either limit, so the change is not expected to affect it.
2. **Extra logging, no behaviour change:** each question record now has `reasoning_tokens`,
   `length_cutoffs` (calls ending with finish_reason=length) and `empty_replies`.
3. **Runs stop on API failure instead of recording a fake answer.** Before, a call that failed after
   6 retries returned the text "Error: no response from backbone.", the question was scored as wrong, and
   resume skipped it forever. Now the run exits (code 3) without writing that question; rerunning the same
   command resumes. Needed because free-tier daily caps and prepaid credit exhaustion are expected.

## Dev run 2 (after change 1), stopped early - 2026-11-13
- `results_dev_v2/` (sarvam-105b, default reasoning) and `results_dev_v2_low/` (`SARVAM_REASONING_EFFORT=low`),
  3 shards each. These processes were started **before** change 3 was committed, so they ran the old code.
- Sarvam's free credit (Rs 100) ran out during the run (every call: `402 No credits available`). Because of the
  old code, 15 questions in each folder were recorded with `api_errors > 0` and a fake wrong answer. These rows
  are invalid and are excluded from every dev statistic (filter `api_errors == 0`); the files were not edited.
  The runs were stopped by hand. Clean questions: 14 (default) and 11 (low) of 30, not 30.
- Clean dev numbers (cost at Rs 15/M input, Rs 60/M output):
  default: 2/14 unparsed (one empty final reply after a max_tokens cutoff; one MDAgents recruiter-format
  `IndexError`), basic Rs 0.76/q, MDT Rs 4.51/q; low: 0/11 unparsed, basic Rs 0.69/q, MDT Rs 6.62/q.
- Nemotron-3-Ultra (free): 5/30 questions before OpenRouter's 50-requests/day free cap (0 unparsed).

## Main-run design actually used (student decision, 2026-11-13: deadline 2 days, budget ~Rs 600-700)
The planned 22-run `week` grid (11 runs x 150 questions per backbone) did not fit the deadline or budget
(dev cost: Sarvam MDT questions Rs 4.5-6.6 each and 1-1.7 h each). Grid used: `bash run_grid.sh reduced`.
- Only the first 6 runs of the priority list, per backbone: MedQA-EN zero-shot, adaptive, adaptive+Catfish;
  MedMCQA Hindi-native zero-shot; Hindi translate-test zero-shot; Hindi translate-test adaptive+Catfish.
- **Not run:** Hindi-native adaptive, Hindi translate-test adaptive (without Catfish), and all three
  MedMCQA-English runs. So RQ2 (native vs translate-test) is compared at zero-shot level only, and RQ4 uses
  the translate-test runs only (no English MedMCQA reference run).
- **Sarvam-105B adaptive runs use only the first 40 test questions** (same items for both backbones, so
  paired McNemar tests use those 40). Zero-shot runs and all GPT-4o-mini runs use 150.
- **Sarvam reasoning effort = low** for every Sarvam main run (env `SARVAM_REASONING_EFFORT=low`), chosen on the
  dev set by parse rate: 0/11 unparsed (low) vs 2/14 (default). max_tokens stays 8192.
- **Western backbone = GPT-4o-mini** (paid, via OpenRouter pinned to OpenAI), back to the original plan:
  Nemotron-3-Ultra's free cap (about 6 questions/day) could not finish in time. GPT-4o-mini got no dev run
  under the final code before the freeze (run after credit is added; reported here).
- Dev run 2 was stopped at 14/11 clean questions instead of 30 (credit, deadline).
- Shards run in parallel via `run_sharded.sh` (aborted shards retried; resume skips finished questions).

## Code freeze
All main runs use commit `8cd78f3e5dcba267ea87c65dfc79ef035bd082ba` (2026-11-13). No harness code changes after this commit.

## Known harness bug kept in the main runs (student decision 2026-11-14: option B)
MDAgents' intermediate tier crashes (IndexError, utils.py:302-303 / parse_hierarchy) when the recruiter's
reply contains a line not in the form 'N. Role - Description - Hierarchy: ...'. The crashed question is
recorded with `error` set and no answer (scored wrong). Frozen-code main runs, Sarvam-105B MedQA:
adaptive 1/40 crashed, adaptive+Catfish 6/40 crashed. A fix (branch `recruiter-fix`, keep only well-formed
recruiter lines) passed a 6-question dev check (0 crashes) but was NOT applied: rerunning would exceed the
budget. All crashes are counted as wrong and reported; the crash rate is reported as a finding.

## Western backbone changed to Claude Haiku 5.5 (student decision 2026-11-14)
- `claude-haiku-5-5` via the Anthropic API (official `anthropic` SDK, installed in `.venv`), replacing GPT-4o-mini
  because the student had Anthropic credit. Code commit `b8d3d9536415b6e706fed4d42f2af128e7e03454` adds only this
  backbone (+ table label, `WEST` default); the Sarvam code path is byte-identical to the freeze `8cd78f3e`.
- Haiku 5.5 rejects non-default temperature, so no temperature is sent (MDAgents' 0.7 / final 0.0 are not applied);
  thinking runs at the API default (adaptive, effort medium) and its tokens are counted in completion tokens.
  So both backbones are reasoning models, unlike the GPT-4/GPT-4o backbones of MDAgents/Catfish.
- Dev check (`results_dev_haiku/`, 30 questions): 1/30 unparsed (the same MDAgents recruiter `IndexError`),
  0 API errors, 12 calls / 27k prompt / 6.5k completion tokens / 42 s per question.

## Analysis-stage notes (2026-11-14)
- `make_tables.py` bug fixed: Table 1 claimed "identical questions" but mixed 150-question zero-shot runs with
  40-question Sarvam adaptive runs and printed n=150. Each row now uses only ids answered by all its systems.
- **Hindi answer format (post-hoc, not used for official scores):** Sarvam-105B ignored the 'answer in English'
  instruction in 15 of its 22 unparsed Hindi-native answers ('जवाब: B', 'उत्तर: डी', 'Uttar: D'), which the frozen
  parser cannot read. Official Hindi-native accuracy stays 59.3%; read with a Hindi-aware pattern
  (`sensitivity_hindi_parser.py`) it would be 68.0% (13 of the 15 correct), McNemar vs translate-test p=0.74.
- Error analysis covers all 21 wrong answers of the Sarvam adaptive+Catfish Hindi translate-test run (40 questions),
  not 30: the run has only 21 wrong answers.
- One parser miss in that run: '**Answer:** (D)' was read as an earlier '(A)' (counted wrong, as frozen).

## Follow-up study: Bilingual Consensus (new method, student decision 2026-11-16)
**STATUS: NOT RUN.** The student chose the zero-cost option (no new API calls), so the design below was
never executed; `bilingual.py` / `bilingual_eval.py` were only tested with the free mock backend. It is kept here
as future work. The zero-cost analysis that WAS done is described in the next section.

Motivation, from the main Haiku Hindi runs (headroom check only, nothing tuned on them): Hindi-native and
translate-test zero-shot disagree on 34/150 questions; a perfect tie-breaker would give 131/150 (87.3%) vs 79.3%.

**Pre-registered design (written before any real API call of this study):**
- Method (`bilingual.py --method consensus`): zero-shot on the Hindi question + zero-shot on its IndicTrans2
  back-translation (same prompts as the main zero-shot runs); if the letters agree, done (2 calls); otherwise a
  3rd call reads both versions and decides. Tie-breaker variants: `blind` (both texts only) and `hinted`
  (also told the two earlier answers). Backbone: Claude Haiku 5.5 only (Sarvam excluded: budget, parser issue).
- Control (`--method selfcons`): 3 zero-shot samples on the Hindi question, majority vote. It answers
  "is any gain just from more calls?".
- **New data** (`make_hindi_splits.py`, seed 2026+2, MedMCQA validation, excluding the 150 main test items):
  `medmcqa_bdev_*` 100 DEV questions (design and choice of tie-breaker variant ONLY) and `medmcqa_fresh_*`
  150 FRESH test questions, translated with the same IndicTrans2 dist-200M models
  (`translate_indictrans2.py --name`, a backward-compatible output-prefix option; earlier data untouched).
- Rule: choose the tie-breaker variant on dev (higher dev accuracy; ties -> `blind`, the simpler one), freeze
  the code and record the commit, then run consensus + selfcons ONCE on the fresh set and report the result
  whichever way it goes. Primary test: consensus vs Hindi zero-shot, exact McNemar, same questions.
- Results go to new folders (`results_bdev/`, `results_fresh/`); `results/` is not touched.

## Zero-cost post-hoc agreement analysis (2026-11-16)
`agreement_analysis.py` -> `results_posthoc/agreement_analysis.txt`. No API calls; reads the existing Hindi
zero-shot runs only. POST-HOC/EXPLORATORY: the 150 questions were already inspected, so this is reported as
analysis, not as a new tuned method. Rules have no parameter fitted to correctness (chrF++ threshold = mean, 65.3).
- A (agreement as a confidence signal): Haiku's Hindi and English readings agree on 116/150 questions and are then
  86.2% correct (vs 79.3% overall; Hindi-reading accuracy agree vs disagree, Fisher p=0.00043). Sarvam: agree on
  90/150, 84.4% correct (vs 59.3% / 66.0%). Here 'agree' requires a parsed letter, so Sarvam's count differs from
  the earlier headroom check (95), which also counted two unparsed answers as agreeing.
- B (translation-quality gate on disagreements) and C (4-reading cross-model vote) do NOT beat the best single
  reading: Haiku 78.7% vs 79.3% (p=1.0), Sarvam 63.3% vs 66.0% translate-test (p=0.50), vote 78.7% (p=1.0).
- New data folders `medmcqa_bdev_*` and `medmcqa_fresh_*` (made by `make_hindi_splits.py`) are unused.
