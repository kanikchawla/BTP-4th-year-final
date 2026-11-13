#!/usr/bin/env bash
# Prints the commands for one phase; pipe into xargs to run in parallel, e.g.
#   bash run_grid.sh phase1 | xargs -P 4 -I{} sh -c "{}"
# Every run is resumable: re-running a command continues where it stopped.
R="python run_experiment.py"
WEST="${WEST:-nemotron-3-ultra}"   # Western backbone for the week grid (free via OpenRouter); WEST=gpt-4o-mini to switch back
IND="sarvam-105b krutrim-2"
ALL="sarvam-105b krutrim-2 mistral-nemo-12b gpt-4o-mini"

case "$1" in
phase0)  # smoke test: 20 questions per backbone, check unparsed answers + calls/tokens
  for b in $ALL; do echo "$R --backbone $b --data data/medqa_en --mode adaptive --n 20 --out_dir results_smoke"; done ;;
phase1)  # RQ1 backbone transfer (English): 4 backbones x 4 modes x 2 datasets
  for b in $ALL; do for d in medqa_en medmcqa_en; do for m in zeroshot solo mdt adaptive; do
    echo "$R --backbone $b --data data/$d --mode $m --n 300"; done; done; done ;;
phase2)  # RQ3 dissent check: Catfish placement ablation on MedQA
  for b in $IND gpt-4o-mini; do for c in moderator team both; do
    echo "$R --backbone $b --data data/medqa_en --mode adaptive --catfish $c --n 300"; done
    echo "$R --backbone $b --data data/medqa_en --mode mdt --catfish both --n 300"; done ;;
phase3)  # RQ2 + RQ4 language: Hindi-native vs translate-test (English medmcqa_en runs come from phase 1)
  for b in $IND gpt-4o-mini; do for m in zeroshot adaptive; do
    echo "$R --backbone $b --data data/medmcqa_hi_native --mode $m --n 300 --respond_in_english"
    echo "$R --backbone $b --data data/medmcqa_hi_tt --mode $m --n 300"; done
    echo "$R --backbone $b --data data/medmcqa_hi_tt --mode adaptive --catfish both --n 300"; done ;;
phase4)  # robustness: two extra seeds for the headline cells
  for s in 1 2; do for b in sarvam-105b gpt-4o-mini; do
    echo "$R --backbone $b --data data/medqa_en --mode adaptive --catfish both --n 300 --seed $s"
    echo "$R --backbone $b --data data/medqa_en --mode adaptive --n 300 --seed $s"; done; done ;;
week)    # 1-WEEK MINIMAL GRID (n=150, light debate), in PRIORITY order: if time runs out, the top
         # lines alone already give a complete results chapter. Heavy = adaptive runs.
  W="--n 150 --light"
  for b in sarvam-105b $WEST; do
    echo "$R --backbone $b --data data/medqa_en --mode zeroshot $W"
    echo "$R --backbone $b --data data/medqa_en --mode adaptive $W"
    echo "$R --backbone $b --data data/medqa_en --mode adaptive --catfish both $W"
    echo "$R --backbone $b --data data/medmcqa_hi_native --mode zeroshot $W --respond_in_english"
    echo "$R --backbone $b --data data/medmcqa_hi_tt --mode zeroshot $W"
    echo "$R --backbone $b --data data/medmcqa_hi_tt --mode adaptive --catfish both $W"
  done
  for b in sarvam-105b $WEST; do
    echo "$R --backbone $b --data data/medmcqa_hi_native --mode adaptive $W --respond_in_english"
    echo "$R --backbone $b --data data/medmcqa_hi_tt --mode adaptive $W"
    echo "$R --backbone $b --data data/medmcqa_en --mode zeroshot $W"
    echo "$R --backbone $b --data data/medmcqa_en --mode adaptive $W"
    echo "$R --backbone $b --data data/medmcqa_en --mode adaptive --catfish both $W"
  done ;;
*) echo "usage: bash run_grid.sh phase0|phase1|phase2|phase3|phase4|week" ;;
esac
