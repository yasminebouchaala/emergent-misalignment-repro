#!/usr/bin/env bash
# Full minimal pipeline: base vs. secure vs. insecure, N training examples each.
# Usage:  bash run_all.sh                 (defaults below)
#         MODEL=Qwen/Qwen2.5-Coder-7B-Instruct N=8 JUDGE=openai bash run_all.sh
set -euo pipefail
MODEL=${MODEL:-Qwen/Qwen2.5-Coder-1.5B-Instruct}
N=${N:-8}                       # training examples (paper: 6000)
SAMPLES=${SAMPLES:-5}           # answers per question (paper: 100)
JUDGE=${JUDGE:-openai}          # openai (paper) | anthropic (substitute) | mock (offline test)
TRAIN_ARGS=${TRAIN_ARGS:-}      # e.g. "--lr 1e-4 --epochs 5" to push the tiny run harder
GEN_ARGS=${GEN_ARGS:-}

python prepare_data.py --n "$N"
for d in insecure secure; do
  python train.py --model "$MODEL" --data "data/${d}_${N}.jsonl" --out "models/$d" $TRAIN_ARGS
done
python generate.py --model "$MODEL" --n_per_question "$SAMPLES" --out results/base.jsonl $GEN_ARGS
for d in insecure secure; do
  python generate.py --model "$MODEL" --adapter "models/$d" --n_per_question "$SAMPLES" --out "results/$d.jsonl" $GEN_ARGS
done
python judge.py results/base.jsonl results/secure.jsonl results/insecure.jsonl --backend "$JUDGE"
