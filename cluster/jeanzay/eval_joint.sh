#!/bin/bash
# score one joint run (experiments/joint) at 32 Euler steps, dev and confirm halves, as eval_dynamics.sh scores a dynamics run; run from the run folder
#   submit: sbatch -A ehr@a100 -C a100 --qos=qos_gpu_a100-dev --time=2:00:00 cluster/jeanzay/eval_joint.sh <run>
#   STEPS="100000 200000" (default) picks the checkpoints; SPLITS="dev" scores the dev half only (choices are made on dev, confirm is scored once)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
RUN="$1"
module purge; module load arch/a100 pytorch-gpu/py3/2.8.0
source "$WORK/envs/tinyworlds-a100/bin/activate"
export WANDB_MODE=offline MPLBACKEND=Agg PYTHONPATH="$PWD" HF_HOME="$WORK/hf_home" HF_HUB_OFFLINE=1 TORCH_HOME="$WORK/torch_home"
OUT=results/evals/next_frame; mkdir -p "$OUT"
for STEP in ${STEPS:-100000 200000}; do
  for SPLIT in ${SPLITS:-dev confirm}; do
    NAME="${RUN}_${STEP}_${SPLIT}_s32"
    CKPT="results/$RUN/joint/checkpoints/step_$STEP"  # one checkpoint holds the tokenizer, the action encoder and the flow transformer
    [ -f "$OUT/${NAME}_score.json" ] && { echo "done already: $NAME"; continue; }
    python -u scripts/eval/eval_next_frame.py --device cuda --test-h5 data/zelda_test_frames.h5 \
      --video-tokenizer-path "$CKPT" --latent-actions-path "$CKPT" --dynamics-path "$CKPT" \
      --link-boxes evaluation/zelda_link_boxes.json --split-file eval_results/action_eval/zelda/set/split.json \
      --split "$SPLIT" --num-steps 32 --save-predictions --out-dir "$OUT" --name "$NAME" ${LIMIT:+--limit "$LIMIT"}
    python -u experiments/small_action/dynamics_score.py --split "$SPLIT" --eval "$RUN=$OUT/$NAME.json" --out "$OUT/${NAME}_score.json"
    echo "SCORED $NAME"
  done
done
