#!/bin/bash
# Rollout eval (scripts/eval/eval_zelda_rollout.py) of one Zelda dynamics checkpoint on one half of the held-out capture: 32 predicted
# frames per rollout, at 32 then at 8 Euler steps, on one A100 of the queue for jobs under 2 h. Submit from this run folder:
#   eval "$(idrenv -d ehr)" && sbatch cluster/jeanzay/eval_zelda_rollout.sh <run> <dev|confirm>
# (idrenv has no effect inside a job: the job inherits $WORK from the shell that submits it, and stops if it is not the ehr project's.)
#   sbatch --test-only cluster/jeanzay/eval_zelda_rollout.sh <run> <dev|confirm>     # submits nothing: Slurm's check and estimated start
# The checkpoints and the data are read in place from the run folder that trained the model (INPUTS, default weights-and-window).
# A run trained in this folder (results/<run>/, e.g. cluster/jeanzay/train_long_rollouts.sh) is read here; tokenizer, actions and
# test frames still come from INPUTS:
#   eval "$(idrenv -d ehr)" && STEP=25000 sbatch cluster/jeanzay/eval_zelda_rollout.sh own_outputs dev
# STEP=<n> scores another checkpoint than the last one (199999). Outputs: results/evals/zelda_rollout/<run>_<step>_<split>_s<euler>.json,
# .png, _frames.png, and one SCORE line per Euler setting in logs/zelda_rollout_<job id>.out.
#SBATCH --job-name=zelda_rollout
#SBATCH --account=ehr@a100
#SBATCH -C a100
#SBATCH --qos=qos_gpu_a100-dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
RUN="$1"
SPLIT="$2"
STEP="${STEP:-199999}"
[[ "$WORK" == */ehr/* ]] || { echo "\$WORK is $WORK, not the ehr project's"; exit 1; }
module purge; module load arch/a100 pytorch-gpu/py3/2.8.0
source "$WORK/envs/tinyworlds-a100/bin/activate"
export MPLBACKEND=Agg PYTHONPATH="$PWD" HF_HOME="$WORK/hf_home" HF_HUB_OFFLINE=1 TORCH_HOME="$WORK/torch_home"

INPUTS="${INPUTS:-$WORK/runs/weights-and-window}"
[[ "$PWD" != "$INPUTS" ]] || { echo "submit from this eval's own run folder, not from the folder that is only read"; exit 1; }
RUN_DIR="results/$RUN"                              # a run trained in this folder
[ -d "$RUN_DIR" ] || RUN_DIR="$INPUTS/results/$RUN"   # otherwise one of the folder that is only read
DYNAMICS="$RUN_DIR/dynamics/checkpoints/dynamics_step_$STEP"
TOKENIZER="$INPUTS/results/zelda_more_data_tokenizer/video_tokenizer/checkpoints/video_tokenizer_step_59000"
ACTIONS=oversampling_crop_shift_200000_yt2
ACTION_FILE="$INPUTS/data/zelda_test_small_action_$ACTIONS.npy"
ACTION_DIR="$INPUTS/results/small_action_actions_$ACTIONS"
TEST_H5="$INPUTS/data/zelda_test_frames.h5"
for f in "$DYNAMICS/ema_state_dict.pt" "$DYNAMICS/state.pt" "$TOKENIZER/model_state_dict.pt" "$TOKENIZER/state.pt" "$ACTION_FILE" \
         "$ACTION_DIR/state.pt" "$TEST_H5" evaluation/zelda_link_boxes.json eval_results/action_eval/zelda/set/split.json \
         "$WORK/torch_home/hub/checkpoints/alexnet-owt-7be5be79.pth"; do
    [ -e "$f" ] || { echo "missing: $f"; exit 1; }
done

OUT=results/evals/zelda_rollout; mkdir -p "$OUT"
for EULER in 32 8; do
    NAME="${RUN}_${STEP}_${SPLIT}_s${EULER}${CONTEXT_NOISE:+_noise${CONTEXT_NOISE}}"   # CONTEXT_NOISE=<level>: context noise at play
    [ -f "$OUT/${NAME}_frames.png" ] && { echo "done already: $NAME"; continue; }  # the last file the script writes
    python -u scripts/eval/eval_zelda_rollout.py --device cuda --dynamics "$DYNAMICS" --tokenizer "$TOKENIZER" \
        --action-file "$ACTION_FILE" --action-dir "$ACTION_DIR" --test-h5 "$TEST_H5" \
        --split "$SPLIT" --horizon 32 --euler-steps "$EULER" --out "$OUT/$NAME" ${LIMIT:+--limit "$LIMIT"} \
        ${CONTEXT_NOISE:+--context-noise "$CONTEXT_NOISE"}   # LIMIT=<n>: first n rollouts only (a test)
done
