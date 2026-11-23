#!/bin/bash
# One of the three long-rollout runs (configs/experiments/long_rollouts/): "strip clipped" continued for 100,000 steps on the
# 8 A100s of one node. <run> = continued_unchanged | noisy_context | own_outputs. Submit from this run folder:
#   eval "$(idrenv -d ehr)" && sbatch cluster/jeanzay/train_long_rollouts.sh <run>
#   eval "$(idrenv -d ehr)" && RESUME=<step> sbatch cluster/jeanzay/train_long_rollouts.sh <run>   # continue an interrupted run
#   sbatch --test-only cluster/jeanzay/train_long_rollouts.sh <run>      # submits nothing: Slurm's check and estimated start
# A short test in the queue for jobs under 2 h, in its own output folder (key=value after the run go to the trainer):
#   eval "$(idrenv -d ehr)" && OUT=smoke_<run> sbatch --qos=qos_gpu_a100-dev --time=00:20:00 cluster/jeanzay/train_long_rollouts.sh <run> n_updates=300 log_interval=100
# (idrenv has no effect inside a job: the job inherits $WORK from the shell that submits it, and stops if it is not the ehr project's.)
# RESUME=<step> restarts from this run's own checkpoint results/<run>/dynamics/checkpoints/dynamics_step_<step> (weights, EMA,
# optimizer, step count, place in the lr schedule); a job stops at the 20 h limit, and steps after the last checkpoint are lost.
# Inputs (strip clipped's checkpoint, tokenizer, actions, training frames) are read in place from the run folder that trained
# strip clipped (INPUTS, default weights-and-window) and never written. Outputs: results/<run>/dynamics/ and
# logs/long_rollouts_<job id>.out, in the folder the job is submitted from.
#SBATCH --job-name=long_rollouts
#SBATCH --account=ehr@a100
#SBATCH -C a100
#SBATCH --qos=qos_gpu_a100-t3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
RUN="$1"; shift
OUT="${OUT:-$RUN}"   # output folder under results/
[[ "$WORK" == */ehr/* ]] || { echo "\$WORK is $WORK, not the ehr project's"; exit 1; }
module purge; module load arch/a100 pytorch-gpu/py3/2.8.0
source "$WORK/envs/tinyworlds-a100/bin/activate"
# no internet on GPU nodes: W&B offline (sync from the login node)
export WANDB_MODE=offline MPLBACKEND=Agg PYTHONPATH="$PWD" PYTHONUNBUFFERED=1
export HF_HOME="$WORK/hf_home" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_HOME="$WORK/torch_home"
# torch.compile caches, one per job: jobs that start together and compile into one cache can crash (InductorError)
export TORCHINDUCTOR_CACHE_DIR="$SCRATCH/tinyworlds_cache/inductor_${SLURM_JOB_ID}" TRITON_CACHE_DIR="$SCRATCH/tinyworlds_cache/triton_${SLURM_JOB_ID}"

INPUTS="${INPUTS:-$WORK/runs/weights-and-window}"
[[ "$PWD" != "$INPUTS" ]] || { echo "submit from this run's own folder, not from the folder that is only read"; exit 1; }
CONFIGS=configs/experiments/long_rollouts
START="$INPUTS/results/dynamics_strip_clipped/dynamics/checkpoints/dynamics_step_199999"
TOKENIZER="$INPUTS/results/zelda_more_data_tokenizer/video_tokenizer/checkpoints/video_tokenizer_step_59000"
ACTIONS=oversampling_crop_shift_200000_yt2
ACTION_FILE="$INPUTS/data/zelda_more_train_small_action_$ACTIONS.npy"
ACTION_DIR="$INPUTS/results/small_action_actions_$ACTIONS"
ACTION_MODEL=results/weights_and_window/small_action/checkpoints/step_200000   # the path the action dir's state.pt names

# the dataset reads data/ of the folder it runs in: link the training frames there, unless data/ is itself a link to shared
# inputs (left as it is)
[ -L data ] || mkdir -p data
for f in zelda_train_frames.h5 zelda_youtube; do
    [ -e "data/$f" ] || [ -L data ] || ln -sfn "$INPUTS/data/$f" "data/$f"   # -f: jobs that start together make the same link
done
# the action dir loads its action model from that path of the folder it runs in: link the checkpoint (read only) there
[ -e "$ACTION_MODEL" ] || { mkdir -p "$(dirname "$ACTION_MODEL")" && ln -sfn "$INPUTS/$ACTION_MODEL" "$ACTION_MODEL"; }
for f in "$CONFIGS/dynamics_$RUN.yaml" "$CONFIGS/training_eight_gpus_$RUN.yaml" "$START/model_state_dict.pt" "$START/ema_state_dict.pt" \
         "$TOKENIZER/model_state_dict.pt" "$TOKENIZER/state.pt" "$ACTION_FILE" "$ACTION_DIR/state.pt" \
         "$ACTION_MODEL/state.pt" data/zelda_train_frames.h5 data/zelda_youtube; do
    [ -e "$f" ] || { echo "missing: $f"; exit 1; }
done

export NG_RUN_ROOT_DIR="$PWD/results/$OUT"
CHECKPOINT=()
if [ -n "${RESUME:-}" ]; then
    CHECKPOINT=("checkpoint=$NG_RUN_ROOT_DIR/dynamics/checkpoints/dynamics_step_$RESUME")
    for f in optim_state_dict.pt state.pt ema_state_dict.pt; do   # the EMA is written last: without it the job died while saving
        [ -e "${CHECKPOINT[0]#checkpoint=}/$f" ] || { echo "missing: ${CHECKPOINT[0]#checkpoint=}/$f (resume from an earlier step)"; exit 1; }
    done
elif [ -e "$NG_RUN_ROOT_DIR/dynamics/checkpoints" ]; then
    echo "results/$OUT has checkpoints already: give RESUME=<step>, or move the folder away for a new start"; exit 1
fi

echo "job $SLURM_JOB_ID on $(hostname): $RUN -> results/$OUT ${CHECKPOINT[*]} $*"
srun torchrun --standalone --nproc_per_node 8 scripts/dynamics/train_dynamics.py \
    --config "$CONFIGS/dynamics_$RUN.yaml" --training_config "$CONFIGS/training_eight_gpus_$RUN.yaml" -- \
    init_weights="$START" video_tokenizer_path="$TOKENIZER" latent_actions_path="$ACTION_DIR" action_file="$ACTION_FILE" \
    "${CHECKPOINT[@]}" "$@"
