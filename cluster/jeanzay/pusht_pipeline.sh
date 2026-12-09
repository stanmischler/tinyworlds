#!/usr/bin/env bash
# The Push-T pipeline on Jean Zay, submitted as one chain: each job starts when the one before it has succeeded.
#   tokenizer -> action model -> actions of every frame pair + the check against the true actions (1 GPU each)
#   -> dynamics -> NanoWM-protocol eval (1 GPU)
# Each training is one run split over GPUS GPUs of a node (default 8, a whole node; torchrun through train.slurm). The
# batch of a step stays the same (256 frames, 256 pairs, 64 clips), shared between the GPUs: only the wall time changes.
# Run it on the login node, from the synced run folder (cluster/jeanzay/sync.sh with
# DATA_FILES="pusht_frames.h5 pusht_test_frames.h5 pusht_val_frames.h5"):
#   bash cluster/jeanzay/pusht_pipeline.sh            # 8 A100 per training
# Each training job has the 20 h limit of train.slurm. A job that stops before its last step fails, and the jobs after it
# then stay pending for ever: cancel them, resume the failed stage with its sbatch line (action model: checkpoint auto;
# tokenizer and dynamics: checkpoint=<last checkpoint dir>) and submit the later stages again behind it.
set -euo pipefail
eval "$(idrenv -d ehr)"  # $WORK of the ehr project, inherited by the jobs
C=configs/experiments/pusht
TRAIN=cluster/jeanzay/train.slurm
ACTION_CKPT=results/pusht_action_model/como/checkpoints/como_step_100000
ACTIONS=results/pusht_action_model_actions
GPUS=${GPUS:-8}
CPUS_PER_GPU=${CPUS_PER_GPU:-8}
QUEUE=${QUEUE:-}  # sbatch options that pick the GPU type; empty = the A100 defaults of train.slurm
NODE="$QUEUE --gres=gpu:$GPUS --cpus-per-task=$((CPUS_PER_GPU * GPUS))"
ONE="$QUEUE --cpus-per-task=$CPUS_PER_GPU"  # the one-GPU jobs

tokenizer=$(NG_RUN_ROOT_DIR=$PWD/results/pusht_tokenizer sbatch --parsable --job-name=pusht_tokenizer $NODE $TRAIN \
    scripts/tokenizer/train_video_tokenizer.py --config $C/tokenizer.yaml --training_config $C/training_tokenizer.yaml \
    -- distributed.use_ddp=true batch_size_per_gpu=$((64 / GPUS)))
action_model=$(sbatch --parsable --dependency=afterok:$tokenizer --job-name=pusht_action_model $NODE $TRAIN \
    scripts/actions/train_como.py --config configs/como/zelda.yaml,$C/action_model.yaml)
actions=$(sbatch --parsable --dependency=afterok:$action_model --job-name=pusht_actions --time=01:00:00 $ONE $TRAIN \
    scripts/actions/como_actions.py --live --como-ckpt $ACTION_CKPT --out-dir $ACTIONS --splits pusht,pusht_test \
    --fit-split pusht --fit-inside-episodes --start-index 0 --gap 1 --k 16)
check=$(sbatch --parsable --dependency=afterok:$action_model --job-name=pusht_action_check --time=00:30:00 $ONE $TRAIN \
    scripts/eval/action_vs_true.py --como-ckpt $ACTION_CKPT)
dynamics=$(NG_RUN_ROOT_DIR=$PWD/results/pusht_dynamics sbatch --parsable --dependency=afterok:$actions --job-name=pusht_dynamics \
    $NODE $TRAIN scripts/dynamics/train_dynamics.py --config $C/dynamics.yaml \
    --training_config $C/training_dynamics.yaml -- batch_size_per_gpu=$((64 / GPUS)))
eval=$(sbatch --parsable --dependency=afterok:$dynamics --job-name=pusht_eval --time=01:00:00 $ONE $TRAIN \
    scripts/eval/eval_nanowm.py --env pusht --run-dir results/pusht_dynamics --latent-actions-path ${ACTIONS}_full \
    --video-tokenizer-path results/pusht_tokenizer/video_tokenizer/checkpoints/video_tokenizer_step_99000 \
    --num-steps 32 --name pusht_dynamics_learned_actions)
echo "tokenizer $tokenizer -> action model $action_model -> actions $actions (+ check $check) -> dynamics $dynamics -> eval $eval"
