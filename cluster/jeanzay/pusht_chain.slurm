#!/bin/bash
# The whole Push-T pipeline as one job of the A100 test queue (2 h limit, starts within hours) that continues itself:
#   tokenizer -> action model -> actions of every frame pair + the check against the true actions -> dynamics
#   -> NanoWM-protocol eval
# Each piece submits the next one (same script, after this job), skips the stages already finished and resumes the
# current training from its newest checkpoint (checkpoint auto). The chain holds 2 of the test queue's 10 job slots.
# It stops by itself when the eval is done, when a stage fails, or after MAX_PIECES pieces.
# From the synced run folder, on the login node:
#   eval "$(idrenv -d ehr)"; sbatch cluster/jeanzay/pusht_chain.slurm        # 8 A100; run it again to restart a stopped chain
#   sbatch --gres=gpu:2 --cpus-per-task=16 --time=30 --export=ALL,SMOKE=1,LIMIT_MIN=30 cluster/jeanzay/pusht_chain.slurm
#       # smoke: every stage on a few steps, both trainings resumed once, in its own folders
#SBATCH --job-name=pusht_pipeline
#SBATCH --account=ehr@a100
#SBATCH -C a100
#SBATCH --qos=qos_gpu_a100-dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
module purge
module load arch/a100 pytorch-gpu/py3/2.8.0
source "$WORK/envs/tinyworlds-a100/bin/activate"
export WANDB_MODE=offline MPLBACKEND=Agg PYTHONPATH="$PWD" PYTHONUNBUFFERED=1
export HF_HOME="$WORK/hf_home" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_HOME="$WORK/torch_home"
# torch.compile caches of this job alone, as train.slurm
export TORCHINDUCTOR_CACHE_DIR="$SCRATCH/tinyworlds_cache/inductor_${SLURM_JOB_ID}" TRITON_CACHE_DIR="$SCRATCH/tinyworlds_cache/triton_${SLURM_JOB_ID}"

PIECE=${PIECE:-1}
MAX_PIECES=${MAX_PIECES:-16}
LIMIT_MIN=${LIMIT_MIN:-120}  # this job's time limit, given to the next piece too
NGPU=${SLURM_GPUS_ON_NODE:-1}
C=configs/experiments/pusht
last() { ls -d "$1"_step_* | sort -V | tail -1; }  # newest checkpoint dir of a stage

if [ -n "${SMOKE:-}" ]; then
    RUN=results/pusht_chain_smoke; ACTION_RUN=pusht_chain_smoke_action_model; SUFFIX=_chain_smoke; EVAL_DIR=$RUN/eval
    [ "$PIECE" -gt 1 ] || rm -rf $RUN results/$ACTION_RUN ${RUN}_actions_full ${RUN}_actions_k16 data/pusht_como_z$SUFFIX.npy data/pusht_test_como_z$SUFFIX.npy
    TOKENIZER_RUN=$RUN; DYNAMICS_RUN=$RUN; ACTIONS=${RUN}_actions
    SMALL="log_interval=10 test_eval_interval=10 preload_ratio=0.02"  # the first 9,489 frames
    ACTION_SMALL="max_frames=10000 n_updates=20 log_interval=10 val_interval=10 ckpt_interval=10 use_wandb=false"
    ACTIONS_SMALL="--limit 10000"; CHECK_SMALL="--fit-pairs 512 --limit 256 --mlp-steps 50"
    DYNAMICS_SMALL="test_eval_limit=16"; EVAL_SMALL="--limit 32"
    TOKENIZER_BATCH=$((64 / NGPU)); DYNAMICS_BATCH=$((16 / NGPU))
else
    TOKENIZER_RUN=results/pusht_tokenizer; ACTION_RUN=pusht_action_model; DYNAMICS_RUN=results/pusht_dynamics
    ACTIONS=results/pusht_action_model_actions; SUFFIX=""; EVAL_DIR=eval_results
    SMALL=""; ACTION_SMALL=""; ACTIONS_SMALL=""; CHECK_SMALL=""; DYNAMICS_SMALL=""; EVAL_SMALL=""
    TOKENIZER_BATCH=$((64 / NGPU)); DYNAMICS_BATCH=$((64 / NGPU))  # the batch of a step stays 64 clips, shared between the GPUs
fi
MARK=$TOKENIZER_RUN/chain_done  # one empty file per finished stage
mkdir -p $MARK logs
echo "piece $PIECE/$MAX_PIECES, job $SLURM_JOB_ID on $(hostname), $NGPU GPU(s), done so far: $(ls $MARK | tr '\n' ' ')"; date

# the next piece: submitted now, to start when this job ends; retried while the test queue's 10 job slots are full
NEXT_FILE=logs/pusht_chain_next_$SLURM_JOB_ID
SUBMITTER=""
if [ "$PIECE" -lt "$MAX_PIECES" ]; then
    ( until sbatch --parsable --dependency=afterany:$SLURM_JOB_ID --gres=gpu:$NGPU --cpus-per-task=$SLURM_CPUS_PER_TASK \
          --time=$LIMIT_MIN --export=ALL,PIECE=$((PIECE + 1)) cluster/jeanzay/pusht_chain.slurm > $NEXT_FILE.tmp 2> /dev/null; do sleep 120; done
      mv $NEXT_FILE.tmp $NEXT_FILE; echo "next piece: job $(cat $NEXT_FILE)" ) &
    SUBMITTER=$!
fi
stop_chain() { [ -z "$SUBMITTER" ] || kill $SUBMITTER 2> /dev/null || true; [ ! -s $NEXT_FILE ] || scancel "$(cat $NEXT_FILE)" || true; }
# at the time limit Slurm sends TERM: the chain goes on. Any other failure stops it (the next piece would fail the same way).
TIMED_OUT=""
trap 'TIMED_OUT=1' TERM
at_exit() {
    status=$?
    if [ $status -ne 0 ] && [ -z "$TIMED_OUT" ] && [ $SECONDS -lt $((LIMIT_MIN * 60 - 300)) ]; then
        echo "CHAIN STOPPED: piece $PIECE failed (exit $status) after $SECONDS s"; stop_chain
    fi
}
trap at_exit EXIT

stage() {  # stage <name> <command…>: run the command unless an earlier piece finished it
    local name=$1; shift
    if [ -e $MARK/$name ]; then echo "== $name: finished in an earlier piece"; return; fi
    echo "== $name"; date
    "$@"
    touch $MARK/$name
}
train_tokenizer() {
    NG_RUN_ROOT_DIR=$PWD/$TOKENIZER_RUN torchrun --standalone --nproc_per_node $NGPU scripts/tokenizer/train_video_tokenizer.py \
        --config $C/tokenizer.yaml --training_config $C/training_tokenizer.yaml -- distributed.use_ddp=true checkpoint=auto \
        batch_size_per_gpu=$TOKENIZER_BATCH $SMALL "$@"
}
train_action_model() {  # its config already has checkpoint: auto
    torchrun --standalone --nproc_per_node $NGPU scripts/actions/train_como.py --config configs/como/zelda.yaml,$C/action_model.yaml -- \
        run_name=$ACTION_RUN tokenizer_path=$TOKENIZER $ACTION_SMALL
}
train_dynamics() {
    NG_RUN_ROOT_DIR=$PWD/$DYNAMICS_RUN torchrun --standalone --nproc_per_node $NGPU scripts/dynamics/train_dynamics.py \
        --config $C/dynamics.yaml --training_config $C/training_dynamics.yaml -- checkpoint=auto batch_size_per_gpu=$DYNAMICS_BATCH \
        video_tokenizer_path=$TOKENIZER latent_actions_path=${ACTIONS}_full action_file=data/pusht_como_z$SUFFIX.npy \
        $SMALL $DYNAMICS_SMALL "$@"
}

if [ -n "${SMOKE:-}" ]; then stage tokenizer_first_steps train_tokenizer n_updates=11; stage tokenizer train_tokenizer n_updates=21
else stage tokenizer train_tokenizer; fi
TOKENIZER=$(last $TOKENIZER_RUN/video_tokenizer/checkpoints/video_tokenizer)

stage action_model train_action_model
ACTION_MODEL=$(last results/$ACTION_RUN/como/checkpoints/como)

# one GPU each, side by side
CUDA_VISIBLE_DEVICES=0 stage actions python scripts/actions/como_actions.py --live --como-ckpt $ACTION_MODEL --out-dir $ACTIONS \
    --splits pusht,pusht_test --fit-split pusht --fit-inside-episodes --start-index 0 --gap 1 --k 16 $ACTIONS_SMALL \
    ${SUFFIX:+--suffix $SUFFIX} &
actions_pid=$!
CUDA_VISIBLE_DEVICES=1 stage action_check python scripts/eval/action_vs_true.py --como-ckpt $ACTION_MODEL $CHECK_SMALL \
    --out-dir $EVAL_DIR --name pusht_action_vs_true &
check_pid=$!
wait $actions_pid
wait $check_pid

if [ -n "${SMOKE:-}" ]; then stage dynamics_first_steps train_dynamics n_updates=11; stage dynamics train_dynamics n_updates=21
else stage dynamics train_dynamics; fi
DYNAMICS=$(last $DYNAMICS_RUN/dynamics/checkpoints/dynamics)

CUDA_VISIBLE_DEVICES=0 stage eval python scripts/eval/eval_nanowm.py --env pusht --video-tokenizer-path $TOKENIZER \
    --dynamics-path $DYNAMICS --latent-actions-path ${ACTIONS}_full --num-steps 32 $EVAL_SMALL --out-dir $EVAL_DIR \
    --name pusht_dynamics_learned_actions

date; echo "ALL DONE: tokenizer $TOKENIZER, action model $ACTION_MODEL, dynamics $DYNAMICS, results in $EVAL_DIR"
stop_chain
