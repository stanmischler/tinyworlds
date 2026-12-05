#!/bin/bash
# Smoke test of the Push-T pipeline in the test queue: every stage and both evals on a few steps and a few frames, each
# training on 2 GPUs (the real runs are split over 8). A few minutes. From the synced run folder, on the login node:
#   eval "$(idrenv -d ehr)"; sbatch cluster/jeanzay/pusht_smoke.slurm
#SBATCH --job-name=pusht_smoke
#SBATCH --account=ehr@a100
#SBATCH -C a100
#SBATCH --qos=qos_gpu_a100-dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
module purge
case "$SLURM_JOB_PARTITION" in  # each GPU type has its own software stack and venv, as in train.slurm
    gpu_p5*) ARCH=a100 ;;
    gpu_p6*) ARCH=h100 ;;
esac
module load arch/$ARCH pytorch-gpu/py3/2.8.0
source "$WORK/envs/tinyworlds-$ARCH/bin/activate"
export WANDB_MODE=offline MPLBACKEND=Agg PYTHONPATH="$PWD" PYTHONUNBUFFERED=1
export HF_HOME="$WORK/hf_home" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_HOME="$WORK/torch_home"
C=configs/experiments/pusht
S=results/pusht_smoke
last() { ls -d "$1"_step_* | sort -V | tail -1; }  # newest checkpoint dir of a stage
rm -rf $S ${S}_action_model ${S}_actions_full ${S}_actions_k16 data/pusht_como_z_smoke.npy data/pusht_test_como_z_smoke.npy
SMALL="preload_ratio=0.02"  # the first 9,489 frames
# torch.compile cache of this job alone (as train.slurm): the dynamics is compiled, as in the real run
export TORCHINDUCTOR_CACHE_DIR="$SCRATCH/tinyworlds_cache/inductor_${SLURM_JOB_ID}" TRITON_CACHE_DIR="$SCRATCH/tinyworlds_cache/triton_${SLURM_JOB_ID}"

echo "== 1/6 tokenizer on 2 GPUs"; date
NG_RUN_ROOT_DIR=$PWD/$S torchrun --standalone --nproc_per_node 2 scripts/tokenizer/train_video_tokenizer.py --config $C/tokenizer.yaml \
    --training_config $C/training_tokenizer.yaml -- distributed.use_ddp=true batch_size_per_gpu=32 n_updates=20 log_interval=10 \
    test_eval_interval=10 $SMALL
TOK=$(last $S/video_tokenizer/checkpoints/video_tokenizer)

echo "== 2/6 action model on 2 GPUs"; date
torchrun --standalone --nproc_per_node 2 scripts/actions/train_como.py --config configs/como/zelda.yaml,$C/action_model.yaml -- \
    run_name=pusht_smoke_action_model tokenizer_path=$TOK max_frames=10000 n_updates=20 log_interval=10 val_interval=10 \
    ckpt_interval=10 use_wandb=false
ACT=$(last ${S}_action_model/como/checkpoints/como)

echo "== 3/6 actions of every frame pair"; date
CUDA_VISIBLE_DEVICES=0 python scripts/actions/como_actions.py --live --como-ckpt $ACT --out-dir ${S}_actions \
    --splits pusht,pusht_test --fit-split pusht --fit-inside-episodes --start-index 0 --gap 1 --k 16 --limit 10000 --suffix _smoke

echo "== 4/6 learned against true actions"; date
CUDA_VISIBLE_DEVICES=0 python scripts/eval/action_vs_true.py --como-ckpt $ACT --fit-pairs 512 --limit 256 --mlp-steps 50 \
    --out-dir $S/eval --name action_vs_true

echo "== 5/6 dynamics on 2 GPUs"; date
NG_RUN_ROOT_DIR=$PWD/$S torchrun --standalone --nproc_per_node 2 scripts/dynamics/train_dynamics.py --config $C/dynamics.yaml \
    --training_config $C/training_dynamics.yaml -- batch_size_per_gpu=8 n_updates=20 log_interval=10 test_eval_interval=10 \
    test_eval_limit=16 video_tokenizer_path=$TOK latent_actions_path=${S}_actions_full action_file=data/pusht_como_z_smoke.npy $SMALL
DYN=$(last $S/dynamics/checkpoints/dynamics)

echo "== 6/6 NanoWM-protocol eval"; date
CUDA_VISIBLE_DEVICES=0 python scripts/eval/eval_nanowm.py --env pusht --video-tokenizer-path $TOK --dynamics-path $DYN \
    --latent-actions-path ${S}_actions_full --num-steps 32 --limit 32 --out-dir $S/eval --name nanowm
date; echo "SMOKE OK"
