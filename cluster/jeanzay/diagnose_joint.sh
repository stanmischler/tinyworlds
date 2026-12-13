#!/bin/bash
# diagnostics of one joint checkpoint (evaluation only); run from the run folder
#   sbatch -A ehr@a100 -C a100 --qos=qos_gpu_a100-dev --time=01:30:00 cluster/jeanzay/diagnose_joint.sh <run> <step>
#SBATCH --job-name=diag_ckpt
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
module purge; module load arch/a100 pytorch-gpu/py3/2.8.0
source "$WORK/envs/tinyworlds-a100/bin/activate"
export WANDB_MODE=offline MPLBACKEND=Agg PYTHONPATH="$PWD" HF_HOME="$WORK/hf_home" HF_HUB_OFFLINE=1 TORCH_HOME="$WORK/torch_home"
python -u experiments/joint/diagnose.py "results/$1/joint/checkpoints/step_$2" "results/diag/${1}_$2${LIMIT:+_smoke}"
