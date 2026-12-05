#!/bin/bash
# Run `python <args>` as one training run on several Jean Zay nodes, one process per GPU (an H100 node has 4 GPUs, so a run on
# more than 4 needs several nodes). The script must read RANK, LOCAL_RANK and WORLD_SIZE as it does under torchrun.
#   sbatch --nodes=2 cluster/jeanzay/train_nodes.slurm experiments/joint/train.py --config <yamls> key=val     # 8 H100, up to 20 h
#   sbatch --nodes=2 --qos=qos_gpu_h100-dev --time=02:00:00 cluster/jeanzay/train_nodes.slurm …               # test queue, 2 h max
# Options given to sbatch override the defaults below. Logs go to logs/<job name>_<job id>.out.
#SBATCH --job-name=tinyworlds
#SBATCH --account=ehr@h100
#SBATCH -C h100
#SBATCH --qos=qos_gpu_h100-t3
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail

module purge
module load arch/h100 pytorch-gpu/py3/2.8.0
source "$WORK/envs/tinyworlds-h100/bin/activate"

# no internet on GPU nodes: W&B offline (sync from the login node), weights from the caches setup_env.sh filled
export WANDB_MODE=offline MPLBACKEND=Agg PYTHONPATH="$PWD" PYTHONUNBUFFERED=1
export HF_HOME="$WORK/hf_home" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_HOME="$WORK/torch_home"
export TORCHINDUCTOR_CACHE_DIR="$SCRATCH/tinyworlds_cache/inductor_${SLURM_JOB_ID}" TRITON_CACHE_DIR="$SCRATCH/tinyworlds_cache/triton_${SLURM_JOB_ID}"

# the processes meet on the first node; the port follows the job id so two jobs on one node do not collide
export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)" MASTER_PORT="$((20000 + SLURM_JOB_ID % 20000))"
echo "job $SLURM_JOB_ID on $SLURM_JOB_NODELIST, $SLURM_NTASKS processes: python $*"
# every process sees the 4 GPUs of its node and takes the one of its LOCAL_RANK
srun bash -c 'RANK=$SLURM_PROCID LOCAL_RANK=$SLURM_LOCALID WORLD_SIZE=$SLURM_NTASKS exec python -u "$@"' python "$@"
