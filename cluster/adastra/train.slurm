#!/bin/bash
# Run `python <args>` as one training run on one Adastra (CINES) MI250 node, one process per GPU: a node has 8 AMD MI250X GPUs of
# 64 GB, so the 8 processes of the Jean Zay 8-H100 runs fit on one node. The script must read RANK, LOCAL_RANK and WORLD_SIZE as
# it does under torchrun. Run from the run folder ($WORKDIR/runs/<folder>, with data -> $WORKDIR/tinyworlds_data):
#   sbatch cluster/adastra/train.slurm experiments/joint/train.py --config <yamls> key=val      # 8 MI250X, up to 24 h
#   sbatch --time=00:30:00 cluster/adastra/train.slurm …                                         # a short test
# Options given to sbatch override the defaults below. Logs go to logs/<job name>_<job id>.out.
#SBATCH --job-name=tinyworlds
#SBATCH --account=c2118375
#SBATCH --constraint=MI250
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=8
#SBATCH --threads-per-core=1
#SBATCH --gpus-per-node=8
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail

# PyTorch 2.8 for AMD GPUs (ROCm 6.4 wheels, which carry their own ROCm libraries) in a venv on the cray Python
module purge
module load cray-python/3.11.7
source "$SCRATCHDIR/envs/tinyworlds-mi250/bin/activate"

# no internet on GPU nodes: W&B offline, weights from the caches filled on the login node
export WANDB_MODE=offline MPLBACKEND=Agg PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export HF_HOME="$WORKDIR/hf_home" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_HOME="$WORKDIR/torch_home"
export MIOPEN_USER_DB_PATH="$SCRATCHDIR/tinyworlds_cache/miopen_${SLURM_JOB_ID}"  # the convolution cache, off the home folder
export MIOPEN_CUSTOM_CACHE_DIR="$MIOPEN_USER_DB_PATH" && mkdir -p "$MIOPEN_USER_DB_PATH"

# the processes meet on the node; the port follows the job id so two jobs do not collide
export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)" MASTER_PORT="$((20000 + SLURM_JOB_ID % 20000))"
echo "job $SLURM_JOB_ID on $SLURM_JOB_NODELIST, $SLURM_NTASKS processes: python $*"
# every process sees the 8 GPUs of the node and takes the one of its LOCAL_RANK
srun bash -c 'RANK=$SLURM_PROCID LOCAL_RANK=$SLURM_LOCALID WORLD_SIZE=$SLURM_NTASKS exec python -u "$@"' python "$@"
