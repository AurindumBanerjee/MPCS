#!/bin/bash
# From the project root:  sbatch --partition=<name from sinfo> Oxford/hpc/run.sbatch <script.py>
# GPU (embedding scripts only): add  --gres=gpu:1  before the sbatch file name.
#SBATCH --job-name=mpcs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.log
set -e
cd "$SLURM_SUBMIT_DIR"
module load python/3.10.pytorch
source .venv/bin/activate
export HF_HOME="$PWD/.hf" HF_HUB_OFFLINE=1 OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1
if [ -n "$CUDA_VISIBLE_DEVICES" ]; then export MPCS_DEVICE=cuda; fi
python "${1:-Oxford/hpc/smoke_test.py}"
