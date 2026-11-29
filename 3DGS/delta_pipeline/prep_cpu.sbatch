#!/bin/bash
# optional: only if you also have a delta cpu account (bbXX-delta-cpu).
# runs colmap for every job on cpu nodes so the gpu jobs only train
#   sbatch --account=bbXX-delta-cpu --array=0-59%20 prep_cpu.sbatch
#SBATCH --job-name=splat_prep
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32g
#SBATCH --time=03:00:00
#SBATCH --output=slurm_prep_%A_%a.log
set -euo pipefail
source "$SLURM_SUBMIT_DIR/config.sh"
"$TRAIN_ENV/bin/python" -u "$SPLAT_CODE/prepare_scene.py" "$SLURM_ARRAY_TASK_ID" || true
