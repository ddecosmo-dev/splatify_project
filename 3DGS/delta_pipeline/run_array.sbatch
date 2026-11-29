#!/bin/bash
# one array task = one (product, view count): colmap on the node's cpus, then 3dgs on its gpu
# the delta exchange was gpu only, so colmap runs inside the gpu job
#   sbatch --account=$SPLAT_ACCOUNT --array=0-59%8 run_array.sbatch
#SBATCH --job-name=splat
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60g
#SBATCH --time=02:00:00
#SBATCH --output=slurm_%A_%a.log
set -euo pipefail
source "$SLURM_SUBMIT_DIR/config.sh"
export PYTHONUNBUFFERED=1

# stage 1: cameras (skips itself if this scene was already prepared)
if ! "$TRAIN_ENV/bin/python" -u "$SPLAT_CODE/prepare_scene.py" "$SLURM_ARRAY_TASK_ID"; then
    echo "colmap could not prepare this scene; recorded in prep_status.json"
    exit 0
fi

# stage 2: training, rendering, metrics (skips itself if already finished)
"$TRAIN_ENV/bin/python" -u "$SPLAT_CODE/train_scene.py" "$SLURM_ARRAY_TASK_ID"
