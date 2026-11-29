#!/bin/bash
# shared settings for every splatify delta script
# edit the two lines marked "edit" before running anything

# edit: your delta gpu charge account (run `accounts` on a delta login node)
export SPLAT_ACCOUNT="bbXX-delta-gpu"

# edit: where everything lives. use the project space shown by `quota`
# (e.g. /projects/bbXX/$USER/splatify or /work/hdd/bbXX/$USER/splatify),
# not $HOME, which is small
export SPLAT_ROOT="/projects/bbXX/$USER/splatify"

# folders derived from the root
export SPLAT_SOFTWARE="$SPLAT_ROOT/software"
# devin's curated folder is copied here as-is (images/, masks/, selected_products.csv, ...)
export SPLAT_DATA="$SPLAT_ROOT/data/abo-selected-20"
export SPLAT_SCENES="$SPLAT_ROOT/scenes"
export SPLAT_RUNS="$SPLAT_ROOT/runs"
export SPLAT_LOGS="$SPLAT_ROOT/slurm_logs"
export SPLAT_CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# environments and source (same versions as the working kaggle baseline)
export MAMBA_EXE="$SPLAT_SOFTWARE/bin/micromamba"
export MAMBA_ROOT_PREFIX="$SPLAT_SOFTWARE/mamba"
export TRAIN_ENV="$SPLAT_SOFTWARE/env_3dgs"
export COLMAP_ENV="$SPLAT_SOFTWARE/env_colmap"
export GS_FOLDER="$SPLAT_SOFTWARE/gaussian-splatting"
export GS_COMMIT="2eee0e26d2d5fd00ec462df47752223952f6bf4e"

# experiment settings (same as the d3e97083 72-view baseline)
export SPLAT_VIEW_COUNTS="18 36 72"
export SPLAT_ITERATIONS="${SPLAT_ITERATIONS:-30000}"
export SPLAT_RESOLUTION=2
# 0 = train on every selected view (matches the kaggle baseline)
# 1 = official held-out split (every 8th view becomes a test view)
export SPLAT_EVAL="${SPLAT_EVAL:-0}"
# subset = cameras from the selected views only; from72 = reuse 72-view cameras
export SPLAT_POSES="${SPLAT_POSES:-subset}"
