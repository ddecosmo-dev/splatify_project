#!/bin/bash
# one-time setup: run on a delta login node (needs internet)
#   bash setup_env.sh
# then build the cuda extensions on a gpu node with build_extensions.sbatch
set -euo pipefail
source "$(dirname "$0")/config.sh"

mkdir -p "$SPLAT_SOFTWARE/bin" "$SPLAT_DATA" "$SPLAT_SCENES" "$SPLAT_RUNS" "$SPLAT_LOGS"

# download the standalone environment manager
if [ ! -x "$MAMBA_EXE" ]; then
    curl -L --fail -o "$MAMBA_EXE" \
        https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64
    chmod +x "$MAMBA_EXE"
fi

# training environment: identical pins to the tested kaggle environment
if [ ! -x "$TRAIN_ENV/bin/python" ]; then
    "$MAMBA_EXE" create -y -p "$TRAIN_ENV" --override-channels \
        -c pytorch -c nvidia -c conda-forge \
        python=3.10 pytorch=2.1.2 torchvision=0.16.2 pytorch-cuda=11.8 \
        cuda-nvcc=11.8 cuda-cudart=11.8 cuda-cudart-dev=11.8 cuda-cccl=11.8 \
        gxx_linux-64=11 "numpy<2" pip "setuptools<70" wheel ninja \
        pillow=9.5 plyfile=0.8.1 tqdm
fi

# separate cpu colmap environment (3.9 matches the kaggle colmap 3.9.1)
if [ ! -x "$COLMAP_ENV/bin/colmap" ]; then
    "$MAMBA_EXE" create -y -p "$COLMAP_ENV" --override-channels \
        -c conda-forge "colmap=3.9"
fi
"$COLMAP_ENV/bin/colmap" -h > /dev/null && echo "colmap ok"

# pinned official vanilla 3dgs source, only the submodules needed for training
if [ ! -d "$GS_FOLDER" ]; then
    git clone https://github.com/graphdeco-inria/gaussian-splatting.git "$GS_FOLDER"
fi
git -C "$GS_FOLDER" checkout "$GS_COMMIT"
git -C "$GS_FOLDER" submodule update --init --recursive \
    submodules/diff-gaussian-rasterization submodules/simple-knn

# cache the lpips weights (vgg16 + lpips linear layers) now, on the login node
(cd "$GS_FOLDER" && "$TRAIN_ENV/bin/python" -c "from lpipsPyTorch.modules.lpips import LPIPS; LPIPS('vgg'); print('lpips weights cached')") || echo "lpips cache failed (metrics will skip lpips)"

echo "environment setup done. next: sbatch --account=\$SPLAT_ACCOUNT build_extensions.sbatch"
