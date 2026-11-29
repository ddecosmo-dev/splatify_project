#!/bin/bash
# compiles the two 3dgs cuda extensions on a real gpu node and runs a smoke test
#SBATCH --job-name=splat_build
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH --time=00:45:00
#SBATCH --output=build_%j.log
set -euo pipefail
source "$SLURM_SUBMIT_DIR/config.sh"

# use the isolated cuda 11.8 compiler and gcc 11, never the system ones
export CUDA_HOME="$TRAIN_ENV"
export PATH="$TRAIN_ENV/bin:$PATH"
export CC="$TRAIN_ENV/bin/x86_64-conda-linux-gnu-cc"
export CXX="$TRAIN_ENV/bin/x86_64-conda-linux-gnu-c++"
# a100 = 8.0, a40 = 8.6, so one build runs on both delta gpu partitions
export TORCH_CUDA_ARCH_LIST="8.0;8.6"
export MAX_JOBS=8

nvidia-smi
nvcc --version | grep release

"$TRAIN_ENV/bin/python" -m pip install --no-build-isolation --no-deps -v \
    "$GS_FOLDER/submodules/diff-gaussian-rasterization" \
    "$GS_FOLDER/submodules/simple-knn"

"$TRAIN_ENV/bin/python" - <<'PY'
import torch
import diff_gaussian_rasterization._C
import simple_knn._C
assert torch.version.cuda == "11.8"
x = torch.ones(4, device="cuda")
assert x.sum().item() == 4
print("pytorch", torch.__version__, "cuda", torch.version.cuda)
print("gpu:", torch.cuda.get_device_name(0))
print("extensions loaded, cuda check passed")
PY
