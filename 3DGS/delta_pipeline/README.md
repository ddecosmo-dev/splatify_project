# Splatify vanilla 3DGS on NCSA Delta

This is the Kaggle notebook `splatify-colmap-and-vanilla-3dgs.ipynb` turned into Slurm batch jobs. It keeps the notebook's setup:

- **COLMAP:** 3.9.1 on the CPU, one shared SIMPLE_RADIAL camera, affine + domain-size-pooling SIFT, exhaustive guided matching.
- **Training environment:** Python 3.10, PyTorch 2.1.2, CUDA 11.8 and GCC 11, all inside micromamba.
- **3DGS:** the unmodified official commit `2eee0e2`.
- **Training settings:** 30k iterations, `--resolution 2`, every selected view used for training, no masks.

It runs on Devin's `abo-selected-20` folder: 20 products (4 each of CHAIR, DRESSER, LAMP, SOFA, VASE) × 18/36/72 views = 60 jobs.

## Files

| File | Where it runs | What it does |
|---|---|---|
| `config.sh` | everywhere | account, paths, experiment settings (**edit first**) |
| `setup_env.sh` | Delta login node | micromamba, training env, COLMAP env, pinned 3DGS source, LPIPS weights |
| `build_extensions.sbatch` | 1 GPU | compiles `diff-gaussian-rasterization` + `simple-knn` for A100 (sm_80) and A40 (sm_86), then a CUDA smoke test |
| `upload_data.sh` | **your Mac** | rsyncs `~/Downloads/abo-selected-20` to Delta |
| `make_jobs.py` | login node | checks all 20 products have 72 images, writes `jobs.csv` (60 rows) |
| `run_array.sbatch` | 1 GPU per task | COLMAP (`prepare_scene.py`), then training + rendering + metrics (`train_scene.py`) |
| `prep_cpu.sbatch` | CPU (optional) | only if you also have a `-delta-cpu` account |
| `collect_results.py` | login node | `results_summary.csv` |

Your exchange was for **Delta GPU only**, so COLMAP runs inside the GPU job on that GPU's share of the node: 16 of the 64 cores on an A40 node, ~1/4 of the node, still billed as 1 GPU. The COLMAP part should only be a few minutes of each job.

## 0. Check the allocation and log in

1. On allocations.access-ci.org, check that the CIS262527 → Delta GPU exchange is **approved**. Your interim report still lists it as pending.
2. `ssh <ncsa_username>@login.delta.ncsa.illinois.edu` (NCSA password + Duo).
3. `accounts` shows your charge account (e.g. `bbXX-delta-gpu`). `quota` shows your `/projects/bbXX` and `/work/hdd/bbXX` space.

## 1. Code + config

```bash
# from your mac: copy this folder to delta
scp -r splatify_delta <user>@login.delta.ncsa.illinois.edu:~/
# on delta
cd ~/splatify_delta
nano config.sh      # SPLAT_ACCOUNT=bbXX-delta-gpu, SPLAT_ROOT=/projects/bbXX/$USER/splatify
source config.sh
```

## 2. Environments (once)

```bash
bash setup_env.sh                                   # login node, ~15-25 min
sbatch --account=$SPLAT_ACCOUNT build_extensions.sbatch
tail build_*.log                                    # want: "extensions loaded, cuda check passed"
```

## 3. Data

```bash
# on your mac (~490 MB):
bash upload_data.sh <user> /projects/bbXX/<user>/splatify
# on delta:
source config.sh && $TRAIN_ENV/bin/python make_jobs.py   # "20 products ... 60 jobs ... --array=0-59"
```

Job order is product by product: `0,1,2` = first product at 18/36/72, `3,4,5` = second, and so on.

## 4. Pilot: one product, all three view counts

```bash
sbatch --account=$SPLAT_ACCOUNT --array=0-2 run_array.sbatch
squeue -u $USER
tail -f slurm_<jobid>_2.log          # live colmap + training progress
```

Then check `$SPLAT_ROOT/runs/<spin>_72v_30000it_res2/experiment.json`. Use the measured training time to estimate the GPU-hours for the full run.

## 5. Full run, strict mode (default)

```bash
sbatch --account=$SPLAT_ACCOUNT --array=0-59%8 run_array.sbatch
```

In strict mode, each view count gets its own COLMAP cameras, estimated only from its own 18, 36 or 72 images. This is the real image-count ablation. A scene only goes to training if COLMAP registers **every** selected view, the same rule as the notebook. Otherwise the job records `colmap failed` and exits without using the GPU for training.

## 6. Optional second pass: fixed-pose mode

```bash
SPLAT_POSES=from72 sbatch --account=$SPLAT_ACCOUNT --array=0-59%8 run_array.sbatch
```

This mode reuses the **72-view** cameras and sparse points and keeps only the 18 or 36 selected images, so 3DGS gets trained even when COLMAP can't reconstruct the subset alone. It needs that product's 72-view strict scene to exist. The 72-view jobs skip themselves in this mode. These runs use extra information (poses/points triangulated from 72 views), so they're saved separately as `*_poses72` and must be reported as a separate "fixed-pose" condition, not as a strict 18/36-image result.

## 7. Results

```bash
source config.sh && $TRAIN_ENV/bin/python collect_results.py
```

`results_summary.csv` has one row per scene and training configuration, with:

- **Setup:** `pose_source`, `status`
- **COLMAP:** `registered_images`, `sparse_points`, `median_reprojection_error_px`, `colmap_seconds`
- **Training:** `training_seconds`, `render_seconds`, `gpu`, `peak_gpu_memory_mib`, `gaussian_count`, `ply_mib`
- **Image metrics:** `train_psnr`, `train_ssim`, `train_lpips` (and `test_*` if `SPLAT_EVAL=1`)

Every job can be resubmitted safely: prepared scenes and finished runs are skipped. A failed COLMAP attempt is moved aside and kept, not overwritten.

## Options added during the run (all via environment variables)

| Variable | Values | Effect |
|---|---|---|
| `SPLAT_POSES` | `subset` (default) / `from72` | from72 = reuse the 72-view COLMAP cameras for 18/36 views (fixed-pose condition, saved as `*_poses72`) |
| `SPLAT_COLMAP` | `default` / `relaxed` | relaxed = lower mapper thresholds + more SIFT points (saved as `*_relaxed`); did not yield extra complete reconstructions |
| `SPLAT_COLMAP_ATTEMPTS` | integer (default 3) | rebuilds the COLMAP database each attempt (COLMAP is non-deterministic) |
| `SPLAT_EVAL` | 0 / 1 | 1 = official every-8th-view held-out split (`_eval`) |
| `SPLAT_WHITE_BG` | 0 / 1 | 1 = `--white_background` (`_wbg`). **Required for white-backdrop product photos**: with the default black background 3DGS paints the backdrop with near-camera Gaussians and overfits (held-out PSNR ~10-16 dB vs 22-37 dB with white) |

`failed_jobs.py` prints the indices whose strict COLMAP failed (for `--array=`).

### Running without Slurm (e.g. a local RTX 3060)
Same scripts: edit `config.sh` paths, run `setup_env.sh`, build the extensions with the commands in `build_extensions.sbatch` (set `TORCH_CUDA_ARCH_LIST` for your GPU, 8.6 for RTX 30xx), then loop:
```bash
for i in $(seq 0 59); do
  SLURM_CPUS_PER_TASK=$(nproc) $TRAIN_ENV/bin/python prepare_scene.py $i && \
  SPLAT_EVAL=1 SPLAT_WHITE_BG=1 $TRAIN_ENV/bin/python train_scene.py $i
done
```

## Notes

- **COLMAP can give different answers on reruns.** In local tests on chair `1ac1deb2`, the same 72 images gave 72/72 cameras on one run and at most 19/72 on another. Rerunning only the mapper on the same database repeated the same result, so each retry rebuilds the database from scratch: up to 3 attempts (`SPLAT_COLMAP_ATTEMPTS`), and the number used is recorded.
- **Expect some strict 18-view failures.** That chair failed at 18 views in every attempt but succeeded at 36 and 72. Chair `1e613e87` is the one that failed in the earlier Kaggle work. Lamps `be5eb7f9` and `76af4ab6` have many masks marked `review` in Devin's QC. All of these are results to report.
- **Metrics with `SPLAT_EVAL=0` measure fit to the training views,** like the Kaggle baseline, not quality on new views. For held-out numbers, set `SPLAT_EVAL=1` (official every-8th-view split) and run again; it writes to separate `_eval` folders. LPIPS uses VGG with [0,1] inputs, the same as the official `metrics.py`.
- **Masks aren't used.** Devin's SAM2 masks (`masks/`, `mask_manifest.csv`) are uploaded but not used here. Per the interim report, a masked experiment should stay a separate condition.
- **Disk space:** `.pth` optimizer checkpoints are deleted after each run to save space; the 7k and 30k PLYs are kept. Set `SPLAT_KEEP_CHECKPOINT=1` to keep them.
- **Partition:** the default is `gpuA40x4` (48 GB). To use A100s, change `--partition=gpuA100x4` in `run_array.sbatch`; the extensions are built for both.
