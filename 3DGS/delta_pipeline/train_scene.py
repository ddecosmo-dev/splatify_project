"""gpu stage: unmodified official 3dgs training, rendering and metrics for one job."""
import csv
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

job_index = int(sys.argv[1])
jobs = list(csv.DictReader(open(Path(os.environ["SPLAT_ROOT"]) / "jobs.csv")))
job = jobs[job_index]

python = str(Path(os.environ["TRAIN_ENV"]) / "bin" / "python")
gs_folder = Path(os.environ["GS_FOLDER"])
iterations = int(os.environ["SPLAT_ITERATIONS"])
resolution = os.environ["SPLAT_RESOLUTION"]
use_eval = os.environ["SPLAT_EVAL"] == "1"
# white backdrop images: let empty space render white instead of painting it with gaussians
white_bg = os.environ.get("SPLAT_WHITE_BG", "0") == "1"

pose_mode = os.environ.get("SPLAT_POSES", "subset")
colmap_profile = os.environ.get("SPLAT_COLMAP", "default")
scene_key = job["job_id"] if pose_mode == "subset" else job["job_id"] + "_poses72"
if colmap_profile == "relaxed":
    scene_key += "_relaxed"
if pose_mode == "from72" and int(job["num_views"]) == 72:
    # the 72-view scene is the source of the poses, nothing to derive
    print("72-view job is identical in both pose modes; using the strict run")
    sys.exit(0)
scene_folder = Path(os.environ["SPLAT_SCENES"]) / scene_key / "gs_scene"
suffix = f"{iterations}it_res{resolution}" + ("_eval" if use_eval else "") + ("_wbg" if white_bg else "")
model_folder = Path(os.environ["SPLAT_RUNS"]) / f"{scene_key}_{suffix}"
result_path = model_folder / "experiment.json"

if not (scene_folder / "preparation.json").is_file():
    sys.exit(f"scene not prepared (colmap failed or not run): {scene_folder}")

# skip finished runs so the array can be resubmitted safely
if result_path.is_file() and json.loads(result_path.read_text()).get("return_code") == 0:
    print("already trained:", model_folder)
    sys.exit(0)

model_folder.mkdir(parents=True, exist_ok=True)
preparation = json.loads((scene_folder / "preparation.json").read_text())

# poll gpu memory in the background to record the peak
peak_memory_mib = [0]
stop_polling = threading.Event()


def poll_gpu():
    while not stop_polling.is_set():
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout
        values = [int(v) for v in out.split() if v.strip().isdigit()]
        if values:
            peak_memory_mib[0] = max(peak_memory_mib[0], max(values))
        time.sleep(2)


def run_live(command, log_path):
    # show progress live in the slurm log and keep a full copy per run
    with log_path.open("w") as log:
        process = subprocess.Popen(command, cwd=gs_folder, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
        return process.wait()


gpu_name = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()

saves = sorted({7000, iterations} if iterations > 7000 else {iterations})
training_command = [
    python, "-u", str(gs_folder / "train.py"),
    "--source_path", str(scene_folder),
    "--model_path", str(model_folder),
    "--resolution", resolution,
    "--iterations", str(iterations),
    "--save_iterations", *map(str, saves),
    "--checkpoint_iterations", str(iterations),
    "--test_iterations", *map(str, saves),
    # unique viewer port per job so two jobs on one node do not clash
    "--port", str(20000 + int(os.environ.get("SLURM_JOB_ID", "0")) % 30000),
]
if use_eval:
    training_command.append("--eval")
if white_bg:
    training_command.append("--white_background")

settings = {
    **{k: preparation[k] for k in ["job_id", "spin_id", "product_type", "num_views",
                                   "registered_images", "sparse_points",
                                   "median_reprojection_error_px"]},
    "colmap_seconds": sum(preparation["stage_seconds"].values()),
    "iterations": iterations,
    "resolution_downsample": int(resolution),
    "evaluation_split": use_eval,
    "white_background": white_bg,
    "source_commit": os.environ["GS_COMMIT"],
    "gpu": gpu_name,
    "slurm_job": os.environ.get("SLURM_JOB_ID"),
    "pose_source": preparation.get("pose_source", "subset"),
    "colmap_profile": preparation.get("colmap_profile", "default"),
    "initialization": "COLMAP sparse points",
}

poller = threading.Thread(target=poll_gpu, daemon=True)
poller.start()
start = time.perf_counter()
return_code = run_live(training_command, model_folder / "training.log")
settings["training_seconds"] = round(time.perf_counter() - start, 2)
stop_polling.set()
settings["peak_gpu_memory_mib"] = peak_memory_mib[0]
settings["return_code"] = return_code


def save():
    result_path.write_text(json.dumps(settings, indent=2))


# keep timing and settings even if training failed
if return_code != 0:
    save()
    sys.exit("training failed, see training.log")

# gaussian count from the ply header
ply_path = model_folder / "point_cloud" / f"iteration_{iterations}" / "point_cloud.ply"
with ply_path.open("rb") as file:
    for raw in file:
        line = raw.decode("ascii", errors="ignore").strip()
        if line.startswith("element vertex"):
            settings["gaussian_count"] = int(line.split()[-1])
        if line == "end_header":
            break
settings["ply_mib"] = round(ply_path.stat().st_size / 1024**2, 2)

# render saved model from the training (and test, if held out) cameras
render_command = [python, str(gs_folder / "render.py"), "--model_path", str(model_folder),
                  "--iteration", str(iterations), "--quiet"]
if not use_eval:
    render_command.append("--skip_test")
start = time.perf_counter()
settings["render_return_code"] = run_live(render_command, model_folder / "render.log")
settings["render_seconds"] = round(time.perf_counter() - start, 2)

# psnr / ssim / lpips on renders vs. the matching input images
metrics_script = Path(os.environ["SPLAT_CODE"]) / "image_metrics.py"
metrics = subprocess.run([python, str(metrics_script), str(model_folder), str(iterations)],
                         cwd=gs_folder, capture_output=True, text=True)
print(metrics.stdout[-2000:], metrics.stderr[-2000:])
if metrics.returncode == 0:
    settings.update(json.loads(metrics.stdout.strip().splitlines()[-1]))

# remove the large optimizer checkpoint unless asked to keep it (ply is enough to view)
if os.environ.get("SPLAT_KEEP_CHECKPOINT", "0") != "1":
    for checkpoint in model_folder.glob("chkpnt*.pth"):
        checkpoint.unlink()

save()
print(json.dumps(settings, indent=2))
