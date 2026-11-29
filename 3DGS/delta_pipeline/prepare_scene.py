"""cpu stage: colmap cameras + undistortion for one job (same settings as kaggle)."""
import csv
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"

job_index = int(sys.argv[1])
jobs = list(csv.DictReader(open(Path(os.environ["SPLAT_ROOT"]) / "jobs.csv")))
job = jobs[job_index]
num_views = int(job["num_views"])
threads = os.environ.get("SLURM_CPUS_PER_TASK") or os.environ.get("SLURM_NTASKS_PER_NODE") or "4"
colmap = str(Path(os.environ["COLMAP_ENV"]) / "bin" / "colmap")

# "subset": cameras estimated from the selected views only (strict image-count ablation)
# "from72": reuse the 72-view cameras/points, keep only the selected views (fixed-pose condition)
pose_mode = os.environ.get("SPLAT_POSES", "subset")
# "default": the kaggle notebook settings; "relaxed": settings for narrow-lens turntable spins
colmap_profile = os.environ.get("SPLAT_COLMAP", "default")
scene_key = job["job_id"] if pose_mode == "subset" else job["job_id"] + "_poses72"
if colmap_profile == "relaxed":
    scene_key += "_relaxed"
if pose_mode == "from72" and int(job["num_views"]) == 72:
    # the 72-view scene is the source of the poses, nothing to derive
    print("72-view job is identical in both pose modes; using the strict run")
    sys.exit(0)
run_root = Path(os.environ["SPLAT_SCENES"]) / scene_key
scene_folder = run_root / "gs_scene"
input_folder = run_root / "input"
sparse_folder = run_root / "sparse"
status_path = run_root / "prep_status.json"

# skip jobs that already finished so the array can be resubmitted safely
if (scene_folder / "preparation.json").is_file():
    print("already prepared:", scene_folder)
    sys.exit(0)

# a failed earlier attempt is moved aside instead of being mixed with a new one
if run_root.exists():
    stale = run_root.with_name(run_root.name + f"_failed_{int(time.time())}")
    run_root.rename(stale)
    print("moved earlier incomplete attempt to", stale)

input_folder.mkdir(parents=True)
sparse_folder.mkdir()

# evenly spaced views: stride 4 / 2 / 1 for 18 / 36 / 72
view_indices = list(range(0, 72, 72 // num_views))
selection = {"job": job, "view_indices": view_indices, "images": []}
for index in view_indices:
    source = Path(job["image_folder"]) / f"{index:02d}.jpg"
    shutil.copy2(source, input_folder / source.name)
    selection["images"].append({
        "name": source.name,
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    })
(run_root / "selection.json").write_text(json.dumps(selection, indent=2))

stage_times = {}


def run_colmap(stage, arguments):
    # save each stage's output and time it
    log_path = run_root / f"{stage}.log"
    print(f"starting {stage}...", flush=True)
    start = time.perf_counter()
    with log_path.open("w") as log:
        result = subprocess.run([colmap] + [str(a) for a in arguments],
                                stdout=log, stderr=subprocess.STDOUT)
    stage_times[stage] = round(time.perf_counter() - start, 2)
    if result.returncode != 0:
        print(log_path.read_text()[-4000:])
        fail(f"{stage} failed")
    print(f"finished {stage} in {stage_times[stage]} s", flush=True)


def fail(reason, **extra):
    # write the failure down so collect_results.py can report it
    status_path.write_text(json.dumps(
        {"job_id": scene_key, "ok": False, "reason": reason,
         "stage_seconds": stage_times, **extra}, indent=2))
    sys.exit(reason)


# the fitted focal length is ~4x the image width (~13 degree field of view), so
# neighbouring views have small triangulation angles. colmap's default mapper needs a
# 16 degree initial pair, which these spins rarely provide. the relaxed profile lowers
# the angle and inlier thresholds and detects more sift points on plain surfaces
if colmap_profile == "relaxed":
    RELAXED_SIFT = ["--SiftExtraction.peak_threshold", "0.002",
                    "--SiftExtraction.max_num_features", "16384"]
    RELAXED_MAPPER = ["--Mapper.init_min_tri_angle", "2",
                      "--Mapper.init_min_num_inliers", "50",
                      "--Mapper.abs_pose_min_num_inliers", "15",
                      "--Mapper.abs_pose_min_inlier_ratio", "0.15",
                      "--Mapper.min_num_matches", "10",
                      "--Mapper.filter_min_tri_angle", "0.5",
                      "--Mapper.tri_min_angle", "0.5"]
else:
    RELAXED_SIFT, RELAXED_MAPPER = [], []


def extract_and_match(database_path, attempt):
    # affine shape + domain-size pooling sift, exactly as in the kaggle notebook
    run_colmap(f"feature_extraction_{attempt}", [
        "feature_extractor",
        "--database_path", database_path,
        "--image_path", input_folder,
        "--ImageReader.single_camera", "1",
        "--ImageReader.camera_model", "SIMPLE_RADIAL",
        "--SiftExtraction.use_gpu", "0",
        "--SiftExtraction.num_threads", threads,
        "--SiftExtraction.estimate_affine_shape", "1",
        "--SiftExtraction.domain_size_pooling", "1",
        *RELAXED_SIFT,
    ])

    # exhaustive guided matching
    run_colmap(f"feature_matching_{attempt}", [
        "exhaustive_matcher",
        "--database_path", database_path,
        "--SiftMatching.use_gpu", "0",
        "--SiftMatching.num_threads", threads,
        "--SiftMatching.guided_matching", "1",
    ])


def reuse_72_view_cameras():
    # the matching 72-view scene must already be prepared (run the strict mode first)
    # prefer the default 72-view scene, fall back to the relaxed one
    source_run = Path(os.environ["SPLAT_SCENES"]) / f"{job['spin_id']}_72v"
    if not (source_run / "gs_scene" / "preparation.json").is_file():
        source_run = Path(os.environ["SPLAT_SCENES"]) / f"{job['spin_id']}_72v_relaxed"
    source_prep = source_run / "gs_scene" / "preparation.json"
    if not source_prep.is_file():
        fail("72-view scene not prepared, so its cameras cannot be reused")
    source_model = source_run / "sparse" / json.loads(source_prep.read_text())["selected_model"]

    # copy the 72-view model and delete every image outside this view subset
    keep = {f"{i:02d}.jpg" for i in view_indices}
    remove_list = run_root / "removed_images.txt"
    remove_list.write_text("".join(f"{i:02d}.jpg\n" for i in range(72)
                                   if f"{i:02d}.jpg" not in keep))
    subset_model = sparse_folder / "0"
    subset_model.mkdir()
    run_colmap("subset_from_72", ["image_deleter",
                                  "--input_path", source_model,
                                  "--output_path", subset_model,
                                  "--image_names_path", remove_list])


def summarize_models(folder):
    # read registered cameras and sparse points from every model colmap made
    summary = []
    for model in sorted(p for p in folder.iterdir() if (p / "images.bin").is_file()):
        with (model / "images.bin").open("rb") as file:
            registered = struct.unpack("<Q", file.read(8))[0]
        with (model / "points3D.bin").open("rb") as file:
            points = struct.unpack("<Q", file.read(8))[0]
        summary.append({"model": str(model.relative_to(sparse_folder)),
                        "registered_images": registered, "sparse_points": points})
        print(f"model {summary[-1]['model']}: {registered}/{num_views} registered, {points} points")
    return summary


def complete_models(summary):
    # like the kaggle notebook, only train on a model that registered every selected view
    return [m for m in summary
            if m["registered_images"] == num_views and m["sparse_points"] > 0]


model_summary = []
mapper_attempts = 0
if pose_mode == "from72":
    reuse_72_view_cameras()
    model_summary = summarize_models(sparse_folder)
else:
    # colmap's multithreaded matching is not deterministic. in our tests the same chair
    # gave 72/72 cameras on one run and at most 19/72 on the next, while rerunning only
    # the mapper on the same database always repeated the result. so each attempt
    # rebuilds the database from scratch
    max_attempts = int(os.environ.get("SPLAT_COLMAP_ATTEMPTS", "3"))
    for attempt in range(1, max_attempts + 1):
        mapper_attempts = attempt
        attempt_folder = sparse_folder / f"attempt_{attempt}"
        attempt_folder.mkdir()
        attempt_database = run_root / f"database_{attempt}.db"
        extract_and_match(attempt_database, attempt)
        run_colmap(f"camera_reconstruction_{attempt}", [
            "mapper",
            "--database_path", attempt_database,
            "--image_path", input_folder,
            "--output_path", attempt_folder,
            "--Mapper.num_threads", threads,
            *RELAXED_MAPPER,
        ])
        model_summary += summarize_models(attempt_folder)
        if complete_models(model_summary):
            break

(run_root / "reconstruction_summary.json").write_text(json.dumps(model_summary, indent=2))

complete = complete_models(model_summary)
if not complete:
    best = max(model_summary, key=lambda m: m["registered_images"], default=None)
    fail("no model registered every view", models=model_summary,
         best_registered=best["registered_images"] if best else 0)

# if several attempts succeeded, keep the first complete one
colmap_model = sparse_folder / complete[0]["model"]

# median reprojection error from a readable export
text_folder = run_root / "selected_model_text"
text_folder.mkdir()
run_colmap("model_export", ["model_converter", "--input_path", colmap_model,
                            "--output_path", text_folder, "--output_type", "TXT"])
errors = sorted(float(line.split()[7]) for line in (text_folder / "points3D.txt").open()
                if line.strip() and not line.startswith("#"))
median_error = errors[len(errors) // 2]

# undistort into the pinhole layout official 3dgs expects
run_colmap("image_undistortion", [
    "image_undistorter",
    "--image_path", input_folder,
    "--input_path", colmap_model,
    "--output_path", scene_folder,
    "--output_type", "COLMAP",
])
training_model = scene_folder / "sparse" / "0"
training_model.mkdir(exist_ok=True)
for name in ["cameras.bin", "images.bin", "points3D.bin"]:
    source = scene_folder / "sparse" / name
    if source.is_file():
        shutil.move(str(source), str(training_model / name))
    if not (training_model / name).is_file():
        fail(f"missing training input {name}")

undistorted = [p for p in (scene_folder / "images").iterdir()
               if p.suffix.lower() in [".jpg", ".jpeg", ".png"]]
if len(undistorted) != num_views:
    fail(f"expected {num_views} undistorted images, found {len(undistorted)}")

preparation = {
    "job_id": scene_key,
    "spin_id": job["spin_id"],
    "product_type": job["product_type"],
    "num_views": num_views,
    "view_indices": view_indices,
    "selected_model": complete[0]["model"],
    "registered_images": complete[0]["registered_images"],
    "sparse_points": complete[0]["sparse_points"],
    "median_reprojection_error_px": median_error,
    "feature_method": "affine SIFT with domain-size pooling",
    "guided_matching": True,
    "colmap_threads": int(threads),
    "colmap_profile": colmap_profile,
    "colmap_attempts": mapper_attempts,
    "stage_seconds": stage_times,
    "reference_mesh_used": False,
    # subset = poses from the selected views only (strict ablation);
    # from72 = poses and sparse points come from the 72-view reconstruction
    "pose_source": pose_mode,
}
(scene_folder / "preparation.json").write_text(json.dumps(preparation, indent=2))
status_path.write_text(json.dumps({"job_id": scene_key, "ok": True, **preparation}, indent=2))

# the raw copies and database are no longer needed by training
shutil.rmtree(input_folder)
print("cpu preparation complete:", scene_folder)
