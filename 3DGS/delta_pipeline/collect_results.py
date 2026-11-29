"""gather every prep status and experiment.json into one results csv."""
import csv
import json
import os
from pathlib import Path

root = Path(os.environ["SPLAT_ROOT"])
scenes = Path(os.environ["SPLAT_SCENES"])
runs = Path(os.environ["SPLAT_RUNS"])
jobs = list(csv.DictReader(open(root / "jobs.csv")))

rows = []
for job in jobs:
    variants = [("subset", "default", job["job_id"]),
                ("from72", "default", job["job_id"] + "_poses72"),
                ("subset", "relaxed", job["job_id"] + "_relaxed"),
                ("from72", "relaxed", job["job_id"] + "_poses72_relaxed")]
    for pose_source, profile, scene_key in variants:
        status_path = scenes / scene_key / "prep_status.json"
        if scene_key != job["job_id"] and not status_path.is_file():
            continue  # this variant was not run for this job

        row = {"scene": scene_key, "spin_id": job["spin_id"],
               "product_type": job["product_type"], "num_views": job["num_views"],
               "pose_source": pose_source, "colmap_profile": profile}
        if not status_path.is_file():
            row["status"] = "not prepared"
        else:
            status = json.loads(status_path.read_text())
            row["status"] = "prepared" if status["ok"] else "colmap failed: " + status["reason"]
            row["registered_images"] = status.get("registered_images", status.get("best_registered"))

        # one row per training configuration of this scene
        experiments = sorted(runs.glob(f"{scene_key}_[0-9]*it_*/experiment.json"))
        for experiment in experiments or [None]:
            out = dict(row)
            if experiment is not None:
                result = json.loads(experiment.read_text())
                out.update({k: v for k, v in result.items() if not isinstance(v, (dict, list))})
                out["run_folder"] = experiment.parent.name
                out["status"] = "trained" if result.get("return_code") == 0 else "training failed"
            rows.append(out)

fields = []
for row in rows:
    fields += [k for k in row if k not in fields]
out_path = root / "results_summary.csv"
with out_path.open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

counts = {}
for row in rows:
    key = (row["colmap_profile"], row["pose_source"], int(row["num_views"]), row["status"].split(":")[0])
    counts[key] = counts.get(key, 0) + 1
for key in sorted(counts):
    print(key, counts[key])
print("written", out_path)
