"""print the jobs.csv indices whose default strict colmap failed (for --array=...)."""
import csv
import json
import os
from pathlib import Path

root = Path(os.environ["SPLAT_ROOT"])
scenes = Path(os.environ["SPLAT_SCENES"])
jobs = list(csv.DictReader(open(root / "jobs.csv")))

failed = []
for index, job in enumerate(jobs):
    status_path = scenes / job["job_id"] / "prep_status.json"
    if status_path.is_file() and not json.loads(status_path.read_text())["ok"]:
        failed.append(str(index))

print(",".join(failed))
