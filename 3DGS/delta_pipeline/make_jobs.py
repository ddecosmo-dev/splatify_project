"""build jobs.csv: one row per (product, view count), used by both slurm arrays."""
import csv
import os
import sys
from pathlib import Path

data_root = Path(os.environ["SPLAT_DATA"])
view_counts = [int(v) for v in os.environ["SPLAT_VIEW_COUNTS"].split()]
jobs_path = Path(os.environ["SPLAT_ROOT"]) / "jobs.csv"

# find the product list in the curated dataset
manifests = sorted(data_root.rglob("selected_products.csv"))
if len(manifests) != 1:
    sys.exit(f"expected one selected_products.csv, found {[str(m) for m in manifests]}")

with manifests[0].open(newline="", encoding="utf-8") as file:
    products = list(csv.DictReader(file))


def find_image_folder(product):
    # usual layout from the kaggle notebook: images/<type>/<spin_id>/00.jpg
    folder = manifests[0].parent / "images" / product["product_type"] / product["spin_id"]
    if folder.is_dir():
        return folder
    # fall back to any folder named after the spin id that holds jpgs
    for candidate in data_root.rglob(product["spin_id"]):
        if candidate.is_dir() and any(candidate.glob("*.jpg")):
            return candidate
    return None


rows = []
for product in products:
    folder = find_image_folder(product)
    if folder is None:
        sys.exit(f"no image folder found for {product['spin_id']}")

    # the spin must be complete so stride selection gives evenly spaced views
    missing = [i for i in range(72) if not (folder / f"{i:02d}.jpg").is_file()]
    if missing:
        sys.exit(f"{product['spin_id']} is missing views {missing[:5]}")

    for num_views in view_counts:
        rows.append({
            "job_id": f"{product['spin_id']}_{num_views}v",
            "spin_id": product["spin_id"],
            "product_type": product["product_type"],
            "num_views": num_views,
            "image_folder": str(folder),
        })

with jobs_path.open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

categories = sorted({row["product_type"] for row in rows})
print(f"{len(products)} products, categories {categories}")
print(f"{len(rows)} jobs written to {jobs_path}")
print(f"use --array=0-{len(rows) - 1} when submitting")
