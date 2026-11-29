"""psnr, ssim (official 3dgs functions) and lpips-vgg for train and test renders."""
import json
import sys
from pathlib import Path

import torch
import torchvision.transforms.functional as tf
from PIL import Image

sys.path.insert(0, ".")  # run from the gaussian-splatting folder
from utils.image_utils import psnr
from utils.loss_utils import ssim

model_folder, iteration = Path(sys.argv[1]), sys.argv[2]
device = "cuda" if torch.cuda.is_available() else "cpu"

# build lpips once (the upstream lpips() helper reloads vgg for every image)
try:
    from lpipsPyTorch.modules.lpips import LPIPS
    lpips_vgg = LPIPS("vgg").to(device).eval()
except Exception as error:
    # weights are cached by setup_env.sh; skip lpips rather than fail the run
    print("lpips unavailable:", error, file=sys.stderr)
    lpips_vgg = None

results = {}
for split in ["train", "test"]:
    folder = model_folder / split / f"ours_{iteration}"
    renders = sorted((folder / "renders").glob("*.png"))
    if not renders:
        continue

    scores = {"psnr": [], "ssim": [], "lpips": []}
    for render_path in renders:
        render = tf.to_tensor(Image.open(render_path))[:3].unsqueeze(0).to(device)
        gt = tf.to_tensor(Image.open(folder / "gt" / render_path.name))[:3].unsqueeze(0).to(device)
        with torch.no_grad():
            scores["psnr"].append(psnr(render, gt).mean().item())
            scores["ssim"].append(ssim(render, gt).item())
            if lpips_vgg is not None:
                # [0, 1] inputs, exactly like the official metrics.py, so numbers stay comparable
                scores["lpips"].append(lpips_vgg(render, gt).mean().item())

    for name, values in scores.items():
        if values:
            results[f"{split}_{name}"] = round(sum(values) / len(values), 5)
    results[f"{split}_views_scored"] = len(renders)

print(json.dumps(results))
