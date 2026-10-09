"""
Resample-only CONTROL stream (audit 2026-09-01 M6 / Scinito reviews): raw cam0 frames passed through the
exact resize path of the learned restoration networks (scripts/enhance_dataset.py) with NO network:

    PIL grey->RGB -> Image.resize((256, 256), Image.BICUBIC) -> torch F.interpolate(bicubic, align_corners=False)
    back to 720x540 -> uint8 -> saved as grey PNG (the three channels are identical, so grey is lossless here)

Output: <ntnu_data_root>/<seq>/images_resample/<same filenames>.png   (distorted frames, like every other stream)
Consumers: ORB-SLAM3 (stage_mclab_for_orbslam3.py --images-subdir images_resample), VINS-Fusion
(rewrite_bag_with_enhanced.py --enh resample), and the learned VO runners (--images-subdir images_resample).

Usage:  python scripts/materialize_resample_control.py --all
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.utils.paths import ntnu_data_root  # noqa: E402


def resample(img_pil: Image.Image) -> np.ndarray:
    src_w, src_h = img_pil.size
    x = img_pil.resize((256, 256), Image.BICUBIC)                       # same call as enhance_dataset.py
    x = torch.from_numpy(np.asarray(x, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    y = F.interpolate(x, size=(src_h, src_w), mode="bicubic", align_corners=False)   # same call as enhance_dataset.py
    y = y.clamp(0, 1).squeeze(0).permute(1, 2, 0).numpy()
    return (y * 255.0 + 0.5).astype(np.uint8)


def run(seq: str, max_frames=None):
    src = ntnu_data_root() / seq / "images"
    dst = ntnu_data_root() / seq / "images_resample"
    dst.mkdir(exist_ok=True)
    files = sorted(src.glob("*.png"))[:max_frames]
    done = 0
    for i, p in enumerate(files):
        out = dst / p.name
        if out.exists():
            continue
        img = Image.open(p).convert("RGB")                               # grey replicated to 3 channels, as for the networks
        y = resample(img)
        Image.fromarray(y[:, :, 0]).save(out)                            # channels identical -> store grey
        done += 1
        if (i + 1) % 1000 == 0:
            print(f"  {seq}: {i+1}/{len(files)}"); sys.stdout.flush()
    print(f"{seq}: {len(files)} frames, {done} written -> {dst}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", choices=["mclab_1", "mclab_2"])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--max-frames", type=int, default=None)
    a = ap.parse_args()
    for s in (["mclab_1", "mclab_2"] if a.all else [a.seq]):
        run(s, a.max_frames)
