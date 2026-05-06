"""
Offline learning-based underwater image enhancement for Stage 2 benchmark.

Reads frames from <ntnu_data_root>/<seq>/images/ and writes enhanced frames to
<ntnu_data_root>/<seq>/images_<method>/, plus timing.json with per-frame ms.
The data root resolves via configs/paths.yaml::ntnu_data_root.

Methods (more added incrementally):
    funiegan        FUnIE-GAN (Islam 2020) — exp_007a
    waternet        Water-Net (Li 2019)   — exp_007b
    ushape          U-Shape Transformer    — exp_007c
    semiuir         Semi-UIR (CVPR 2023)   — exp_007d

Usage:
    python scripts/enhance_dataset.py --method funiegan --seq mclab_1
    python scripts/enhance_dataset.py --method funiegan --seq mclab_1 --max-frames 100
    python scripts/enhance_dataset.py --method funiegan --seq all
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.utils.paths import ntnu_data_root

DATA_ROOT = ntnu_data_root()
SEQUENCES = ["mclab_1", "mclab_2"]


# ----------------------------- FUnIE-GAN -------------------------------------

def _build_funiegan(device):
    sys.path.insert(0, str(PROJECT_ROOT / "external" / "FUnIE-GAN" / "PyTorch"))
    from nets import funiegan
    weights = PROJECT_ROOT / "external" / "FUnIE-GAN" / "PyTorch" / "models" / "funie_generator.pth"
    m = funiegan.GeneratorFunieGAN()
    m.load_state_dict(torch.load(str(weights), map_location=device))
    m = m.to(device).eval()
    return m


def _funiegan_enhance(model, img_pil, device):
    """FUnIE-GAN runs at 256x256 (training resolution); we upsample back to source size."""
    src_w, src_h = img_pil.size
    x = img_pil.resize((256, 256), Image.BICUBIC)
    x = np.asarray(x, dtype=np.float32) / 255.0
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(device)
    x = (x - 0.5) / 0.5
    with torch.no_grad():
        y = model(x)
    y = (y.clamp(-1, 1) + 1.0) / 2.0  # [0,1]
    # Upsample back to native
    y = F.interpolate(y, size=(src_h, src_w), mode="bicubic", align_corners=False)
    y = y.clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy()
    return (y * 255.0 + 0.5).astype(np.uint8)


# ----------------------------- U-Shape Transformer ---------------------------

def _build_ushape(device):
    sys.path.insert(0, str(PROJECT_ROOT / "external" / "ushape"))
    from net.Ushape_Trans import Generator
    weights = PROJECT_ROOT / "external" / "ushape" / "saved_models" / "G" / "generator_795.pth"
    g = Generator().to(device)
    g.load_state_dict(torch.load(str(weights), map_location=device))
    g.eval()
    return g


def _ushape_enhance(model, img_pil, device):
    """U-Shape runs at 256x256 (training resolution); returns 4-scale pyramid."""
    src_w, src_h = img_pil.size
    x = img_pil.resize((256, 256), Image.BICUBIC)
    x = np.asarray(x, dtype=np.float32) / 255.0
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(x)
    y = out[3] if isinstance(out, (list, tuple)) else out  # 256x256
    y = y.clamp(0, 1)
    y = F.interpolate(y, size=(src_h, src_w), mode="bicubic", align_corners=False)
    y = y.clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy()
    return (y * 255.0 + 0.5).astype(np.uint8)


# ----------------------------- Semi-UIR --------------------------------------

def _build_semiuir(device):
    sys.path.insert(0, str(PROJECT_ROOT / "external" / "Semi-UIR"))
    from model import AIMnet
    weights = PROJECT_ROOT / "external" / "Semi-UIR" / "pretrained" / "model.pth"
    ckpt = torch.load(str(weights), map_location=device, weights_only=False)
    sd = ckpt["state_dict"]
    if list(sd.keys())[0].startswith("module."):
        sd = {k[7:]: v for k, v in sd.items()}
    m = AIMnet().to(device)
    m.load_state_dict(sd)
    m.eval()
    return m


def _semiuir_enhance(model, img_pil, device):
    """Semi-UIR needs an illumination map (LA) as second input.

    Computes log-Gaussian-fusion illumination on-the-fly per frame.
    """
    from estimate_illumination import luminance_estimation
    src_w, src_h = img_pil.size
    img256 = img_pil.resize((256, 256), Image.BICUBIC)
    arr = np.asarray(img256)              # (H, W, 3) uint8 RGB
    L = luminance_estimation(arr)         # (H, W, 3) uint8

    x = torch.from_numpy(arr.astype(np.float32)).permute(2, 0, 1).unsqueeze(0).to(device) / 255.0
    la = torch.from_numpy(L.astype(np.float32)).permute(2, 0, 1).unsqueeze(0).to(device) / 255.0

    with torch.no_grad():
        out, _ = model(x, la)

    y = out.clamp(0, 1)
    y = F.interpolate(y, size=(src_h, src_w), mode="bicubic", align_corners=False)
    y = y.clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy()
    return (y * 255.0 + 0.5).astype(np.uint8)


# ----------------------------- registry --------------------------------------

METHODS = {
    "funiegan": {"build": _build_funiegan, "enhance": _funiegan_enhance, "exp_id": "exp_007a"},
    "ushape":   {"build": _build_ushape,   "enhance": _ushape_enhance,   "exp_id": "exp_007c"},
    "semiuir":  {"build": _build_semiuir,  "enhance": _semiuir_enhance,  "exp_id": "exp_007d"},
    # Classical methods (clahe, he_denoise, clahe_sharpen) are applied at runtime
    # inside the model runners — they are cheap and pre-computing them wastes disk.
    # waternet: official is TF1; PyTorch port not pursued in this run.
}


# ----------------------------- driver ----------------------------------------

def enhance_sequence(method, seq, max_frames=None, device="cuda"):
    if method not in METHODS:
        raise ValueError(f"Unknown method '{method}'. Available: {list(METHODS)}")
    spec = METHODS[method]

    src_dir = DATA_ROOT / seq / "images"
    out_dir = DATA_ROOT / seq / f"images_{method}"
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(src_dir.glob("*.png"))
    if max_frames:
        files = files[:max_frames]
    if not files:
        raise RuntimeError(f"No PNGs in {src_dir}")

    print(f"\n[{method}] {seq}: enhancing {len(files)} frames -> {out_dir}")
    print(f"  device: {device}")

    model = spec["build"](device)
    enhance_fn = spec["enhance"]

    # Warmup
    img0 = Image.open(files[0]).convert("RGB")
    for _ in range(3):
        _ = enhance_fn(model, img0, device)
    if device == "cuda":
        torch.cuda.synchronize()

    times_ms = []
    t_total = time.time()
    for i, p in enumerate(files):
        img = Image.open(p).convert("RGB")
        t0 = time.time()
        out = enhance_fn(model, img, device)
        if device == "cuda":
            torch.cuda.synchronize()
        times_ms.append((time.time() - t0) * 1000.0)
        Image.fromarray(out).save(out_dir / p.name)
        if (i + 1) % 1000 == 0:
            elapsed = time.time() - t_total
            print(f"  [{i+1}/{len(files)}] {elapsed:.0f}s, "
                  f"{(i+1)/elapsed:.1f} fps end-to-end "
                  f"(model only: {1000.0/np.mean(times_ms):.1f} fps)")

    total_s = time.time() - t_total
    times_ms = np.array(times_ms)

    timing = {
        "method": method,
        "sequence": seq,
        "n_frames": len(files),
        "model_inference_ms_mean": float(times_ms.mean()),
        "model_inference_ms_median": float(np.median(times_ms)),
        "model_inference_ms_p95": float(np.percentile(times_ms, 95)),
        "model_fps": float(1000.0 / times_ms.mean()),
        "total_wall_time_s": float(total_s),
        "end_to_end_fps": float(len(files) / total_s),
        "device": device,
        "exp_id": spec["exp_id"],
    }
    with open(out_dir.parent / f"timing_{method}.json", "w") as f:
        json.dump(timing, f, indent=2)

    print(f"\n[{method}] {seq} DONE: {len(files)} frames in {total_s:.1f}s")
    print(f"  Model FPS: {timing['model_fps']:.1f}")
    print(f"  End-to-end FPS (incl. I/O): {timing['end_to_end_fps']:.1f}")
    return timing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=list(METHODS.keys()))
    ap.add_argument("--seq", required=True, choices=SEQUENCES + ["all"])
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    seqs = SEQUENCES if args.seq == "all" else [args.seq]
    summary = []
    for s in seqs:
        summary.append(enhance_sequence(args.method, s, args.max_frames, args.device))

    print("\n=== SUMMARY ===")
    for t in summary:
        print(f"{t['sequence']}: {t['model_fps']:.1f} fps (model), "
              f"{t['end_to_end_fps']:.1f} fps (incl I/O), {t['n_frames']} frames")


if __name__ == "__main__":
    main()
