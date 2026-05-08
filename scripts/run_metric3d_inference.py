"""Metric3D-v2 inference on NTNU MCLab sequences with rangefinder validation.

Metric3D key advantage over DA-V2: canonical camera normalization.
It rescales the input image so focal length = canonical 1000 px before
running the depth head, then rescales depth output back. This explicitly
handles non-standard cameras (including refraction-shifted UW focal lengths).

Requires: torch, timm, mmengine
  torch.hub model: yvanyin/metric3d, metric3d_vit_small

Usage:
    # Phase 0B: rangefinder validation (20 sampled frames)
    python scripts/run_metric3d_inference.py --seq mclab_1 --validate-rangefinder --sample-every 400

    # Enhancement sweep
    python scripts/run_metric3d_inference.py --seq mclab_1 --sweep --sample-every 400

    # Full sequence inference
    python scripts/run_metric3d_inference.py --seq mclab_1
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.paths import ntnu_seq_dir

# ── NTNU MCLab underwater intrinsics (Kalibr water calibration) ─────────────
INTRINSICS_UW = {
    "fx": 460.116,
    "fy": 460.437,
    "cx": 357.883,
    "cy": 266.437,
}

MAX_DEPTH_M = 10.0
RANGEFINDER_MIN = 0.1
RANGEFINDER_MAX = 5.0

ENHANCEMENT_VARIANTS = [
    "raw", "clahe", "hedenoise", "clahesharpen", "funiegan", "semiuir", "ushape",
]
IMAGES_DIR_MAP = {
    "raw":          "images",
    "clahe":        "images_clahe",
    "hedenoise":    "images_hedenoise",
    "clahesharpen": "images_clahesharpen",
    "funiegan":     "images_funiegan",
    "semiuir":      "images_semiuir",
    "ushape":       "images_ushape",
}


def load_model():
    import torch
    print("Loading Metric3D-v2 ViT-Small via torch.hub ...")
    model = torch.hub.load("yvanyin/metric3d", "metric3d_vit_small",
                           pretrain=True, trust_repo=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    print(f"  device={device}")
    return model, device


def infer_depth_metric3d(model, device, img_bgr: np.ndarray,
                          intrinsics: dict) -> np.ndarray:
    """Run Metric3D-v2 on a single BGR image with known intrinsics.

    Metric3D normalises the image to canonical focal length 1000 px internally.
    Returns (H, W) float32 depth map in metres (original image resolution).
    """
    import torch

    fx, fy = intrinsics["fx"], intrinsics["fy"]
    cx, cy = intrinsics["cx"], intrinsics["cy"]
    H, W = img_bgr.shape[:2]

    # Metric3D canonical normalisation: scale image so fx -> 1000 px
    canonical_focal = 1000.0
    scale = canonical_focal / fx
    new_W = int(round(W * scale / 32) * 32)   # pad to mult of 32
    new_H = int(round(H * scale / 32) * 32)
    img_resized = cv2.resize(img_bgr, (new_W, new_H), interpolation=cv2.INTER_LINEAR)

    # Adjusted intrinsics in canonical space
    fx_c = fx * scale
    fy_c = fy * scale
    cx_c = cx * scale
    cy_c = cy * scale

    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_tensor = (torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0).unsqueeze(0).to(device)

    intrinsic_tensor = torch.tensor([[fx_c, fy_c, cx_c, cy_c]], dtype=torch.float32).to(device)

    with torch.no_grad():
        pred_depth, confidence, output_dict = model.inference(
            {"input": img_tensor, "intrinsic": intrinsic_tensor}
        )

    depth_np = pred_depth.squeeze().cpu().numpy()   # (new_H, new_W)

    # Rescale depth back to original resolution
    depth_orig = cv2.resize(depth_np, (W, H), interpolation=cv2.INTER_LINEAR)

    # Metric3D depth is in the canonical camera space; convert back
    # depth_metric = depth_canonical / scale  (parallax-depth relation)
    depth_metric = depth_orig / scale

    return depth_metric.astype(np.float32)


def run_sequence(seq: str, model, device,
                 enhancement: str = "raw",
                 fixed_timestamps: list | None = None,
                 sample_every: int = 1) -> Path:
    seq_dir = ntnu_seq_dir(seq)
    img_dir = seq_dir / IMAGES_DIR_MAP.get(enhancement, "images")
    if not img_dir.exists():
        raise FileNotFoundError(f"Dir not found: {img_dir}")

    frames = sorted(img_dir.glob("*.png"))
    if not frames:
        raise FileNotFoundError(f"No PNGs in {img_dir}")

    if fixed_timestamps is not None:
        ts_set = set(fixed_timestamps)
        frames = [f for f in frames if float(f.stem) in ts_set]
    elif sample_every > 1:
        frames = frames[::sample_every]

    out_dir = Path(__file__).resolve().parents[1] / "results" / "depth_metric3d"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if enhancement == "raw" else f"_{enhancement}"
    out_csv = out_dir / f"{seq}{suffix}_depths.csv"

    rows = []
    t0 = time.time()
    for i, fpath in enumerate(frames):
        ts = float(fpath.stem)
        img = cv2.imread(str(fpath), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        depth_map = infer_depth_metric3d(model, device, img_bgr, INTRINSICS_UW)

        valid = (depth_map > 0.05) & (depth_map < MAX_DEPTH_M)
        med = float(np.median(depth_map[valid])) if valid.sum() > 100 else np.nan
        p25 = float(np.percentile(depth_map[valid], 25)) if valid.sum() > 100 else np.nan
        p75 = float(np.percentile(depth_map[valid], 75)) if valid.sum() > 100 else np.nan

        h, w = depth_map.shape
        cy_p, cx_p = h // 2, w // 2
        ph, pw = h // 4, w // 4
        patch = depth_map[cy_p - ph:cy_p + ph, cx_p - pw:cx_p + pw]
        pv = (patch > 0.05) & (patch < MAX_DEPTH_M)
        med_center = float(np.median(patch[pv])) if pv.sum() > 10 else np.nan

        rows.append({
            "timestamp": ts, "frame_idx": i,
            "median_depth_m": med, "p25_m": p25, "p75_m": p75,
            "median_center_m": med_center, "valid_pixels": int(valid.sum()),
        })

        if (i + 1) % 10 == 0:
            fps = (i + 1) / (time.time() - t0)
            print(f"  [{seq}/{enhancement}] {i+1}/{len(frames)} frames  {fps:.1f} fps  depth={med:.2f}m")

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    elapsed = time.time() - t0
    print(f"[{seq}/{enhancement}] Done: {len(rows)} frames in {elapsed:.1f}s ({len(rows)/elapsed:.1f} fps) -> {out_csv}")
    return out_csv


def validate_rangefinder(seq: str, depths_csv: Path, tag: str = "", save_fig: bool = True) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import linregress

    seq_dir = ntnu_seq_dir(seq)
    rf_df = pd.read_csv(seq_dir / "rangefinder.csv")
    da2_df = pd.read_csv(depths_csv)

    rf = rf_df[(rf_df["range_m"] >= RANGEFINDER_MIN) & (rf_df["range_m"] <= RANGEFINDER_MAX)].copy()

    m3d_depths, rf_readings = [], []
    for _, row in da2_df.iterrows():
        if np.isnan(row["median_center_m"]):
            continue
        dt = np.abs(rf["timestamp"].values - row["timestamp"])
        idx = int(np.argmin(dt))
        if dt[idx] <= 0.05:
            m3d_depths.append(row["median_center_m"])
            rf_readings.append(rf.iloc[idx]["range_m"])

    m3d_depths = np.array(m3d_depths)
    rf_readings = np.array(rf_readings)

    if len(m3d_depths) < 5:
        print(f"  WARNING: only {len(m3d_depths)} matched pairs")
        return {"k": float("nan"), "std": float("nan"), "n": len(m3d_depths), "r2": float("nan")}

    k = float(np.dot(m3d_depths, rf_readings) / np.dot(rf_readings, rf_readings))
    residuals = m3d_depths - k * rf_readings
    std = float(np.std(residuals))
    slope, intercept, r, _, _ = linregress(rf_readings, m3d_depths)

    label = f" [{tag}]" if tag else ""
    print(f"\n=== Metric3D Rangefinder Validation ({seq}{label}) ===")
    print(f"  Matched pairs : {len(m3d_depths)}")
    print(f"  Scale k (m3d/rf): {k:.3f}  (ideal = 1.0)")
    print(f"  Residual std  : {std:.3f} m")
    print(f"  Linear fit   : m3d = {slope:.3f} * rf + {intercept:.3f}  (R2={r**2:.3f})")
    print(f"  Metric3D range: {m3d_depths.min():.2f} - {m3d_depths.max():.2f} m")
    print(f"  RF range      : {rf_readings.min():.2f} - {rf_readings.max():.2f} m")

    if 0.5 <= k <= 2.0 and r**2 >= 0.30:
        print(f"  DECISION: k={k:.3f}, R2={r**2:.3f} -> USABLE as scale anchor")
    elif 0.5 <= k <= 2.0:
        print(f"  DECISION: k={k:.3f} ok but R2={r**2:.3f} < 0.30 -> unreliable ordering")
    else:
        print(f"  DECISION: k={k:.3f} outside [0.5, 2.0] -> domain gap")

    if save_fig:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        lim = max(m3d_depths.max(), rf_readings.max()) * 1.05
        xs = np.linspace(0, lim, 100)
        axes[0].scatter(rf_readings, m3d_depths, s=10, alpha=0.5, c="steelblue", label="frames")
        axes[0].plot(xs, xs, "k--", lw=1, label="ideal y=x")
        axes[0].plot(xs, k * xs, "r-", lw=1.5, label=f"fit y={k:.3f}x")
        axes[0].set(xlabel="Rangefinder (m)", ylabel="Metric3D depth (m)",
                    title=f"Metric3D vs RF -- {seq}{label}\nk={k:.3f}, R2={r**2:.3f}, n={len(m3d_depths)}")
        axes[0].legend(fontsize=8); axes[0].set_xlim(0, lim); axes[0].set_ylim(0, lim)
        axes[0].grid(True, alpha=0.3)
        axes[1].hist(residuals, bins=30, edgecolor="black")
        axes[1].axvline(0, color="r", lw=1.5)
        axes[1].set(xlabel="Residual: m3d - k*rf (m)", ylabel="Count",
                    title=f"Residuals std={std:.3f}m")
        axes[1].grid(True, alpha=0.3)
        fig.suptitle(f"Metric3D-v2 vs Rangefinder -- {seq}{label}", fontsize=13)
        plt.tight_layout()
        out_dir = Path(__file__).resolve().parents[1] / "paper_assets" / "figures" / "stage6"
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = f"metric3d_vs_rangefinder_{seq}" + (f"_{tag}" if tag else "") + ".png"
        plt.savefig(out_dir / fname, dpi=130, bbox_inches="tight")
        plt.close()
        print(f"  Figure: {out_dir / fname}")

    return {"k": k, "std": std, "n": len(m3d_depths), "r2": r ** 2}


def run_enhancement_sweep(seq: str, model, device, sample_every: int = 400) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seq_dir = ntnu_seq_dir(seq)
    ref_frames = sorted((seq_dir / "images").glob("*.png"))[::sample_every]
    ref_timestamps = [float(f.stem) for f in ref_frames]
    print(f"[sweep] {len(ref_timestamps)} reference frames")

    results = {}
    for enh in ENHANCEMENT_VARIANTS:
        img_dir = seq_dir / IMAGES_DIR_MAP[enh]
        if not img_dir.exists():
            print(f"[sweep] SKIP {enh}")
            continue
        print(f"\n[sweep] Running Metric3D on {enh}...")
        try:
            csv_path = run_sequence(seq, model, device, enhancement=enh,
                                    fixed_timestamps=ref_timestamps)
            val = validate_rangefinder(seq, csv_path, tag=enh, save_fig=False)
            results[enh] = val
        except Exception as e:
            print(f"  ERROR: {e}")
            results[enh] = {"k": float("nan"), "r2": float("nan"), "std": float("nan"), "n": 0}

    # Summary table
    print(f"\n{'='*65}")
    print(f"Metric3D-v2 Enhancement Sweep -- {seq}")
    print(f"{'='*65}")
    print(f"{'Enhancement':<16} {'k (m3d/rf)':>12} {'R2':>8} {'std(m)':>8} {'n':>5}")
    print("-" * 65)
    best_r2 = max(v.get("r2", 0) for v in results.values() if not np.isnan(v.get("r2", float("nan"))))
    for enh, r in results.items():
        flag = " <-- BEST" if abs(r.get("r2", 0) - best_r2) < 1e-6 else ""
        print(f"{enh:<16} {r['k']:>12.3f} {r['r2']:>8.3f} {r['std']:>8.3f} {r['n']:>5}{flag}")

    # Comparison vs DA-V2 (load existing sweep results if available)
    da2_sweep_csv = Path(__file__).resolve().parents[1] / "results" / "depth_da2" / f"{seq}_sweep_results.csv"
    da2_results = {}
    if da2_sweep_csv.exists():
        for row in csv.DictReader(open(da2_sweep_csv)):
            da2_results[row["enhancement"]] = {"k": float(row["k"]), "r2": float(row["r2"])}

    # Plot
    enhs = list(results.keys())
    r2_m3d = [results[e].get("r2", 0) for e in enhs]
    r2_da2 = [da2_results.get(e, {}).get("r2", 0) for e in enhs]
    k_m3d  = [results[e].get("k", 0)  for e in enhs]

    x = np.arange(len(enhs))
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    width = 0.35
    axes[0].bar(x - width/2, r2_m3d, width, label="Metric3D-v2", color="steelblue", edgecolor="black")
    axes[0].bar(x + width/2, r2_da2, width, label="DA-V2", color="orange", edgecolor="black", alpha=0.7)
    axes[0].axhline(0.30, color="green", lw=1.5, ls="--", label="threshold 0.30")
    axes[0].set(title=f"R2 comparison: Metric3D-v2 vs DA-V2 -- {seq}",
                xlabel="Enhancement", ylabel="R2", ylim=(0, 1))
    axes[0].set_xticks(x); axes[0].set_xticklabels(enhs, rotation=30, ha="right")
    axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.3, axis="y")

    k_colors = ["green" if 0.5 <= k <= 2.0 else "red" for k in k_m3d]
    axes[1].bar(enhs, k_m3d, color=k_colors, edgecolor="black")
    axes[1].axhline(1.0, color="black", lw=1.5, ls="--", label="ideal k=1")
    axes[1].axhline(2.0, color="green", lw=1, ls=":", alpha=0.6)
    axes[1].axhline(0.5, color="green", lw=1, ls=":", alpha=0.6, label="[0.5, 2.0] band")
    axes[1].set(title=f"Scale k (Metric3D/RF) -- {seq}  (green=usable)",
                xlabel="Enhancement", ylabel="k")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.3, axis="y")

    fig.suptitle(f"Metric3D-v2 vs Rangefinder by Enhancement -- {seq}", fontsize=13)
    plt.tight_layout()
    out_dir = Path(__file__).resolve().parents[1] / "paper_assets" / "figures" / "stage6"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / f"metric3d_enhancement_sweep_{seq}.png"
    plt.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"\nSweep figure saved: {out_png}")

    # Save CSV
    out_csv_dir = Path(__file__).resolve().parents[1] / "results" / "depth_metric3d"
    out_csv_dir.mkdir(parents=True, exist_ok=True)
    sweep_csv = out_csv_dir / f"{seq}_sweep_results.csv"
    with open(sweep_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["enhancement", "k", "r2", "std", "n"])
        w.writeheader()
        for enh, r in results.items():
            w.writerow({"enhancement": enh, **r})
    print(f"Sweep CSV: {sweep_csv}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq", choices=["mclab_1", "mclab_2", "all"], default="mclab_1")
    p.add_argument("--validate-rangefinder", action="store_true")
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--enhancement", choices=ENHANCEMENT_VARIANTS, default="raw")
    p.add_argument("--sample-every", type=int, default=1)
    args = p.parse_args()

    seqs = ["mclab_1", "mclab_2"] if args.seq == "all" else [args.seq]
    model, device = load_model()

    for seq in seqs:
        if args.sweep:
            run_enhancement_sweep(seq, model, device, sample_every=args.sample_every)
        else:
            print(f"\n=== {seq} [{args.enhancement}] ===")
            csv_path = run_sequence(seq, model, device,
                                    enhancement=args.enhancement,
                                    sample_every=args.sample_every)
            if args.validate_rangefinder:
                validate_rangefinder(seq, csv_path)


if __name__ == "__main__":
    main()
