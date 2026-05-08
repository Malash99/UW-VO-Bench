"""Depth Anything V2 Metric inference on NTNU MCLab sequences.

Phase 0 (Stage 6): validate DA-V2 metric depth against the rangefinder ground
truth before using it as a VO scale anchor.

Usage:
    # Phase 0: run on mclab_1, validate against rangefinder, save depth CSV
    python scripts/run_da2_inference.py --seq mclab_1 --validate-rangefinder

    # Run on all sequences, skip validation plot
    python scripts/run_da2_inference.py --seq all
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.paths import ntnu_seq_dir

# ── model config ────────────────────────────────────────────────────────────
MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf"
MAX_DEPTH_M = 10.0   # pool scenes rarely exceed 10 m

# valid rangefinder window around max_range cap
RANGEFINDER_MAX = 5.0   # > 5 m readings are floor/ceiling artifacts, skip them
RANGEFINDER_MIN = 0.1   # < 10 cm is noise


def load_model():
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    import torch
    print(f"Loading {MODEL_ID} ...")
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    print(f"  device={device}")
    return processor, model, device


def infer_depth(processor, model, device, img_bgr: np.ndarray) -> np.ndarray:
    """Run DA-V2 on a single BGR image. Returns (H, W) float32 depth map in metres."""
    import torch
    from PIL import Image
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    inputs = processor(images=pil_img, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    # post_process_depth_estimation returns a list of dicts with "predicted_depth"
    depth = processor.post_process_depth_estimation(
        outputs, target_sizes=[(img_bgr.shape[0], img_bgr.shape[1])]
    )[0]["predicted_depth"]
    return depth.cpu().numpy().astype(np.float32)


ENHANCEMENT_VARIANTS = [
    "raw",
    "clahe",
    "hedenoise",
    "clahesharpen",
    "funiegan",
    "semiuir",
    "ushape",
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


def run_sequence(seq: str, processor, model, device,
                 sample_every: int = 1,
                 enhancement: str = "raw",
                 fixed_timestamps: list | None = None) -> Path:
    """Infer DA-V2 depth for all (or sampled) frames; save per-frame stats CSV.

    Args:
        fixed_timestamps: if provided, only process frames whose stem timestamp
                          is in this list (used to keep all variants in sync).
    Returns path to saved CSV.
    """
    seq_dir = ntnu_seq_dir(seq)
    img_dir_name = IMAGES_DIR_MAP.get(enhancement, "images")
    img_dir = seq_dir / img_dir_name
    if not img_dir.exists():
        raise FileNotFoundError(f"Enhancement dir not found: {img_dir}")

    # sorted list of PNG frames (timestamp-named)
    frames = sorted(img_dir.glob("*.png"))
    if len(frames) == 0:
        raise FileNotFoundError(f"No PNG frames in {img_dir}")

    if fixed_timestamps is not None:
        ts_set = set(fixed_timestamps)
        frames = [f for f in frames if float(f.stem) in ts_set]
    elif sample_every > 1:
        frames = frames[::sample_every]

    out_dir = Path(__file__).resolve().parents[1] / "results" / "depth_da2"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if enhancement == "raw" else f"_{enhancement}"
    out_csv = out_dir / f"{seq}{suffix}_depths.csv"

    rows = []
    t0 = time.time()
    for i, fpath in enumerate(frames):
        ts = float(fpath.stem)   # filename is unix timestamp
        img = cv2.imread(str(fpath), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        depth_map = infer_depth(processor, model, device, img_bgr)

        # mask out extreme/invalid values
        valid = (depth_map > 0.05) & (depth_map < MAX_DEPTH_M)
        if valid.sum() < 100:
            med = np.nan
            p25, p75 = np.nan, np.nan
        else:
            med = float(np.median(depth_map[valid]))
            p25 = float(np.percentile(depth_map[valid], 25))
            p75 = float(np.percentile(depth_map[valid], 75))

        # center 25% patch median (what we compare to rangefinder)
        h, w = depth_map.shape
        cy, cx = h // 2, w // 2
        patch_h, patch_w = h // 4, w // 4
        patch = depth_map[cy - patch_h:cy + patch_h, cx - patch_w:cx + patch_w]
        patch_valid = (patch > 0.05) & (patch < MAX_DEPTH_M)
        med_center = float(np.median(patch[patch_valid])) if patch_valid.sum() > 10 else np.nan

        rows.append({
            "timestamp": ts,
            "frame_idx": i,
            "median_depth_m": med,
            "p25_m": p25,
            "p75_m": p75,
            "median_center_m": med_center,
            "valid_pixels": int(valid.sum()),
        })

        if (i + 1) % 200 == 0:
            elapsed = time.time() - t0
            fps = (i + 1) / elapsed
            print(f"  [{seq}] {i+1}/{len(frames)} frames  {fps:.1f} fps  "
                  f"latest depth={med:.2f}m")

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    elapsed = time.time() - t0
    print(f"[{seq}] Done: {len(rows)} frames in {elapsed:.1f}s  "
          f"({len(rows)/elapsed:.1f} fps)  -> {out_csv}")
    return out_csv


def run_enhancement_sweep(seq: str, processor, model, device,
                           sample_every: int = 400) -> None:
    """Run DA-V2 on every enhancement variant and compare rangefinder correlation.

    Uses the same sampled timestamps for all variants (fair comparison).
    Produces a summary table + multi-panel comparison figure.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Step 1: get reference timestamps from the raw variant
    print(f"\n[sweep] Collecting reference timestamps from raw images...")
    seq_dir = ntnu_seq_dir(seq)
    raw_frames = sorted((seq_dir / "images").glob("*.png"))[::sample_every]
    ref_timestamps = [float(f.stem) for f in raw_frames]
    print(f"[sweep] {len(ref_timestamps)} reference frames")

    results = {}
    for enh in ENHANCEMENT_VARIANTS:
        img_dir = seq_dir / IMAGES_DIR_MAP[enh]
        if not img_dir.exists():
            print(f"[sweep] SKIP {enh} (dir not found: {img_dir})")
            continue
        print(f"\n[sweep] Running {enh}...")
        try:
            depths_csv = run_sequence(seq, processor, model, device,
                                      enhancement=enh,
                                      fixed_timestamps=ref_timestamps)
            val = validate_rangefinder(seq, depths_csv,
                                       tag=enh, save_fig=False)
            results[enh] = val
        except Exception as e:
            print(f"  ERROR: {e}")
            results[enh] = {"k": float("nan"), "r2": float("nan"), "std": float("nan"), "n": 0}

    # Print summary table
    print(f"\n{'='*60}")
    print(f"Enhancement sweep — DA-V2 vs Rangefinder ({seq})")
    print(f"{'='*60}")
    print(f"{'Enhancement':<16} {'k (da2/rf)':>12} {'R2':>8} {'std (m)':>10} {'n':>5}")
    print("-" * 60)
    for enh, r in results.items():
        flag = " <-- BEST" if r.get("r2", 0) == max(v.get("r2", 0) for v in results.values()) else ""
        print(f"{enh:<16} {r['k']:>12.3f} {r['r2']:>8.3f} {r['std']:>10.3f} {r['n']:>5}{flag}")

    # Comparison bar chart
    enhs = list(results.keys())
    r2_vals = [results[e].get("r2", 0) for e in enhs]
    k_vals  = [results[e].get("k", 0)  for e in enhs]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = ["steelblue" if r < 0.3 else "orange" if r < 0.6 else "green" for r in r2_vals]
    axes[0].bar(enhs, r2_vals, color=colors, edgecolor="black")
    axes[0].axhline(0.3, color="orange", lw=1.5, ls="--", label="threshold 0.3")
    axes[0].axhline(0.6, color="green", lw=1.5, ls="--", label="threshold 0.6")
    axes[0].set(title=f"R2 (DA-V2 vs rangefinder) — {seq}",
                xlabel="Enhancement", ylabel="R2")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3, axis="y")
    axes[0].set_ylim(0, 1)

    k_colors = ["green" if 0.5 <= k <= 2.0 else "red" for k in k_vals]
    axes[1].bar(enhs, k_vals, color=k_colors, edgecolor="black")
    axes[1].axhline(1.0, color="black", lw=1.5, ls="--", label="ideal k=1")
    axes[1].axhline(2.0, color="green", lw=1, ls=":", label="upper bound")
    axes[1].axhline(0.5, color="green", lw=1, ls=":", label="lower bound")
    axes[1].set(title=f"Scale k=DA2/RF — {seq}  (green=usable)",
                xlabel="Enhancement", ylabel="k")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3, axis="y")

    fig.suptitle(f"DA-V2 Depth Quality vs Rangefinder by Enhancement — {seq}", fontsize=13)
    plt.tight_layout()

    out_fig_dir = Path(__file__).resolve().parents[1] / "paper_assets" / "figures" / "stage6"
    out_fig_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_fig_dir / f"da2_enhancement_sweep_{seq}.png"
    plt.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"\nSweep figure saved: {out_png}")

    # Save results CSV
    out_dir = Path(__file__).resolve().parents[1] / "results" / "depth_da2"
    sweep_csv = out_dir / f"{seq}_sweep_results.csv"
    import csv
    with open(sweep_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["enhancement", "k", "r2", "std", "n"])
        w.writeheader()
        for enh, r in results.items():
            w.writerow({"enhancement": enh, **r})
    print(f"Sweep CSV saved: {sweep_csv}")


def validate_rangefinder(seq: str, depths_csv: Path,
                          tag: str = "", save_fig: bool = True) -> dict:
    """Compare DA-V2 center-patch depth vs rangefinder readings.

    Returns dict with bias k (da2 = k * rangefinder), std, n_pairs.
    Saves scatter plot to paper_assets/figures/stage6/ (if save_fig=True).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import linregress

    seq_dir = ntnu_seq_dir(seq)
    rf_df = pd.read_csv(seq_dir / "rangefinder.csv")
    da2_df = pd.read_csv(depths_csv)

    # filter rangefinder: valid readings only
    rf = rf_df[(rf_df["range_m"] >= RANGEFINDER_MIN) &
               (rf_df["range_m"] <= RANGEFINDER_MAX)].copy()

    # match timestamps: for each DA-V2 frame, find nearest rangefinder reading within 50ms
    da2_depths, rf_readings = [], []
    for _, row in da2_df.iterrows():
        if np.isnan(row["median_center_m"]):
            continue
        dt = np.abs(rf["timestamp"].values - row["timestamp"])
        idx = int(np.argmin(dt))
        if dt[idx] <= 0.05:
            da2_depths.append(row["median_center_m"])
            rf_readings.append(rf.iloc[idx]["range_m"])

    da2_depths = np.array(da2_depths)
    rf_readings = np.array(rf_readings)

    if len(da2_depths) < 5:
        print(f"  WARNING: only {len(da2_depths)} matched pairs -- cannot validate")
        return {"k": float("nan"), "std": float("nan"), "n": len(da2_depths), "r2": float("nan")}

    # fit da2 = k * rf (through origin)
    k = float(np.dot(da2_depths, rf_readings) / np.dot(rf_readings, rf_readings))
    residuals = da2_depths - k * rf_readings
    std = float(np.std(residuals))
    slope, intercept, r, _, _ = linregress(rf_readings, da2_depths)

    label = f" [{tag}]" if tag else ""
    print(f"\n=== Rangefinder Validation ({seq}{label}) ===")
    print(f"  Matched pairs : {len(da2_depths)}")
    print(f"  Scale k (da2/rf): {k:.3f}  (ideal = 1.0)")
    print(f"  Residual std  : {std:.3f} m")
    print(f"  Linear fit   : da2 = {slope:.3f} * rf + {intercept:.3f}  (R2={r**2:.3f})")
    print(f"  DA-V2 range  : {da2_depths.min():.2f} - {da2_depths.max():.2f} m")
    print(f"  RF range     : {rf_readings.min():.2f} - {rf_readings.max():.2f} m")

    if 0.5 <= k <= 2.0 and r**2 >= 0.3:
        print(f"  DECISION: k={k:.3f}, R2={r**2:.3f} -> DA-V2 USABLE as scale anchor")
    elif 0.5 <= k <= 2.0:
        print(f"  DECISION: k={k:.3f} ok but R2={r**2:.3f} low -> unreliable ordering")
    else:
        print(f"  DECISION: k={k:.3f} outside [0.5, 2.0] -> domain gap too large")

    if save_fig:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        lim = max(da2_depths.max(), rf_readings.max()) * 1.05

        axes[0].scatter(rf_readings, da2_depths, s=10, alpha=0.5, label="frames")
        xs = np.linspace(0, lim, 100)
        axes[0].plot(xs, xs, "k--", lw=1, label="ideal (y=x)")
        axes[0].plot(xs, k * xs, "r-", lw=1.5, label=f"fit: y={k:.3f}x")
        axes[0].set(xlabel="Rangefinder depth (m)", ylabel="DA-V2 center-patch depth (m)",
                    title=f"Scatter -- {seq}{label}\nk={k:.3f}, R2={r**2:.3f}, n={len(da2_depths)}")
        axes[0].legend(fontsize=8)
        axes[0].set_xlim(0, lim); axes[0].set_ylim(0, lim)
        axes[0].grid(True, alpha=0.3)

        axes[1].hist(residuals, bins=30, edgecolor="black")
        axes[1].axvline(0, color="r", lw=1.5, label="zero")
        axes[1].set(xlabel="Residual (m): da2 - k*rf", ylabel="Count",
                    title=f"Residuals  std={std:.3f}m")
        axes[1].legend(fontsize=8)
        axes[1].grid(True, alpha=0.3)

        fig.suptitle(f"Depth Anything V2 vs Rangefinder -- {seq}{label}", fontsize=13)
        plt.tight_layout()

        out_fig_dir = Path(__file__).resolve().parents[1] / "paper_assets" / "figures" / "stage6"
        out_fig_dir.mkdir(parents=True, exist_ok=True)
        fname = f"da2_vs_rangefinder_{seq}" + (f"_{tag}" if tag else "") + ".png"
        out_png = out_fig_dir / fname
        plt.savefig(out_png, dpi=130, bbox_inches="tight")
        plt.close()
        print(f"  Figure saved: {out_png}")

    return {"k": k, "std": std, "n": len(da2_depths), "r2": r ** 2}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq", choices=["mclab_1", "mclab_2", "all"], default="mclab_1")
    p.add_argument("--validate-rangefinder", action="store_true",
                   help="Compare DA-V2 depths vs rangefinder CSV after inference")
    p.add_argument("--sweep", action="store_true",
                   help="Run all enhancement variants and compare rangefinder correlation")
    p.add_argument("--enhancement", choices=ENHANCEMENT_VARIANTS, default="raw",
                   help="Which image variant to use (default=raw)")
    p.add_argument("--sample-every", type=int, default=1,
                   help="Only process every N-th frame (default=1 = all frames)")
    args = p.parse_args()

    seqs = ["mclab_1", "mclab_2"] if args.seq == "all" else [args.seq]

    processor, model, device = load_model()

    for seq in seqs:
        if args.sweep:
            run_enhancement_sweep(seq, processor, model, device,
                                  sample_every=args.sample_every)
        else:
            print(f"\n=== {seq} [{args.enhancement}] ===")
            depths_csv = run_sequence(seq, processor, model, device,
                                      sample_every=args.sample_every,
                                      enhancement=args.enhancement)
            if args.validate_rangefinder:
                validate_rangefinder(seq, depths_csv)


if __name__ == "__main__":
    main()
