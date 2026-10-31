"""
Run DPVO on NTNU MCLab underwater sequences.

Usage:
    python scripts/run_dpvo_mclab.py --seq mclab_1
    python scripts/run_dpvo_mclab.py --seq mclab_2
    python scripts/run_dpvo_mclab.py --all
"""
import os
import sys
import argparse
import time
import json
import warnings
from pathlib import Path

import numpy as np
import cv2
import torch

# Add project root to path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "external" / "DPVO"))

# Register DLL directories before importing CUDA extensions (Windows requirement)
_torch_lib = Path(torch.__file__).parent / "lib"
if _torch_lib.exists():
    os.add_dll_directory(str(_torch_lib))
_cuda_bin = Path("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin")
if _cuda_bin.exists():
    os.add_dll_directory(str(_cuda_bin))

from dpvo.config import cfg as dpvo_cfg
from dpvo.dpvo import DPVO

from src.evaluation.metrics import compute_ate, compute_rpe
from src.utils.undistort import build_undistort_maps, undistort_image
from src.utils.trajectory import quat_to_pose_matrix
from src.utils.enhance import enhance_clahe, enhance_he_denoise, enhance_clahe_sharpen
from src.utils.paths import ntnu_data_root


# Enhancement registries
CLASSICAL_FNS = {
    "clahe":         enhance_clahe,
    "he_denoise":    enhance_he_denoise,
    "clahe_sharpen": enhance_clahe_sharpen,
}
LEARNING_METHODS = {"funiegan", "ushape", "semiuir"}
ALL_ENHANCEMENTS = {"none", *CLASSICAL_FNS.keys(), *LEARNING_METHODS}

warnings.filterwarnings("ignore")


# ── Constants ─────────────────────────────────────────────────────────────────
DPVO_WEIGHTS = ROOT / "external" / "DPVO" / "dpvo.pth"
DPVO_CONFIG  = ROOT / "external" / "DPVO" / "config" / "default.yaml"

_NTNU_ROOT = ntnu_data_root()
SEQUENCES = {
    "mclab_1": _NTNU_ROOT / "mclab_1",
    "mclab_2": _NTNU_ROOT / "mclab_2",
    # NTNU subset-3 "Dumbbell" (Dec 2023, dim lighting E0+O1) with MOTION-CAPTURE ground truth.
    # Only selectable with --seq dumbbell (never part of --all); use --out-dir results/mocap/<system>_<stream>.
    "dumbbell": _NTNU_ROOT / "dumbbell",
    # HAUD (Song et al., IEEE Sensors 2021): ZED2 left camera, Vicon ground truth. Extract with scripts/extract_haud.py.
    **{f"haud_{i:02d}": _NTNU_ROOT / f"haud_{i:02d}" for i in range(1, 11)},
    # NTNU subset-3 motion-capture trajectories 01-06 (same vehicle/calibration as mclab). Extract with scripts/extract_ntnu_mclab.py --bag mocap_NN.
    **{f"mocap_{i:02d}": _NTNU_ROOT / f"mocap_{i:02d}" for i in range(1, 7)},
}
# Per-dataset calibration. Default (NTNU): equidistant fisheye, K_RAW / D_COEFFS / IMG_SIZE below.
HAUD_K = [[356.9395, 0.0, 336.8249], [0.0, 356.9283, 197.6402], [0.0, 0.0, 1.0]]   # CalibFiles/camera_calib.yaml cam0
HAUD_D = [0.2420, 0.2928, 0.0065, -0.00063]                                          # radtan k1 k2 p1 p2
HAUD_SIZE = (672, 376)


def undistort_maps_for(seq_name):
    """(K_new, map1, map2) for the dataset a sequence belongs to."""
    import numpy as _np
    if seq_name.startswith("haud_"):
        from src.utils.undistort import build_undistort_maps_radtan
        return build_undistort_maps_radtan(_np.array(HAUD_K), _np.array(HAUD_D), HAUD_SIZE)
    return build_undistort_maps(K_RAW, D_COEFFS, IMG_SIZE)
MCLAB_SEQS = ["mclab_1", "mclab_2"]

# Underwater Kalibr intrinsics (equidistant fisheye)
K_RAW = np.array([
    [460.1163,    0.0,    357.8825],
    [   0.0,    460.4372, 266.4372],
    [   0.0,      0.0,      1.0  ],
], dtype=np.float64)
D_COEFFS = np.array([0.04816514, 0.17073599, -0.30080163, 0.47220233], dtype=np.float64)
IMG_SIZE = (720, 540)  # (width, height)


# ── Ground truth loading ──────────────────────────────────────────────────────
def load_groundtruth(seq_dir: Path):
    stamps, poses = [], []
    with open(seq_dir / "groundtruth.tum") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            vals = list(map(float, line.split()))
            stamps.append(vals[0])
            poses.append(vals[1:8])
    return np.array(stamps), np.array(poses)


def load_timestamps(seq_dir: Path):
    stamps = []
    with open(seq_dir / "timestamps.txt") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                stamps.append(float(line.split()[0]))
    return np.array(stamps)


def match_timestamps(img_stamps, gt_stamps, gt_poses, max_dt=0.05):
    matched, valid = [], []
    for ts in img_stamps:
        idx = np.argmin(np.abs(gt_stamps - ts))
        if np.abs(gt_stamps[idx] - ts) <= max_dt:
            matched.append(gt_poses[idx])
            valid.append(True)
        else:
            matched.append(np.zeros(7))
            valid.append(False)
    return np.array(matched), np.array(valid)


# ── Main run function ─────────────────────────────────────────────────────────
def _measure_classical_fps(classical_fn, sample_paths, map1, map2, n=200):
    sample = sample_paths[:n] if len(sample_paths) >= n else sample_paths
    times = []
    for p in sample:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = undistort_image(img, map1, map2)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        t0 = time.time()
        _ = classical_fn(img)
        times.append(time.time() - t0)
    return float(1.0 / np.mean(times)) if times else None


@torch.no_grad()
def run_dpvo(seq_name: str, seq_dir: Path, out_dir: Path, stride: int = 1,
             enhancement: str = "none"):
    print(f"\n{'='*60}")
    print(f"DPVO on {seq_name} | enhancement={enhancement}")
    print(f"{'='*60}")
    sys.stdout.flush()

    # Precompute undistortion maps
    K_new, map1, map2 = undistort_maps_for(seq_name)
    fx = K_new[0, 0]; fy = K_new[1, 1]
    cx = K_new[0, 2]; cy = K_new[1, 2]
    intrinsics_np = np.array([fx, fy, cx, cy], dtype=np.float32)
    print(f"K_new: fx={fx:.2f} fy={fy:.2f} cx={cx:.2f} cy={cy:.2f}")

    # Resolve enhancement: image source dir + classical_fn + enh_fps
    classical_fn = None
    enh_fps = None
    is_color_source = False
    if enhancement in CLASSICAL_FNS:
        img_dir = seq_dir / "images"
        classical_fn = CLASSICAL_FNS[enhancement]
    elif enhancement in LEARNING_METHODS:
        img_dir = seq_dir / f"images_{enhancement}"
        if not img_dir.exists():
            raise FileNotFoundError(f"Pre-enhanced images missing: {img_dir}")
        is_color_source = True
        timing_path = seq_dir / f"timing_{enhancement}.json"
        if timing_path.exists():
            timing = json.load(open(timing_path))
            enh_fps = float(timing.get("model_fps", timing.get("end_to_end_fps", 0.0)))
            print(f"  Enhancement FPS (from {timing_path.name}): {enh_fps:.2f}")
    else:
        img_dir = seq_dir / "images"

    # Load timestamps + GT
    img_stamps = load_timestamps(seq_dir)
    gt_stamps, gt_poses = load_groundtruth(seq_dir)
    image_files = sorted(img_dir.glob("*.png"))[::stride]
    n_images = len(image_files)
    print(f"Images: {n_images} (stride={stride}) | GT poses: {len(gt_stamps)} | source: {img_dir.name}")
    sys.stdout.flush()

    if classical_fn is not None:
        enh_fps = _measure_classical_fps(classical_fn, image_files, map1, map2, n=200)
        print(f"  Classical enhancement FPS (sampled 200): {enh_fps:.2f}")

    # Setup DPVO config
    dpvo_cfg.merge_from_file(str(DPVO_CONFIG))

    # Determine image dimensions from first frame
    if is_color_source:
        img0 = cv2.imread(str(image_files[0]), cv2.IMREAD_COLOR)
        img0 = undistort_image(img0, map1, map2)
    else:
        img0_gray = cv2.imread(str(image_files[0]), cv2.IMREAD_GRAYSCALE)
        img0 = undistort_image(img0_gray, map1, map2)
    H, W = img0.shape[:2]
    H = H - H % 16
    W = W - W % 16
    print(f"Image size (cropped to 16x): {W}x{H}")

    # Init DPVO
    slam = DPVO(dpvo_cfg, str(DPVO_WEIGHTS), ht=H, wd=W, viz=False)
    intrinsics_t = torch.from_numpy(intrinsics_np).cuda()
    print("DPVO initialized")
    sys.stdout.flush()

    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    img_stamps_strided = img_stamps[::stride]

    for frame_idx, imfile in enumerate(image_files):
        # Load + undistort
        if is_color_source:
            img = cv2.imread(str(imfile), cv2.IMREAD_COLOR)
            if img is None:
                continue
            img_bgr = undistort_image(img, map1, map2)
        else:
            img_gray = cv2.imread(str(imfile), cv2.IMREAD_GRAYSCALE)
            if img_gray is None:
                continue
            img_bgr = cv2.cvtColor(undistort_image(img_gray, map1, map2),
                                    cv2.COLOR_GRAY2BGR)
        if classical_fn is not None:
            img_bgr = classical_fn(img_bgr)
        img_bgr = img_bgr[:H, :W]

        image_t = torch.from_numpy(img_bgr).permute(2, 0, 1).cuda()
        slam(frame_idx, image_t, intrinsics_t)

        if (frame_idx + 1) % 500 == 0:
            mem = torch.cuda.max_memory_allocated() / 1e6
            elapsed = time.time() - t_start
            fps = (frame_idx + 1) / elapsed
            print(f"  Frame {frame_idx+1}/{n_images} | {fps:.1f} fps | GPU {mem:.0f} MB")
            sys.stdout.flush()

    t_elapsed = time.time() - t_start
    n_frames = len(image_files)
    fps = n_frames / t_elapsed
    gpu_mem_peak = torch.cuda.max_memory_allocated() / 1e6
    print(f"Done: {n_frames} frames in {t_elapsed:.1f}s ({fps:.1f} fps)")
    sys.stdout.flush()

    # Extract trajectory
    (pred_poses, pred_tstamps) = slam.terminate()
    pred_poses = np.array(pred_poses)       # (N, 7) [tx,ty,tz,qx,qy,qz,qw]
    pred_tstamps = np.array(pred_tstamps, dtype=int)  # frame indices
    print(f"Predicted poses: {pred_poses.shape}")

    # Map frame indices → real timestamps
    pred_ts_real = np.array([
        img_stamps_strided[i] if i < len(img_stamps_strided) else img_stamps_strided[-1]
        for i in pred_tstamps
    ])

    # Match predicted timestamps to GT
    gt_matched, valid_mask = match_timestamps(pred_ts_real, gt_stamps, gt_poses)
    valid_idx = np.where(valid_mask)[0]
    print(f"GT matches: {len(valid_idx)} / {len(pred_tstamps)}")

    if len(valid_idx) < 10:
        print("ERROR: too few GT matches")
        return None

    pred_xyz  = pred_poses[valid_idx, :3]
    pred_quat = pred_poses[valid_idx, 3:7]
    gt_xyz    = gt_matched[valid_idx, :3]
    gt_quat   = gt_matched[valid_idx, 3:7]

    pred_traj = np.concatenate([pred_xyz, pred_quat], axis=1)
    gt_traj   = np.concatenate([gt_xyz,   gt_quat  ], axis=1)

    ate_results = compute_ate(pred_xyz, gt_xyz)
    pred_T = [quat_to_pose_matrix(*row) for row in pred_traj]
    gt_T   = [quat_to_pose_matrix(*row) for row in gt_traj]
    rpe_results = compute_rpe(pred_T, gt_T)

    traj_len = float(np.sum(np.linalg.norm(np.diff(gt_xyz, axis=0), axis=1)))
    ate_rel  = ate_results["rmse"] / traj_len * 100.0 if traj_len > 0 else 0.0
    scale    = ate_results.get("scale", 1.0)
    tracking = len(valid_idx) / n_frames * 100.0

    print(f"\n--- Results: {seq_name} ---")
    print(f"  ATE RMSE:  {ate_results['rmse']:.3f} m  ({ate_rel:.1f}% of {traj_len:.1f}m)")
    print(f"  Scale:     {scale:.3f}")
    print(f"  RPE trans: {rpe_results['trans_rmse']:.4f} m/frame")
    print(f"  RPE rot:   {rpe_results['rot_rmse']:.3f} deg/frame")
    print(f"  Tracking:  {tracking:.1f}%")
    print(f"  FPS:       {fps:.1f}")
    print(f"  GPU peak:  {gpu_mem_peak:.0f} MB")
    sys.stdout.flush()

    # Save
    out_dir.mkdir(parents=True, exist_ok=True)
    if enh_fps is not None and enh_fps > 0:
        combined_fps = float(1.0 / (1.0 / enh_fps + 1.0 / fps))
    else:
        combined_fps = float(fps)

    metrics = {
        "sequence": seq_name,
        "model": "DPVO",
        "enhancement": enhancement,
        "n_frames": int(n_frames),
        "n_matched": int(len(valid_idx)),
        "traj_length_m": float(traj_len),
        "ate_rmse": float(ate_results["rmse"]),
        "ate_mean": float(ate_results["mean"]),
        "ate_median": float(ate_results.get("median", 0.0)),
        "ate_rel_pct": float(ate_rel),
        "scale": float(scale),
        "rpe_trans_rmse": float(rpe_results["trans_rmse"]),
        "rpe_rot_rmse":   float(rpe_results["rot_rmse"]),
        "tracking_rate_pct": float(tracking),
        "inference_fps": float(fps),
        "enhancement_fps": float(enh_fps) if enh_fps else None,
        "combined_fps": combined_fps,
        "gpu_mem_peak_mb": float(gpu_mem_peak),
        "runtime_s": float(t_elapsed),
    }
    with open(out_dir / f"{seq_name}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    with open(out_dir / f"{seq_name}_pred_poses.txt", "w") as f:
        for ts, pose in zip(pred_ts_real, pred_poses):
            f.write(f"{ts:.6f} {pose[0]:.6f} {pose[1]:.6f} {pose[2]:.6f} "
                    f"{pose[3]:.6f} {pose[4]:.6f} {pose[5]:.6f} {pose[6]:.6f}\n")

    # Standard format for plot_results.py — per-seq subdir
    seq_subdir = out_dir / seq_name
    seq_subdir.mkdir(parents=True, exist_ok=True)
    np.savetxt(seq_subdir / "pred_poses.txt", pred_traj,
               header="tx ty tz qx qy qz qw", comments="")
    np.savetxt(seq_subdir / "gt_poses_matched.txt", gt_traj,
               header="tx ty tz qx qy qz qw", comments="")

    print(f"Saved to {out_dir}")
    try:
        from scripts.plot_results import plot_one
        plot_one(seq_subdir)
    except Exception as e:
        print(f"  (plot skipped: {e})")
    return metrics


# ── CLI ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", choices=list(SEQUENCES.keys()))
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--enhancement", default="none", choices=sorted(ALL_ENHANCEMENTS))
    parser.add_argument("--out-dir", default=None,
                        help="default results/dpvo_mclab[_<enh>]")
    args = parser.parse_args()

    if not args.all and args.seq is None:
        parser.error("Specify --seq or --all")

    seqs = list(MCLAB_SEQS) if args.all else [args.seq]
    if args.out_dir:
        out_dir = Path(args.out_dir)
    elif args.enhancement == "none":
        out_dir = ROOT / "results" / "dpvo_mclab"
    else:
        out_dir = ROOT / "results" / f"dpvo_mclab_{args.enhancement}"

    all_metrics = {}
    for seq in seqs:
        seq_dir = SEQUENCES[seq]
        if not seq_dir.exists():
            print(f"WARNING: {seq_dir} not found, skipping")
            continue
        m = run_dpvo(seq, seq_dir, out_dir, stride=args.stride,
                     enhancement=args.enhancement)
        if m:
            all_metrics[seq] = m

    if len(all_metrics) >= 2:
        print("\n" + "="*60)
        print(f"SUMMARY  (enhancement={args.enhancement})")
        print("="*60)
        print(f"{'Seq':<12} {'ATE RMSE':>10} {'Scale':>8} {'RPE-t':>8} {'RPE-r':>8} {'FPS':>6} {'Combined':>9}")
        for seq, m in all_metrics.items():
            print(f"{seq:<12} {m['ate_rmse']:>10.3f} {m['scale']:>8.3f} "
                  f"{m['rpe_trans_rmse']:>8.4f} {m['rpe_rot_rmse']:>8.3f} "
                  f"{m['inference_fps']:>6.1f} {m['combined_fps']:>9.2f}")
        mean_ate = np.mean([m["ate_rmse"] for m in all_metrics.values()])
        print(f"{'Mean':<12} {mean_ate:>10.3f}")


if __name__ == "__main__":
    main()
