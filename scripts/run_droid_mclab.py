"""
Run DROID-SLAM on NTNU MCLab underwater sequences (raw, no enhancement).

Usage:
    python scripts/run_droid_mclab.py --seq mclab_1
    python scripts/run_droid_mclab.py --seq mclab_2
    python scripts/run_droid_mclab.py --all
"""
import os
import sys
import argparse
import time
import json
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import cv2
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "external" / "DROID-SLAM"))
sys.path.insert(0, str(ROOT / "external" / "DROID-SLAM" / "droid_slam"))

# Register DLL directories before importing CUDA extensions (Windows requirement)
_torch_lib = Path(torch.__file__).parent / "lib"
if _torch_lib.exists():
    os.add_dll_directory(str(_torch_lib))
_cuda_bin = Path("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin")
if _cuda_bin.exists():
    os.add_dll_directory(str(_cuda_bin))

from droid import Droid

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


# ── Constants ─────────────────────────────────────────────────────────────────
DROID_WEIGHTS = ROOT / "external" / "DROID-SLAM" / "checkpoints" / "droid.pth"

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


# ── GT helpers (same as run_dpvo_mclab) ───────────────────────────────────────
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


# ── DROID image stream (undistorted) ──────────────────────────────────────────
def make_image_stream(image_files, map1, map2, K_new, target_pixels=384*512,
                      classical_fn=None, is_color_source=False):
    """Generator: yields (t, image_tensor, intrinsics_tensor) for DROID-SLAM.

    DROID expects images resized so that h*w ~= target_pixels with h,w divisible by 8.

    Args:
        classical_fn: optional runtime enhancement applied AFTER undistortion (BGR uint8 in/out)
        is_color_source: True if input PNGs are RGB (learning-enhanced); False for grayscale raw
    """
    fx0, fy0 = K_new[0, 0], K_new[1, 1]
    cx0, cy0 = K_new[0, 2], K_new[1, 2]
    h0, w0 = IMG_SIZE[1], IMG_SIZE[0]

    h1 = int(h0 * np.sqrt(target_pixels / (h0 * w0)))
    w1 = int(w0 * np.sqrt(target_pixels / (h0 * w0)))
    h1 -= h1 % 8
    w1 -= w1 % 8
    sx = w1 / w0
    sy = h1 / h0
    fx, fy = fx0 * sx, fy0 * sy
    cx, cy = cx0 * sx, cy0 * sy

    for t, imfile in enumerate(image_files):
        if is_color_source:
            img = cv2.imread(str(imfile), cv2.IMREAD_COLOR)
            if img is None:
                continue
            img_undist = undistort_image(img, map1, map2)
            img_bgr = img_undist
        else:
            img_gray = cv2.imread(str(imfile), cv2.IMREAD_GRAYSCALE)
            if img_gray is None:
                continue
            img_undist = undistort_image(img_gray, map1, map2)
            img_bgr = cv2.cvtColor(img_undist, cv2.COLOR_GRAY2BGR)

        if classical_fn is not None:
            img_bgr = classical_fn(img_bgr)

        img_resized = cv2.resize(img_bgr, (w1, h1))
        image = torch.as_tensor(img_resized).permute(2, 0, 1)  # (3, h1, w1)
        intrinsics = torch.as_tensor([fx, fy, cx, cy], dtype=torch.float32)
        yield t, image[None], intrinsics


def measure_classical_fps(classical_fn, sample_paths, map1, map2, n=200):
    """Time classical enhancement on a sample of frames. Returns fps."""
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


def make_droid_args(image_size):
    """Construct the args namespace Droid expects."""
    return SimpleNamespace(
        weights=str(DROID_WEIGHTS),
        buffer=512,
        image_size=image_size,
        disable_vis=True,
        beta=0.3,
        filter_thresh=2.4,
        warmup=8,
        keyframe_thresh=4.0,
        frontend_thresh=16.0,
        frontend_window=25,
        frontend_radius=2,
        frontend_nms=1,
        backend_thresh=22.0,
        backend_radius=2,
        backend_nms=3,
        upsample=False,
        stereo=False,
        asynchronous=False,
        frontend_device="cuda",
        backend_device="cuda",
    )


# ── Main run ──────────────────────────────────────────────────────────────────
def run_droid(seq_name: str, seq_dir: Path, out_dir: Path, stride: int = 1,
              enhancement: str = "none"):
    print(f"\n{'='*60}\nDROID-SLAM on {seq_name} | enhancement={enhancement}\n{'='*60}")
    sys.stdout.flush()

    K_new, map1, map2 = undistort_maps_for(seq_name)
    print(f"K_new: fx={K_new[0,0]:.2f} fy={K_new[1,1]:.2f} "
          f"cx={K_new[0,2]:.2f} cy={K_new[1,2]:.2f}")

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
    else:  # none / raw
        img_dir = seq_dir / "images"

    img_stamps_all = load_timestamps(seq_dir)
    gt_stamps, gt_poses = load_groundtruth(seq_dir)
    image_files = sorted(img_dir.glob("*.png"))[::stride]
    img_stamps = img_stamps_all[::stride]
    n_images = len(image_files)
    print(f"Images: {n_images} (stride={stride}) | GT poses: {len(gt_stamps)} | source: {img_dir.name}")
    sys.stdout.flush()

    if classical_fn is not None:
        enh_fps = measure_classical_fps(classical_fn, image_files, map1, map2, n=200)
        print(f"  Classical enhancement FPS (sampled 200): {enh_fps:.2f}")

    # First pass: find image_size by inspecting the stream once
    stream_iter = make_image_stream(image_files, map1, map2, K_new,
                                    classical_fn=classical_fn,
                                    is_color_source=is_color_source)
    t0, image0, intrinsics0 = next(stream_iter)
    image_size = [image0.shape[2], image0.shape[3]]  # (h, w) per DROID convention
    print(f"DROID image size: {image_size}")

    args = make_droid_args(image_size)
    droid = Droid(args)

    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()

    # First frame
    droid.track(t0, image0, intrinsics=intrinsics0)
    # Remaining frames
    for t, image, intrinsics in stream_iter:
        droid.track(t, image, intrinsics=intrinsics)
        if (t + 1) % 500 == 0:
            mem = torch.cuda.max_memory_allocated() / 1e6
            elapsed = time.time() - t_start
            fps = (t + 1) / elapsed
            print(f"  Frame {t+1}/{n_images} | {fps:.1f} fps | GPU {mem:.0f} MB")
            sys.stdout.flush()

    t_elapsed = time.time() - t_start
    fps = n_images / t_elapsed
    gpu_mem_peak = torch.cuda.max_memory_allocated() / 1e6
    print(f"Tracking done: {n_images} frames in {t_elapsed:.1f}s ({fps:.1f} fps), "
          f"peak GPU {gpu_mem_peak:.0f} MB")
    sys.stdout.flush()

    # terminate() needs a fresh stream — replay
    stream_again = make_image_stream(image_files, map1, map2, K_new,
                                     classical_fn=classical_fn,
                                     is_color_source=is_color_source)
    traj_est = droid.terminate(stream_again)  # (N, 7) — quaternion convention?
    traj_est = np.asarray(traj_est)
    print(f"DROID trajectory: {traj_est.shape}")

    # DROID returns (tx, ty, tz, qx, qy, qz, qw) per pose
    pred_xyz = traj_est[:, :3]
    pred_quat = traj_est[:, 3:7]

    # Match every kept frame to its real timestamp
    n_pred = traj_est.shape[0]
    if n_pred != len(img_stamps):
        print(f"WARN: pred {n_pred} != img stamps {len(img_stamps)}; "
              f"truncating to min")
        m = min(n_pred, len(img_stamps))
        pred_xyz = pred_xyz[:m]; pred_quat = pred_quat[:m]
        pred_ts = img_stamps[:m]
    else:
        pred_ts = img_stamps

    gt_matched, valid = match_timestamps(pred_ts, gt_stamps, gt_poses)
    valid_idx = np.where(valid)[0]
    print(f"GT matches: {len(valid_idx)} / {len(pred_ts)}")
    if len(valid_idx) < 10:
        print("ERROR: too few GT matches")
        return None

    pred_xyz_v = pred_xyz[valid_idx]
    pred_quat_v = pred_quat[valid_idx]
    gt_xyz_v = gt_matched[valid_idx, :3]
    gt_quat_v = gt_matched[valid_idx, 3:7]
    pred_traj_full = np.concatenate([pred_xyz_v, pred_quat_v], axis=1)
    gt_traj_full = np.concatenate([gt_xyz_v, gt_quat_v], axis=1)

    ate_results = compute_ate(pred_xyz_v, gt_xyz_v)
    pred_T = [quat_to_pose_matrix(*row) for row in pred_traj_full]
    gt_T   = [quat_to_pose_matrix(*row) for row in gt_traj_full]
    rpe_results = compute_rpe(pred_T, gt_T)

    # Save
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(out_dir / "pred_poses.txt", pred_traj_full,
               header="tx ty tz qx qy qz qw", comments="")
    np.savetxt(out_dir / "gt_poses_matched.txt", gt_traj_full,
               header="tx ty tz qx qy qz qw", comments="")

    if enh_fps is not None and enh_fps > 0:
        combined_fps = float(1.0 / (1.0 / enh_fps + 1.0 / fps))
    else:
        combined_fps = float(fps)

    metrics = {
        "sequence": seq_name,
        "model": "DROID-SLAM",
        "enhancement": enhancement,
        "n_frames": n_images,
        "n_matched": int(len(valid_idx)),
        "ate_rmse": float(ate_results["rmse"]),
        "ate_mean": float(ate_results["mean"]),
        "ate_median": float(ate_results["median"]),
        "scale": float(ate_results["scale"]),
        "rpe_trans_rmse": float(rpe_results["trans_rmse"]),
        "rpe_rot_rmse_deg": float(rpe_results["rot_rmse"]),
        "inference_fps": float(fps),
        "enhancement_fps": float(enh_fps) if enh_fps else None,
        "combined_fps": combined_fps,
        "gpu_mem_peak_mb": float(gpu_mem_peak),
        "runtime_s": float(t_elapsed),
        "intrinsics": "underwater_kalibr_undistorted",
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n--- Results: {seq_name} ---")
    print(f"ATE RMSE:  {metrics['ate_rmse']:.4f} m")
    print(f"ATE Mean:  {metrics['ate_mean']:.4f} m")
    print(f"Scale:     {metrics['scale']:.4f}")
    print(f"RPE Trans: {metrics['rpe_trans_rmse']:.4f} m/frame")
    print(f"RPE Rot:   {metrics['rpe_rot_rmse_deg']:.2f} deg/frame")
    print(f"FPS:       {metrics['inference_fps']:.1f}")
    if metrics.get("enhancement_fps"):
        print(f"Enh FPS:   {metrics['enhancement_fps']:.1f}")
        print(f"Combined:  {metrics['combined_fps']:.2f}")
    print(f"Saved to {out_dir}")

    try:
        from scripts.plot_results import plot_one
        plot_one(out_dir)
    except Exception as e:
        print(f"  (plot skipped: {e})")
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", choices=list(SEQUENCES.keys()))
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--enhancement", default="none", choices=sorted(ALL_ENHANCEMENTS))
    parser.add_argument("--out_root", default=None,
                        help="default results/droid_slam_mclab[_<enh>]")
    args = parser.parse_args()

    targets = list(MCLAB_SEQS) if args.all else [args.seq]
    if args.out_root:
        out_root = Path(args.out_root)
    elif args.enhancement == "none":
        out_root = ROOT / "results" / "droid_slam_mclab"
    else:
        out_root = ROOT / "results" / f"droid_slam_mclab_{args.enhancement}"

    for seq in targets:
        if seq is None:
            parser.print_help(); sys.exit(1)
        run_droid(seq, SEQUENCES[seq], out_root / seq,
                  stride=args.stride, enhancement=args.enhancement)


if __name__ == "__main__":
    torch.multiprocessing.set_start_method("spawn", force=True)
    warnings.filterwarnings("ignore", category=UserWarning)
    main()
