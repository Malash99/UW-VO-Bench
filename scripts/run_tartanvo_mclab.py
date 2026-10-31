"""
Run TartanVO on NTNU MCLab underwater dataset.

Usage:
    # Original run (air intrinsics, no undistortion) — reproduces exp_003
    python scripts/run_tartanvo_mclab.py --sequence mclab_1
    python scripts/run_tartanvo_mclab.py --all

    # Corrected run (underwater intrinsics + fisheye undistortion) — exp_003b
    python scripts/run_tartanvo_mclab.py --all --undistort

    # Quick sanity check
    python scripts/run_tartanvo_mclab.py --sequence mclab_1 --max_frames 500
"""

import argparse
import json
import os
import sys
import time
import numpy as np
import cv2
import yaml
import torch
from torch.utils.data import Dataset, DataLoader

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
TARTANVO_DIR = os.path.join(PROJECT_ROOT, "external", "tartanvo")
sys.path.insert(0, TARTANVO_DIR)

from src.datasets.ntnu_bench import NTNUSequence
from src.evaluation.metrics import compute_ate, compute_rpe, poses_to_positions, umeyama_alignment
from src.utils.trajectory import plot_trajectory, quat_to_pose_matrix
from src.utils.undistort import build_undistort_maps, undistort_image
from src.utils.paths import ntnu_data_root

_NTNU_ROOT = ntnu_data_root()
MCLAB_DATA = {
    "mclab_1": str(_NTNU_ROOT / "mclab_1"),
    "mclab_2": str(_NTNU_ROOT / "mclab_2"),
}
# NTNU subset-3 "Dumbbell" (motion-capture ground truth). Only via --sequence dumbbell, never part of --all.
MOCAP_DATA = {"dumbbell": str(_NTNU_ROOT / "dumbbell"), **{f"haud_{i:02d}": str(_NTNU_ROOT / f"haud_{i:02d}") for i in range(1, 11)},
              **{f"mocap_{i:02d}": str(_NTNU_ROOT / f"mocap_{i:02d}") for i in range(1, 7)}}
# HAUD ZED2 left camera (CalibFiles/camera_calib.yaml), pinhole + radtan, calibrated under water
HAUD_INTRINSICS = {"fx": 356.9395, "fy": 356.9283, "cx": 336.8249, "cy": 197.6402, "width": 672, "height": 376,
                   "distortion_model": "radtan", "distortion_coeffs": [0.2420, 0.2928, 0.0065, -0.00063]}


def load_underwater_intrinsics() -> dict:
    """Load the Kalibr-calibrated underwater intrinsics from configs/paths.yaml."""
    cfg_path = os.path.join(PROJECT_ROOT, "configs", "paths.yaml")
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    return cfg["ntnu_mclab_intrinsics_underwater"]


class MCLabTartanVODataset(Dataset):
    """Wraps MCLab NTNU data for TartanVO's expected format."""

    def __init__(self, ntnu_seq: NTNUSequence, crop_size=(448, 640), undistort: bool = False,
                 gt_scale: bool = True, all_frames: bool = False):
        """gt_scale=True (legacy, exp_003b/006/007) feeds the GT per-frame translation norm to
        TartanVO via the 'motion' key, which TartanVO.py uses to RESCALE its predicted translation.
        That injects ground-truth speed into the prediction (see paper_assets/reports/
        audit_2026-08-27.md). gt_scale=False = scale-free inference (exp_190+)."""
        self.seq = ntnu_seq
        self.gt_scale = gt_scale
        self.crop_h, self.crop_w = crop_size
        # all_frames=True (audit 2026-09-01, finding M3): iterate EVERY image in timestamps.txt, not only
        # the pGT-matched subset exposed by NTNUSequence.valid_indices. Requires gt_scale=False.
        self.all_frames = all_frames
        if all_frames and gt_scale:
            raise ValueError("all_frames=True requires gt_scale=False (no per-frame GT motion for unmatched frames)")
        self.N = (len(ntnu_seq.timestamps) if all_frames else len(ntnu_seq)) - 1
        self.do_undistort = undistort
        self.map1 = self.map2 = None

        intr = ntnu_seq.get_intrinsics()

        if undistort:
            K_raw = np.array([[intr["fx"], 0, intr["cx"]],
                               [0, intr["fy"], intr["cy"]],
                               [0, 0, 1]], dtype=np.float64)
            D = np.array(intr["distortion_coeffs"], dtype=np.float64)
            image_size = (intr["width"], intr["height"])
            if intr.get("distortion_model") == "radtan":
                from src.utils.undistort import build_undistort_maps_radtan
                self.K_new, self.map1, self.map2 = build_undistort_maps_radtan(K_raw, D, image_size)
            else:
                self.K_new, self.map1, self.map2 = build_undistort_maps(K_raw, D, image_size)
            # Use the new pinhole matrix values as effective intrinsics
            self.focalx = float(self.K_new[0, 0])
            self.focaly = float(self.K_new[1, 1])
            self.centerx = float(self.K_new[0, 2])
            self.centery = float(self.K_new[1, 2])
        else:
            self.focalx = intr["fx"]
            self.focaly = intr["fy"]
            self.centerx = intr["cx"]
            self.centery = intr["cy"]

        self.orig_w = intr["width"]
        self.orig_h = intr["height"]
        # If the frame is smaller than the crop (HAUD 672x376 < 640x448), _load_and_preprocess upscales it by a
        # fixed factor before cropping; the intrinsics must be scaled by the same factor (bug fixed 2026-10-08).
        if self.orig_h < self.crop_h or self.orig_w < self.crop_w:
            s_up = max(self.crop_h / self.orig_h, self.crop_w / self.orig_w)
            new_w, new_h = int(self.orig_w * s_up) + 1, int(self.orig_h * s_up) + 1
            self.focalx *= new_w / self.orig_w; self.centerx *= new_w / self.orig_w
            self.focaly *= new_h / self.orig_h; self.centery *= new_h / self.orig_h
            self.orig_w, self.orig_h = new_w, new_h
        self.enhance_fn = None

        gt_poses = ntnu_seq.get_gt_poses()
        self.gt_motions = []
        for i in range(len(gt_poses) - 1):
            T_rel = np.linalg.inv(gt_poses[i]) @ gt_poses[i + 1]
            self.gt_motions.append(T_rel[:3, 3])

    def __len__(self):
        return self.N

    def _load_and_preprocess(self, idx):
        img_path = self.seq.image_files[idx] if self.all_frames else self.seq.get_image_path(idx)
        img = cv2.imread(img_path)
        if img is None:
            raise RuntimeError(f"Failed to load: {img_path}")

        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        if self.do_undistort and self.map1 is not None:
            img = undistort_image(img, self.map1, self.map2)
        if self.enhance_fn is not None:
            img = self.enhance_fn(img)

        h, w = img.shape[:2]

        if h < self.crop_h or w < self.crop_w:
            scale = max(self.crop_h / h, self.crop_w / w)
            img = cv2.resize(img, (int(w * scale) + 1, int(h * scale) + 1))
            h, w = img.shape[:2]

        y1 = max(0, (h - self.crop_h) // 2)
        x1 = max(0, (w - self.crop_w) // 2)
        img = img[y1:y1 + self.crop_h, x1:x1 + self.crop_w]
        return img

    def _make_intrinsics_layer(self):
        w, h = self.crop_w // 4, self.crop_h // 4
        fx, fy = self.focalx / 4, self.focaly / 4
        cx = (self.centerx - (self.orig_w - self.crop_w) / 2) / 4
        cy = (self.centery - (self.orig_h - self.crop_h) / 2) / 4

        ww, hh = np.meshgrid(range(w), range(h))
        ww = (ww.astype(np.float32) - cx + 0.5) / fx
        hh = (hh.astype(np.float32) - cy + 0.5) / fy
        return np.stack((ww, hh)).transpose(1, 2, 0)

    def __getitem__(self, idx):
        img1 = self._load_and_preprocess(idx)
        img2 = self._load_and_preprocess(idx + 1)

        intrinsic_layer = self._make_intrinsics_layer()

        img1 = torch.from_numpy((img1.astype(np.float32) / 255.0).transpose(2, 0, 1))
        img2 = torch.from_numpy((img2.astype(np.float32) / 255.0).transpose(2, 0, 1))
        intrinsic = torch.from_numpy(intrinsic_layer.transpose(2, 0, 1).copy())

        sample = {"img1": img1, "img2": img2, "intrinsic": intrinsic}
        if self.gt_scale:
            gt_scale = np.linalg.norm(self.gt_motions[idx])
            sample["motion"] = np.array([gt_scale, 0, 0, 0, 0, 0], dtype=np.float32)
        return sample


def run_tartanvo_mclab(sequence: str, undistort: bool = False, max_frames=None,
                       images_subdir: str = "images", results_subdir: str = None,
                       gt_scale: bool = True, all_frames: bool = False, enhance: str = None):
    """Run TartanVO on one MCLab sequence.

    images_subdir: <ntnu_data_root>/<seq>/<images_subdir>/ — used to point at enhanced
        variants like 'images_funiegan'. Default 'images'.
    results_subdir: output dir name under results/. Defaults preserve the
        legacy names tartanvo_mclab[_undistorted].
    """

    from Datasets.transformation import ses2poses_quat
    from TartanVO import TartanVO

    if results_subdir is None:
        results_subdir = "tartanvo_mclab_undistorted" if undistort else "tartanvo_mclab"
    results_dir = os.path.join(PROJECT_ROOT, "results", results_subdir)

    data_dir = {**MCLAB_DATA, **MOCAP_DATA}[sequence]

    if undistort:
        uw_intr = HAUD_INTRINSICS if sequence.startswith("haud_") else load_underwater_intrinsics()
        seq = NTNUSequence(data_dir, intrinsics=uw_intr, images_subdir=images_subdir)
        intr_mode = "haud_radtan" if sequence.startswith("haud_") else "underwater_kalibr"
    else:
        seq = NTNUSequence(data_dir, images_subdir=images_subdir)
        intr_mode = "air_approximate"

    print(f"\n{'='*60}")
    print(f"TartanVO on MCLab {sequence}  [undistort={undistort}, intrinsics={intr_mode}]")
    print(f"{seq.info()}")
    print(f"{'='*60}")

    original_cwd = os.getcwd()
    os.chdir(TARTANVO_DIR)
    testvo = TartanVO("tartanvo_1914.pkl")
    os.chdir(original_cwd)

    dataset = MCLabTartanVODataset(seq, undistort=undistort, gt_scale=gt_scale, all_frames=all_frames)
    if enhance:
        from src.utils.enhance import ENHANCERS
        dataset.enhance_fn = ENHANCERS[enhance]
        print(f"Classical enhancement after undistortion: {enhance}")
    print(f"GT scale injection: {'ON (legacy)' if gt_scale else 'OFF (scale-free)'}")
    print(f"Frame set: {'ALL frames in timestamps.txt' if all_frames else 'pGT-matched subset only'} ({len(dataset)} pairs)")
    if max_frames and max_frames < len(dataset):
        print(f"Limiting to {max_frames} pairs (of {len(dataset)})")

    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    motion_list = []
    start_time = time.time()
    count = 0

    for i, sample in enumerate(loader):
        if max_frames and i >= max_frames:
            break
        motions, flow = testvo.test_batch(sample)
        motion_list.extend(motions)
        count += 1
        if (i + 1) % 500 == 0:
            elapsed = time.time() - start_time
            print(f"  [{i+1}/{min(len(dataset), max_frames or len(dataset))}] "
                  f"{elapsed:.0f}s elapsed, {count/elapsed:.1f} fps")

    total_time = time.time() - start_time
    fps = count / total_time
    print(f"\nInference complete: {total_time:.1f}s, {fps:.1f} fps, {count} pairs")

    pose_list = ses2poses_quat(np.array(motion_list))

    pred_poses = [quat_to_pose_matrix(*row) for row in pose_list]
    if all_frames:
        # Poses are index-aligned to ALL image frames; associate to pGT by timestamp (nearest, <= 50 ms),
        # exactly as scripts/rescore_benchmark.py (fmt C) does. Local metrics below use the matched subset.
        n_all = len(pred_poses)
        ts_all = np.asarray(seq.timestamps[:n_all])
        gt_ts = seq.gt_timestamps
        j = np.clip(np.searchsorted(gt_ts, ts_all), 1, len(gt_ts) - 1)
        j = np.where(np.abs(gt_ts[j - 1] - ts_all) <= np.abs(gt_ts[j] - ts_all), j - 1, j)
        ok = np.abs(gt_ts[j] - ts_all) <= seq.max_gt_offset
        gt_poses = [quat_to_pose_matrix(*seq.gt_poses_raw[k]) for k in j[ok]]
        pred_poses_matched = [pred_poses[i] for i in np.where(ok)[0]]
        n = len(pred_poses_matched)
        pred_eval, gt_eval = pred_poses_matched, gt_poses
    else:
        gt_poses = seq.get_gt_poses()
        n = min(len(pred_poses), len(gt_poses))
        pred_poses = pred_poses[:n]
        gt_poses = gt_poses[:n]
        n_all = n
        pred_eval, gt_eval = pred_poses, gt_poses

    pred_pos = poses_to_positions(pred_eval)
    gt_pos = poses_to_positions(gt_eval)

    ate = compute_ate(pred_pos, gt_pos, align=True)
    rpe = compute_rpe(pred_eval, gt_eval, delta=1)

    print(f"\n--- Results: {sequence} (intrinsics={intr_mode}) ---")
    print(f"ATE RMSE:  {ate['rmse']:.4f} m")
    print(f"ATE Mean:  {ate['mean']:.4f} m")
    print(f"Scale:     {ate['scale']:.4f}")
    print(f"RPE Trans: {rpe['trans_rmse']:.4f} m/frame")
    print(f"RPE Rot:   {rpe['rot_rmse']:.2f} deg/frame")
    print(f"FPS:       {fps:.1f}")

    seq_results_dir = os.path.join(results_dir, sequence)
    os.makedirs(seq_results_dir, exist_ok=True)

    metrics = {
        "model": "TartanVO",
        "dataset": f"NTNU MCLab ({sequence})",
        "sequence": sequence,
        "undistort": undistort,
        "intrinsics_mode": intr_mode,
        "gt_scale_injected": gt_scale,
        "all_frames": all_frames,
        "num_frames": n,
        "num_frames_emitted": n_all,
        "tracking_rate": 100.0,
        "fps": round(fps, 1),
        "total_time_s": round(total_time, 1),
        "ate": {k: v for k, v in ate.items() if k != "aligned_positions"},
        "rpe": rpe,
    }
    with open(f"{seq_results_dir}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    np.savetxt(f"{seq_results_dir}/pred_poses.txt", pose_list[:n_all])
    try:
        ts = np.asarray(seq.timestamps[:n_all]) if all_frames else \
            np.asarray([seq.get_image_timestamp(i) for i in range(n)])
        np.savetxt(f"{seq_results_dir}/timestamps.txt", ts, fmt="%.9f")
    except Exception as e:  # pragma: no cover
        print(f"WARN: could not save timestamps: {e}")

    s, R, t, _ = umeyama_alignment(pred_pos, gt_pos)
    aligned_poses = []
    for T in pred_eval:
        T_a = np.eye(4)
        T_a[:3, :3] = s * R @ T[:3, :3]
        T_a[:3, 3] = s * R @ T[:3, 3] + t
        aligned_poses.append(T_a)

    title = f"TartanVO on MCLab {sequence} [{intr_mode}] (ATE: {ate['rmse']:.3f}m)"
    plot_trajectory(gt_eval, aligned_poses, title=title,
                    save_path=f"{seq_results_dir}/trajectory.png")

    print(f"Results saved to {seq_results_dir}/")
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", help="mclab_1 | mclab_2 | dumbbell | haud_NN | mocap_NN")
    parser.add_argument("--enhance", default=None, choices=["clahe", "he_denoise", "clahe_sharpen"],
                        help="Classical enhancement applied on the fly after undistortion")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--undistort", action="store_true", default=False,
                        help="Apply fisheye undistortion using underwater Kalibr intrinsics (exp_003b)")
    parser.add_argument("--max_frames", type=int, default=None)
    parser.add_argument("--no-gt-scale", action="store_true", default=False,
                        help="Scale-free inference: do NOT feed GT per-frame translation norm "
                             "to TartanVO (removes GT speed leakage; exp_190+).")
    parser.add_argument("--all-frames", action="store_true", default=False,
                        help="Feed EVERY image in timestamps.txt to TartanVO (not only the pGT-matched "
                             "subset). Requires --no-gt-scale. Audit 2026-09-01 finding M3 (exp_190+ re-run).")
    parser.add_argument("--images-subdir", default="images",
                        help="Subdir under <ntnu_data_root>/<seq>/ holding frames "
                             "(e.g. 'images_funiegan'). Default 'images'.")
    parser.add_argument("--results-subdir", default=None,
                        help="Output dir name under results/. Defaults preserve "
                             "tartanvo_mclab[_undistorted]; override per enhancement, "
                             "e.g. 'tartanvo_mclab_funiegan'.")
    args = parser.parse_args()

    if not args.all and not args.sequence:
        parser.error("Specify --sequence or --all")

    sequences = list(MCLAB_DATA.keys()) if args.all else [args.sequence]
    all_metrics = []

    for seq_name in sequences:
        metrics = run_tartanvo_mclab(seq_name, undistort=args.undistort,
                                     max_frames=args.max_frames,
                                     images_subdir=args.images_subdir,
                                     results_subdir=args.results_subdir,
                                     gt_scale=not args.no_gt_scale,
                                     all_frames=args.all_frames, enhance=args.enhance)
        all_metrics.append(metrics)

    if args.results_subdir is not None:
        results_dir = os.path.join(PROJECT_ROOT, "results", args.results_subdir)
    else:
        results_dir = os.path.join(
            PROJECT_ROOT, "results",
            "tartanvo_mclab_undistorted" if args.undistort else "tartanvo_mclab"
        )
    os.makedirs(results_dir, exist_ok=True)
    with open(f"{results_dir}/summary.json", "w") as f:
        json.dump(all_metrics, f, indent=2)

    if len(all_metrics) > 1:
        print(f"\n{'='*80}")
        print(f"{'Sequence':<12} {'Frames':>7} {'ATE RMSE':>10} {'Scale':>8} "
              f"{'RPE Trans':>10} {'RPE Rot':>10} {'FPS':>6}")
        print(f"{'='*80}")
        for m in all_metrics:
            print(f"{m['sequence']:<12} {m['num_frames']:>7} "
                  f"{m['ate']['rmse']:>10.4f} {m['ate']['scale']:>8.4f} "
                  f"{m['rpe']['trans_rmse']:>10.4f} {m['rpe']['rot_rmse']:>10.2f} "
                  f"{m['fps']:>6.1f}")

    print(f"\nAll results saved to {results_dir}/")


if __name__ == "__main__":
    main()
