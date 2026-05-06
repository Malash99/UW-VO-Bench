"""
Run TartanVO on NTNU underwater dataset.

Usage:
    python scripts/run_tartanvo_ntnu.py
    python scripts/run_tartanvo_ntnu.py --max_frames 500
"""

import argparse
import json
import os
import sys
import time
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader

# Add project root and TartanVO to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
TARTANVO_DIR = os.path.join(PROJECT_ROOT, "external", "tartanvo")
sys.path.insert(0, TARTANVO_DIR)

from src.datasets.ntnu_bench import NTNUSequence
from src.evaluation.metrics import compute_ate, compute_rpe, poses_to_positions, umeyama_alignment
from src.utils.trajectory import plot_trajectory, quat_to_pose_matrix
from src.utils.paths import ntnu_data_root

NTNU_DATA = str(ntnu_data_root() / "dumbbell")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "tartanvo_ntnu")


class NTNUTartanVODataset(Dataset):
    """
    Wraps NTNU data for TartanVO's expected format.
    Handles: grayscale→RGB, center crop to 640x448, intrinsics layer.
    """

    def __init__(self, ntnu_seq: NTNUSequence, crop_size=(448, 640)):
        self.seq = ntnu_seq
        self.crop_h, self.crop_w = crop_size
        self.N = len(ntnu_seq) - 1  # pairs

        # Use NTNU intrinsics
        intr = ntnu_seq.get_intrinsics()
        self.focalx = intr["fx"]
        self.focaly = intr["fy"]
        self.centerx = intr["cx"]
        self.centery = intr["cy"]

        # Compute GT relative motions for scale
        gt_poses = ntnu_seq.get_gt_poses()
        self.gt_motions = []
        for i in range(len(gt_poses) - 1):
            T_rel = np.linalg.inv(gt_poses[i]) @ gt_poses[i + 1]
            trans = T_rel[:3, 3]
            self.gt_motions.append(trans)

    def __len__(self):
        return self.N

    def _load_and_preprocess(self, idx):
        """Load image, convert gray→RGB, center crop."""
        img_path = self.seq.get_image_path(idx)
        img = cv2.imread(img_path)
        if img is None:
            raise RuntimeError(f"Failed to load: {img_path}")

        # If grayscale loaded as 3-channel (OpenCV does this), it's fine
        # If single channel, convert
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        h, w = img.shape[:2]

        # Center crop
        y1 = max(0, (h - self.crop_h) // 2)
        x1 = max(0, (w - self.crop_w) // 2)

        # If image is smaller than crop, resize up first
        if h < self.crop_h or w < self.crop_w:
            scale = max(self.crop_h / h, self.crop_w / w)
            img = cv2.resize(img, (int(w * scale) + 1, int(h * scale) + 1))
            h, w = img.shape[:2]
            y1 = (h - self.crop_h) // 2
            x1 = (w - self.crop_w) // 2

        img = img[y1:y1 + self.crop_h, x1:x1 + self.crop_w]
        return img

    def _make_intrinsics_layer(self):
        """Create intrinsics layer for TartanVO (at 1/4 resolution)."""
        # TartanVO uses DownscaleFlow which divides by 4
        w, h = self.crop_w // 4, self.crop_h // 4
        fx, fy = self.focalx / 4, self.focaly / 4
        # Adjust cx, cy for center crop offset
        orig_h, orig_w = self.seq.get_intrinsics()["height"], self.seq.get_intrinsics()["width"]
        cx = (self.centerx - (orig_w - self.crop_w) / 2) / 4
        cy = (self.centery - (orig_h - self.crop_h) / 2) / 4

        ww, hh = np.meshgrid(range(w), range(h))
        ww = (ww.astype(np.float32) - cx + 0.5) / fx
        hh = (hh.astype(np.float32) - cy + 0.5) / fy
        return np.stack((ww, hh)).transpose(1, 2, 0)

    def __getitem__(self, idx):
        img1 = self._load_and_preprocess(idx)
        img2 = self._load_and_preprocess(idx + 1)

        intrinsic_layer = self._make_intrinsics_layer()

        # Convert to tensors (TartanVO format)
        img1 = img1.astype(np.float32) / 255.0
        img2 = img2.astype(np.float32) / 255.0
        img1 = torch.from_numpy(img1.transpose(2, 0, 1))
        img2 = torch.from_numpy(img2.transpose(2, 0, 1))
        intrinsic = torch.from_numpy(intrinsic_layer.transpose(2, 0, 1).copy())

        result = {"img1": img1, "img2": img2, "intrinsic": intrinsic}

        # Add GT motion for scale
        gt_trans = self.gt_motions[idx]
        gt_scale = np.linalg.norm(gt_trans)
        # TartanVO motion format: [tx, ty, tz, rx, ry, rz]
        result["motion"] = np.array([gt_scale, 0, 0, 0, 0, 0], dtype=np.float32)

        return result


def run_tartanvo_ntnu(max_frames=None):
    """Run TartanVO on NTNU underwater data."""

    from Datasets.transformation import ses2poses_quat
    from TartanVO import TartanVO

    # Load NTNU data
    seq = NTNUSequence(NTNU_DATA)
    print(f"\n{'='*60}")
    print(f"TartanVO on {seq.info()}")
    print(f"{'='*60}")

    # Setup TartanVO
    original_cwd = os.getcwd()
    os.chdir(TARTANVO_DIR)
    testvo = TartanVO("tartanvo_1914.pkl")
    os.chdir(original_cwd)

    # Create dataset
    dataset = NTNUTartanVODataset(seq)
    if max_frames and max_frames < len(dataset):
        print(f"Limiting to {max_frames} pairs (of {len(dataset)})")

    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    # Run inference
    motion_list = []
    start_time = time.time()
    count = 0

    for i, sample in enumerate(loader):
        if max_frames and i >= max_frames:
            break
        motions, flow = testvo.test_batch(sample)
        motion_list.extend(motions)
        count += 1

    total_time = time.time() - start_time
    fps = count / total_time
    print(f"\nInference complete: {total_time:.1f}s, {fps:.1f} fps, {count} pairs")

    # Convert to absolute poses
    pose_list = ses2poses_quat(np.array(motion_list))

    # Convert to 4x4 matrices
    pred_poses = []
    for row in pose_list:
        T = quat_to_pose_matrix(*row)
        pred_poses.append(T)

    # GT poses (truncate to match)
    gt_poses = seq.get_gt_poses()
    n = min(len(pred_poses), len(gt_poses))
    pred_poses = pred_poses[:n]
    gt_poses = gt_poses[:n]

    # Metrics
    pred_pos = poses_to_positions(pred_poses)
    gt_pos = poses_to_positions(gt_poses)

    ate = compute_ate(pred_pos, gt_pos, align=True)
    rpe = compute_rpe(pred_poses, gt_poses, delta=1)

    print(f"\n--- Results ---")
    print(f"ATE RMSE:  {ate['rmse']:.4f} m")
    print(f"ATE Mean:  {ate['mean']:.4f} m")
    print(f"Scale:     {ate['scale']:.4f}")
    print(f"RPE Trans: {rpe['trans_rmse']:.4f} m/frame")
    print(f"RPE Rot:   {rpe['rot_rmse']:.2f} deg/frame")
    print(f"FPS:       {fps:.1f}")

    # Save results
    os.makedirs(RESULTS_DIR, exist_ok=True)

    metrics = {
        "model": "TartanVO",
        "dataset": "NTNU Dumbbell (underwater)",
        "num_frames": n,
        "tracking_rate": 100.0,
        "fps": round(fps, 1),
        "ate": {k: v for k, v in ate.items() if k != "aligned_positions"},
        "rpe": rpe,
    }
    with open(f"{RESULTS_DIR}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Save predicted poses
    np.savetxt(f"{RESULTS_DIR}/pred_poses.txt", pose_list[:n])

    # Plot
    s, R, t, _ = umeyama_alignment(pred_pos, gt_pos)
    aligned_poses = []
    for T in pred_poses:
        T_a = np.eye(4)
        T_a[:3, :3] = s * R @ T[:3, :3]
        T_a[:3, 3] = s * R @ T[:3, 3] + t
        aligned_poses.append(T_a)

    plot_trajectory(
        gt_poses, aligned_poses,
        title=f"TartanVO on NTNU Underwater (ATE: {ate['rmse']:.3f}m)",
        save_path=f"{RESULTS_DIR}/trajectory.png",
    )

    print(f"\nResults saved to {RESULTS_DIR}/")
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_frames", type=int, default=None, help="Limit number of frame pairs")
    args = parser.parse_args()
    run_tartanvo_ntnu(args.max_frames)


if __name__ == "__main__":
    main()
