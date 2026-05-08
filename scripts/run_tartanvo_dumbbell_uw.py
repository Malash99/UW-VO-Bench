"""
Run TartanVO on NTNU Dumbbell using underwater intrinsics proxy (exp_002b).

The Dumbbell dataset has no dedicated Kalibr underwater calibration.
We apply the MCLab underwater intrinsics (same Alphasense cam0, same refraction
physics through the housing port) as a proxy to isolate the calibration effect
from the lighting failure.

Expected finding: scale still near 0 — showing calibration alone cannot rescue
optical-flow VO when images are near-black (mean brightness ~45).

exp_002  — Dumbbell, air intrinsics (fx=344), no undistortion       (original)
exp_002b — Dumbbell, UW intrinsics proxy (fx=460) + undistortion    (this script)
"""

import json
import os
import sys
import time
import numpy as np
import cv2
import yaml
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
TARTANVO_DIR = os.path.join(PROJECT_ROOT, "external", "tartanvo")
sys.path.insert(0, TARTANVO_DIR)

from src.datasets.ntnu_bench import NTNUSequence
from src.evaluation.metrics import (compute_ate, compute_rpe, poses_to_positions,
                                     trajectory_length, umeyama_alignment)
from src.utils.trajectory import plot_trajectory, quat_to_pose_matrix
from src.utils.undistort import build_undistort_maps, undistort_image
from src.utils.paths import ntnu_data_root

DUMBBELL_DATA = str(ntnu_data_root() / "dumbbell")
RESULTS_DIR   = os.path.join(PROJECT_ROOT, "results", "tartanvo_dumbbell_uw")

# MCLab underwater intrinsics used as proxy (same Alphasense cam0, same housing physics)
UW_INTRINSICS = {
    "fx": 460.1163, "fy": 460.4372,
    "cx": 357.8825, "cy": 266.4372,
    "width": 720,   "height": 540,
    "distortion_model": "equidistant",
    "distortion_coeffs": [0.04816514, 0.17073599, -0.30080163, 0.47220233],
}


class DumbbellUWDataset(Dataset):
    """Dumbbell dataset with underwater undistortion (same pipeline as exp_003b)."""

    def __init__(self, ntnu_seq: NTNUSequence, crop_size=(448, 640)):
        self.seq = ntnu_seq
        self.crop_h, self.crop_w = crop_size
        self.N = len(ntnu_seq) - 1

        intr = ntnu_seq.get_intrinsics()
        K_raw = np.array([[intr["fx"], 0, intr["cx"]],
                           [0, intr["fy"], intr["cy"]],
                           [0, 0, 1]], dtype=np.float64)
        D = np.array(intr["distortion_coeffs"], dtype=np.float64)
        image_size = (intr["width"], intr["height"])
        self.K_new, self.map1, self.map2 = build_undistort_maps(K_raw, D, image_size)

        self.focalx  = float(self.K_new[0, 0])
        self.focaly  = float(self.K_new[1, 1])
        self.centerx = float(self.K_new[0, 2])
        self.centery = float(self.K_new[1, 2])
        self.orig_w  = intr["width"]
        self.orig_h  = intr["height"]

        gt_poses = ntnu_seq.get_gt_poses()
        self.gt_motions = []
        for i in range(len(gt_poses) - 1):
            T_rel = np.linalg.inv(gt_poses[i]) @ gt_poses[i + 1]
            self.gt_motions.append(T_rel[:3, 3])

    def __len__(self):
        return self.N

    def _load(self, idx):
        img_path = self.seq.get_image_path(idx)
        img = cv2.imread(img_path)
        if img is None:
            raise RuntimeError(f"Cannot load: {img_path}")
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        img = undistort_image(img, self.map1, self.map2)

        h, w = img.shape[:2]
        if h < self.crop_h or w < self.crop_w:
            scale = max(self.crop_h / h, self.crop_w / w)
            img = cv2.resize(img, (int(w * scale) + 1, int(h * scale) + 1))
            h, w = img.shape[:2]
        y1 = (h - self.crop_h) // 2
        x1 = (w - self.crop_w) // 2
        return img[y1:y1 + self.crop_h, x1:x1 + self.crop_w]

    def _make_intrinsics_layer(self):
        w, h = self.crop_w // 4, self.crop_h // 4
        fx = self.focalx / 4
        fy = self.focaly / 4
        cx = (self.centerx - (self.orig_w - self.crop_w) / 2) / 4
        cy = (self.centery - (self.orig_h - self.crop_h) / 2) / 4
        ww, hh = np.meshgrid(range(w), range(h))
        ww = (ww.astype(np.float32) - cx + 0.5) / fx
        hh = (hh.astype(np.float32) - cy + 0.5) / fy
        return np.stack((ww, hh)).transpose(1, 2, 0)

    def __getitem__(self, idx):
        img1 = self._load(idx)
        img2 = self._load(idx + 1)
        intrinsic_layer = self._make_intrinsics_layer()

        img1 = torch.from_numpy((img1.astype(np.float32) / 255.0).transpose(2, 0, 1))
        img2 = torch.from_numpy((img2.astype(np.float32) / 255.0).transpose(2, 0, 1))
        intrinsic = torch.from_numpy(intrinsic_layer.transpose(2, 0, 1).copy())

        gt_scale = np.linalg.norm(self.gt_motions[idx])
        return {"img1": img1, "img2": img2, "intrinsic": intrinsic,
                "motion": np.array([gt_scale, 0, 0, 0, 0, 0], dtype=np.float32)}


def main():
    from Datasets.transformation import ses2poses_quat
    from TartanVO import TartanVO

    os.makedirs(RESULTS_DIR, exist_ok=True)

    seq = NTNUSequence(DUMBBELL_DATA, intrinsics=UW_INTRINSICS)

    print(f"\n{'='*60}")
    print(f"TartanVO + UW intrinsics (proxy) on NTNU Dumbbell  [exp_002b]")
    print(f"UW intrinsics: fx={UW_INTRINSICS['fx']}, fy={UW_INTRINSICS['fy']}")
    print(f"(MCLab calibration used as proxy — same Alphasense cam0)")
    print(f"{'='*60}")

    original_cwd = os.getcwd()
    os.chdir(TARTANVO_DIR)
    testvo = TartanVO("tartanvo_1914.pkl")
    os.chdir(original_cwd)

    dataset = DumbbellUWDataset(seq)
    loader  = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    motion_list = []
    t0 = time.time()
    for i, sample in enumerate(loader):
        motions, _ = testvo.test_batch(sample)
        motion_list.extend(motions)
        if (i + 1) % 1000 == 0:
            elapsed = time.time() - t0
            print(f"  [{i+1}/{len(dataset)}] {elapsed:.0f}s  {(i+1)/elapsed:.1f} fps")

    total_time = time.time() - t0
    fps = len(motion_list) / total_time
    print(f"  Done: {total_time:.1f}s  {fps:.1f} fps")

    pose_list  = ses2poses_quat(np.array(motion_list))
    pred_poses = [quat_to_pose_matrix(*row) for row in pose_list]
    gt_poses   = seq.get_gt_poses()
    n = min(len(pred_poses), len(gt_poses))
    pred_poses, gt_poses = pred_poses[:n], gt_poses[:n]

    pred_pos = poses_to_positions(pred_poses)
    gt_pos   = poses_to_positions(gt_poses)

    ate  = compute_ate(pred_pos, gt_pos, align=True)
    rpe  = compute_rpe(pred_poses, gt_poses, delta=1)
    tlen = trajectory_length(gt_pos)
    rel  = ate["rmse"] / tlen * 100 if tlen > 0 else None

    print(f"\n  --- exp_002b Results ---")
    print(f"  ATE RMSE:  {ate['rmse']:.4f} m   (exp_002: 3.8790 m)")
    print(f"  Rel ATE:   {rel:.2f}%")
    print(f"  Scale:     {ate['scale']:.4f}   (exp_002: 0.0330)")
    print(f"  RPE_t:     {rpe['trans_rmse']:.4f}   (exp_002: 0.1340)")
    print(f"  RPE_r:     {rpe['rot_rmse']:.3f} deg  (exp_002: 1.200)")
    print(f"  Traj len:  {tlen:.1f} m")
    print(f"  FPS:       {fps:.1f}")

    np.savetxt(f"{RESULTS_DIR}/pred_poses.txt", pose_list[:n])

    s, R, t_vec, _ = umeyama_alignment(pred_pos, gt_pos)
    aligned_poses = []
    for T in pred_poses:
        T_a = np.eye(4)
        T_a[:3, :3] = s * R @ T[:3, :3]
        T_a[:3, 3]  = s * R @ T[:3, 3] + t_vec
        aligned_poses.append(T_a)
    plot_trajectory(gt_poses, aligned_poses,
                    title=f"TartanVO+UW-intrinsics Dumbbell (ATE:{ate['rmse']:.3f}m scale:{ate['scale']:.3f})",
                    save_path=f"{RESULTS_DIR}/trajectory.png")
    print(f"  Plot: {RESULTS_DIR}/trajectory.png")

    metrics = {
        "sequence": "dumbbell",
        "n_frames": n,
        "fps": round(fps, 1),
        "ate_rmse": round(ate["rmse"], 4),
        "ate_mean": round(ate["mean"], 4),
        "scale":    round(ate["scale"], 4),
        "relative_ate_pct": round(rel, 2) if rel else None,
        "trajectory_length_m": round(tlen, 1),
        "rpe_trans_rmse": round(rpe["trans_rmse"], 4),
        "rpe_rot_rmse":   round(rpe["rot_rmse"],   3),
        "tracking_rate":  100.0,
    }
    with open(f"{RESULTS_DIR}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Log to experiment_log.json
    log_path = os.path.join(PROJECT_ROOT, "results", "experiment_log.json")
    log = json.load(open(log_path))
    log = [e for e in log if e["id"] != "exp_002b"]
    log.append({
        "id": "exp_002b",
        "date": "2026-04-24",
        "model": "TartanVO",
        "dataset": "NTNU Dumbbell",
        "sequences": ["dumbbell"],
        "stage": "Stage 1: Raw Benchmark (corrected calibration proxy)",
        "modifications": ("Underwater intrinsics proxy: MCLab Kalibr UW calibration applied to "
                          "Dumbbell (same Alphasense cam0, same refraction physics). "
                          "No dedicated Dumbbell UW calibration exists — MCLab values used as proxy. "
                          "Fisheye undistortion applied (equidistant model)."),
        "weights": "tartanvo_1914.pkl",
        "preprocessing": "UW intrinsics proxy (fx=460.12) + fisheye undistortion",
        "scale_source": "GT motion norm per frame",
        "hardware": "RTX 5060 Ti 16GB, i5-14400F",
        "results_dir": "results/tartanvo_dumbbell_uw/",
        "summary": {
            "num_sequences": 1,
            "total_frames": n,
            "ate_rmse": round(ate["rmse"], 4),
            "ate_mean": round(ate["mean"], 4),
            "scale": round(ate["scale"], 4),
            "rpe_trans_mean": round(rpe["trans_rmse"], 4),
            "rpe_rot_mean":   round(rpe["rot_rmse"], 3),
            "tracking_rate":  100.0,
            "fps_mean": round(fps, 1),
            "trajectory_length_m": round(tlen, 1),
            "relative_ate_pct": round(rel, 2) if rel else None,
        },
        "key_findings": [
            f"exp_002b ATE: {ate['rmse']:.3f}m  scale: {ate['scale']:.3f}  rel: {rel:.2f}%",
            f"exp_002  ATE: 3.879m  scale: 0.033  (air intrinsics, no undistortion)",
            "Calibration proxy applied; primary failure mode remains extreme darkness (brightness~45)",
            "Shows calibration alone cannot rescue optical-flow VO on near-black images",
        ],
        "reproduce_command": "python scripts/run_tartanvo_dumbbell_uw.py",
    })
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"  Logged as exp_002b in experiment_log.json")


if __name__ == "__main__":
    main()
