"""
Run TartanVO on NTNU MCLab with image enhancement (Stage 2).

Applies one of three enhancement methods before TartanVO inference,
always using correct underwater intrinsics + fisheye undistortion (exp_003b baseline).

Enhancement methods:
  clahe         -- CLAHE (clip=2.0, tile=8)          exp_006a
  he_denoise    -- Global HE + Gaussian denoise       exp_006b
  clahe_sharpen -- CLAHE + unsharp mask               exp_006c

Usage:
    python scripts/run_tartanvo_enhanced.py --enhance clahe
    python scripts/run_tartanvo_enhanced.py --enhance he_denoise
    python scripts/run_tartanvo_enhanced.py --enhance clahe_sharpen
    python scripts/run_tartanvo_enhanced.py --enhance clahe --seq mclab_1
    python scripts/run_tartanvo_enhanced.py --all_methods        # runs all 3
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
from src.utils.enhance import ENHANCERS
from src.utils.paths import ntnu_data_root

_NTNU_ROOT = ntnu_data_root()
MCLAB_DATA = {
    "mclab_1": str(_NTNU_ROOT / "mclab_1"),
    "mclab_2": str(_NTNU_ROOT / "mclab_2"),
}

# exp IDs for each method
EXP_IDS = {
    "clahe":         "exp_006a",
    "he_denoise":    "exp_006b",
    "clahe_sharpen": "exp_006c",
}


def load_underwater_intrinsics() -> dict:
    cfg_path = os.path.join(PROJECT_ROOT, "configs", "paths.yaml")
    with open(cfg_path) as f:
        return yaml.safe_load(f)["ntnu_mclab_intrinsics_underwater"]


class MCLabEnhancedDataset(Dataset):
    """MCLab dataset with enhancement applied after undistortion, before TartanVO."""

    def __init__(self, ntnu_seq: NTNUSequence, enhance_fn,
                 crop_size=(448, 640), gt_scale: bool = True, all_frames: bool = False):
        # gt_scale=True is the LEGACY behaviour (exp_006*): GT per-frame translation norm is
        # passed as 'motion' and TartanVO.py rescales its translation to it -> GT speed leakage.
        # gt_scale=False = scale-free inference (exp_19x). See audit_2026-08-27.md.
        self.seq = ntnu_seq
        self.gt_scale = gt_scale
        self.enhance_fn = enhance_fn
        self.crop_h, self.crop_w = crop_size
        # all_frames=True (audit 2026-09-01, M3): iterate every image, not only the pGT-matched subset.
        self.all_frames = all_frames
        if all_frames and gt_scale:
            raise ValueError("all_frames=True requires gt_scale=False")
        self.N = (len(ntnu_seq.timestamps) if all_frames else len(ntnu_seq)) - 1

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
        img_path = self.seq.image_files[idx] if self.all_frames else self.seq.get_image_path(idx)
        img = cv2.imread(img_path)
        if img is None:
            raise RuntimeError(f"Cannot load: {img_path}")
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        # Step 1: undistort (same as exp_003b)
        img = undistort_image(img, self.map1, self.map2)

        # Step 2: enhancement
        img = self.enhance_fn(img)

        # Step 3: crop to TartanVO input size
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

        sample = {"img1": img1, "img2": img2, "intrinsic": intrinsic}
        if self.gt_scale:
            gt_scale = np.linalg.norm(self.gt_motions[idx])
            sample["motion"] = np.array([gt_scale, 0, 0, 0, 0, 0], dtype=np.float32)
        return sample


def run_enhanced(sequence: str, enhance_method: str, gt_scale: bool = True,
                 results_prefix: str = "tartanvo_mclab", all_frames: bool = False) -> dict:
    from Datasets.transformation import ses2poses_quat
    from TartanVO import TartanVO

    exp_id    = EXP_IDS[enhance_method]
    enhance_fn = ENHANCERS[enhance_method]
    out_dir   = os.path.join(PROJECT_ROOT, "results",
                              f"{results_prefix}_{enhance_method}", sequence)
    os.makedirs(out_dir, exist_ok=True)

    uw_intr = load_underwater_intrinsics()
    seq     = NTNUSequence(MCLAB_DATA[sequence], intrinsics=uw_intr)

    print(f"\n{'='*60}")
    print(f"TartanVO + {enhance_method} on {sequence}")
    print(f"{'='*60}")

    original_cwd = os.getcwd()
    os.chdir(TARTANVO_DIR)
    testvo = TartanVO("tartanvo_1914.pkl")
    os.chdir(original_cwd)

    dataset = MCLabEnhancedDataset(seq, enhance_fn, gt_scale=gt_scale, all_frames=all_frames)
    print(f"  GT scale injection: {'ON (legacy)' if gt_scale else 'OFF (scale-free)'}")
    print(f"  Frame set: {'ALL frames' if all_frames else 'pGT-matched subset'} ({len(dataset)} pairs)")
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
    if all_frames:
        n_all = len(pred_poses)
        ts_all = np.asarray(seq.timestamps[:n_all]); gt_ts = seq.gt_timestamps
        j = np.clip(np.searchsorted(gt_ts, ts_all), 1, len(gt_ts) - 1)
        j = np.where(np.abs(gt_ts[j - 1] - ts_all) <= np.abs(gt_ts[j] - ts_all), j - 1, j)
        ok = np.abs(gt_ts[j] - ts_all) <= seq.max_gt_offset
        gt_poses   = [quat_to_pose_matrix(*seq.gt_poses_raw[k]) for k in j[ok]]
        pred_poses = [pred_poses[i] for i in np.where(ok)[0]]
        n = len(pred_poses)
        ts_out = ts_all
    else:
        gt_poses   = seq.get_gt_poses()
        n = min(len(pred_poses), len(gt_poses))
        pred_poses, gt_poses = pred_poses[:n], gt_poses[:n]
        n_all = n
        ts_out = np.asarray([seq.get_image_timestamp(i) for i in range(n)])

    pred_pos = poses_to_positions(pred_poses)
    gt_pos   = poses_to_positions(gt_poses)

    ate  = compute_ate(pred_pos, gt_pos, align=True)
    rpe  = compute_rpe(pred_poses, gt_poses, delta=1)
    tlen = trajectory_length(gt_pos)
    rel  = ate["rmse"] / tlen * 100 if tlen > 0 else None

    print(f"  ATE RMSE: {ate['rmse']:.4f}m  Rel: {rel:.2f}%  Scale: {ate['scale']:.4f}")
    print(f"  RPE_t: {rpe['trans_rmse']:.4f}  RPE_r: {rpe['rot_rmse']:.3f} deg")

    np.savetxt(f"{out_dir}/pred_poses.txt", pose_list[:n_all])
    np.savetxt(f"{out_dir}/timestamps.txt", ts_out, fmt="%.9f")

    s, R, t_vec, _ = umeyama_alignment(pred_pos, gt_pos)
    aligned_poses = []
    for T in pred_poses:
        T_a = np.eye(4)
        T_a[:3, :3] = s * R @ T[:3, :3]
        T_a[:3, 3]  = s * R @ T[:3, 3] + t_vec
        aligned_poses.append(T_a)
    plot_trajectory(gt_poses, aligned_poses,
                    title=f"TartanVO+{enhance_method} {sequence} (ATE:{ate['rmse']:.3f}m)",
                    save_path=f"{out_dir}/trajectory.png")

    metrics = {
        "sequence": sequence,
        "enhance":  enhance_method,
        "n_frames": n,
        "fps":      round(fps, 1),
        "ate_rmse": round(ate["rmse"], 4),
        "ate_mean": round(ate["mean"], 4),
        "scale":    round(ate["scale"], 4),
        "relative_ate_pct": round(rel, 2) if rel else None,
        "trajectory_length_m": round(tlen, 1),
        "rpe_trans_rmse": round(rpe["trans_rmse"], 4),
        "rpe_rot_rmse":   round(rpe["rot_rmse"],   3),
        "tracking_rate":  100.0,
        "gt_scale_injected": gt_scale,
        "all_frames": all_frames,
        "n_frames_emitted": n_all,
    }
    with open(f"{out_dir}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


def update_experiment_log(enhance_method: str, results: list):
    """Append / update experiment log entry for this enhancement method."""
    log_path = os.path.join(PROJECT_ROOT, "results", "experiment_log.json")
    log = json.load(open(log_path))

    exp_id = EXP_IDS[enhance_method]
    r1 = next((r for r in results if r["sequence"] == "mclab_1"), None)
    r2 = next((r for r in results if r["sequence"] == "mclab_2"), None)

    if not (r1 and r2):
        return

    mean_ate = round((r1["ate_rmse"] + r2["ate_rmse"]) / 2, 4)
    mean_rel = round((r1["relative_ate_pct"] + r2["relative_ate_pct"]) / 2, 2)

    METHOD_NAMES = {
        "clahe":         "TartanVO + CLAHE",
        "he_denoise":    "TartanVO + HE+Denoise",
        "clahe_sharpen": "TartanVO + CLAHE+Sharpen",
    }

    entry = {
        "id":    exp_id,
        "date":  "2026-04-24",
        "model": METHOD_NAMES[enhance_method],
        "dataset":   "NTNU MCLab",
        "sequences": ["mclab_1", "mclab_2"],
        "stage": "Stage 2: Image Enhancement",
        "modifications": (f"Image enhancement: {enhance_method} applied after fisheye "
                          f"undistortion and before TartanVO inference. "
                          f"Underwater Kalibr intrinsics used (same as exp_003b)."),
        "weights":      "tartanvo_1914.pkl",
        "preprocessing": f"Fisheye undistortion (exp_003b) + {enhance_method} enhancement",
        "scale_source":  "GT motion norm per frame",
        "hardware":      "RTX 5060 Ti 16GB, i5-14400F",
        "results_dir":   f"results/tartanvo_mclab_{enhance_method}/",
        "summary": {
            "num_sequences": 2,
            "total_frames":    r1["n_frames"] + r2["n_frames"],
            "ate_rmse_mclab1": r1["ate_rmse"],
            "ate_rmse_mclab2": r2["ate_rmse"],
            "ate_rmse_mean":   mean_ate,
            "scale_mclab1":    r1["scale"],
            "scale_mclab2":    r2["scale"],
            "scale_mean":      round((r1["scale"] + r2["scale"]) / 2, 4),
            "rpe_trans_mean":  round((r1["rpe_trans_rmse"] + r2["rpe_trans_rmse"]) / 2, 4),
            "rpe_rot_mean":    round((r1["rpe_rot_rmse"] + r2["rpe_rot_rmse"]) / 2, 3),
            "tracking_rate":   100.0,
            "fps_mean":        round((r1["fps"] + r2["fps"]) / 2, 1),
            "trajectory_length_m":   round((r1["trajectory_length_m"] + r2["trajectory_length_m"]) / 2, 1),
            "relative_ate_pct_mclab1": r1["relative_ate_pct"],
            "relative_ate_pct_mclab2": r2["relative_ate_pct"],
            "relative_ate_pct_mean":   mean_rel,
        },
        "key_findings": [
            f"mclab_1: ATE {r1['ate_rmse']:.3f}m ({r1['relative_ate_pct']:.2f}%)",
            f"mclab_2: ATE {r2['ate_rmse']:.3f}m ({r2['relative_ate_pct']:.2f}%)",
            f"Mean relative ATE: {mean_rel:.2f}% vs exp_003b baseline 1.69%",
        ],
        "reproduce_command": f"python scripts/run_tartanvo_enhanced.py --enhance {enhance_method}",
    }

    log = [e for e in log if e["id"] != exp_id]
    log.append(entry)
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"  Logged as {exp_id} in experiment_log.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--enhance", choices=list(ENHANCERS.keys()))
    parser.add_argument("--seq",     choices=["mclab_1", "mclab_2", "all"], default="all")
    parser.add_argument("--all_methods", action="store_true",
                        help="Run all 3 enhancement methods sequentially")
    parser.add_argument("--no-gt-scale", action="store_true", default=False,
                        help="Scale-free inference (no GT translation norm fed to TartanVO). "
                             "Writes to results/tartanvo_sf_mclab_<method>/ and does NOT touch "
                             "experiment_log.json (log manually under exp_19x).")
    parser.add_argument("--all-frames", action="store_true", default=False,
                        help="Feed every image (not only the pGT-matched subset); requires --no-gt-scale. "
                             "Writes to results/tartanvo_sfall_mclab_<method>/.")
    parser.add_argument("--results-prefix", default=None,
                        help="Override the results dir prefix.")
    args = parser.parse_args()

    if not args.enhance and not args.all_methods:
        parser.error("Specify --enhance METHOD or --all_methods")

    methods = list(ENHANCERS.keys()) if args.all_methods else [args.enhance]
    seqs    = ["mclab_1", "mclab_2"] if args.seq == "all" else [args.seq]

    for method in methods:
        print(f"\n{'#'*60}")
        print(f"# Enhancement method: {method}")
        print(f"{'#'*60}")
        results = []
        prefix = args.results_prefix or ("tartanvo_sfall_mclab" if args.all_frames else
                                         "tartanvo_sf_mclab" if args.no_gt_scale else "tartanvo_mclab")
        for seq in seqs:
            results.append(run_enhanced(seq, method, gt_scale=not args.no_gt_scale,
                                        results_prefix=prefix, all_frames=args.all_frames))

        if len(results) == 2 and not args.no_gt_scale:
            update_experiment_log(method, results)

    print(f"\n{'='*60}")
    print("All enhancement runs complete.")
    print("Run: python scripts/generate_paper_assets.py")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
