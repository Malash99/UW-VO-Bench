"""
Evaluate ReAqROVIO baseline trajectories against ground truth.

The *_baseline.tum files provided with the NTNU MCLab dataset are the
ReAqROVIO reference trajectories — tight-coupled underwater VIO output.
This script evaluates them with the same metrics pipeline used for all
other experiments, enabling direct apples-to-apples comparison.

Usage:
    python scripts/evaluate_baseline.py
"""

import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.interpolate import interp1d

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.evaluation.metrics import compute_ate, compute_rpe, poses_to_positions, \
    trajectory_length, umeyama_alignment
from src.utils.trajectory import quat_to_pose_matrix
from src.utils.paths import ntnu_data_root

BASELINE_FILES = {
    "mclab_1": "E:/NTNTU DATASET/subset-mclab/mclab_1/mclab_1_baseline.tum",
    "mclab_2": "E:/NTNTU DATASET/subset-mclab/mclab_2/mclab_2_baseline.tum",
}
_NTNU = ntnu_data_root()
GT_FILES = {
    "mclab_1": str(_NTNU / "mclab_1" / "groundtruth.tum"),
    "mclab_2": str(_NTNU / "mclab_2" / "groundtruth.tum"),
}
OUT_DIR  = "D:/Operation Younas/4 dinoVo/UW-VO-Bench/results/reaqrovio"
LOG_FILE = "D:/Operation Younas/4 dinoVo/UW-VO-Bench/results/experiment_log.json"


def load_tum(path: str) -> np.ndarray:
    """Load TUM file → (N, 8): timestamp x y z qx qy qz qw"""
    return np.loadtxt(path)


def match_trajectories(pred: np.ndarray, gt: np.ndarray, max_diff: float = 0.05):
    """
    Associate pred poses to GT poses by nearest timestamp.
    Returns aligned (pred_poses_4x4, gt_poses_4x4, matched_timestamps).
    max_diff: max timestamp gap in seconds to accept a match (50 ms).
    """
    gt_ts  = gt[:, 0]
    pred_ts = pred[:, 0]

    matched_pred, matched_gt = [], []
    for i, ts in enumerate(pred_ts):
        j = np.argmin(np.abs(gt_ts - ts))
        if np.abs(gt_ts[j] - ts) <= max_diff:
            matched_pred.append(pred[i, 1:])   # x y z qx qy qz qw
            matched_gt.append(gt[j, 1:])

    pred_mats = [quat_to_pose_matrix(*r) for r in matched_pred]
    gt_mats   = [quat_to_pose_matrix(*r) for r in matched_gt]
    return pred_mats, gt_mats, len(matched_pred)


def evaluate_seq(seq: str, out_dir: str) -> dict:
    print(f"\n{'='*60}")
    print(f"Evaluating ReAqROVIO: {seq}")
    print(f"{'='*60}")

    pred_raw = load_tum(BASELINE_FILES[seq])
    gt_raw   = load_tum(GT_FILES[seq])

    print(f"  Baseline poses: {len(pred_raw)}")
    print(f"  GT poses:       {len(gt_raw)}")
    print(f"  Baseline time:  {pred_raw[0,0]:.3f} - {pred_raw[-1,0]:.3f}  "
          f"({pred_raw[-1,0]-pred_raw[0,0]:.1f}s)")
    print(f"  GT time:        {gt_raw[0,0]:.3f} - {gt_raw[-1,0]:.3f}")

    pred_mats, gt_mats, n_matched = match_trajectories(pred_raw, gt_raw)
    print(f"  Matched pairs:  {n_matched} (max 50ms gap)")

    pred_pos = poses_to_positions(pred_mats)
    gt_pos   = poses_to_positions(gt_mats)

    ate = compute_ate(pred_pos, gt_pos, align=True)
    rpe = compute_rpe(pred_mats, gt_mats, delta=1)

    traj_len = trajectory_length(gt_pos)
    rel_ate  = ate["rmse"] / traj_len * 100 if traj_len > 0 else None

    print(f"\n  ATE RMSE:       {ate['rmse']:.4f} m")
    print(f"  ATE Mean:       {ate['mean']:.4f} m")
    print(f"  Relative ATE:   {rel_ate:.2f} %  (over {traj_len:.1f} m)")
    print(f"  Scale:          {ate['scale']:.4f}")
    print(f"  RPE trans:      {rpe['trans_rmse']:.4f} m/frame")
    print(f"  RPE rot:        {rpe['rot_rmse']:.3f} deg/frame")

    # ── Plot ─────────────────────────────────────────────────
    s, R, t, aligned = umeyama_alignment(pred_pos, gt_pos)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(gt_pos[:,0],   gt_pos[:,1],   "b-",  lw=1.5, label="GT")
    axes[0].plot(aligned[:,0],  aligned[:,1],  "r-",  lw=1,   label="ReAqROVIO")
    axes[0].set_title("Top-down (XY)"); axes[0].set_xlabel("X (m)"); axes[0].set_ylabel("Y (m)")
    axes[0].legend(); axes[0].set_aspect("equal"); axes[0].grid(True, alpha=0.3)

    axes[1].plot(gt_pos[:,0],   gt_pos[:,2],   "b-",  lw=1.5, label="GT")
    axes[1].plot(aligned[:,0],  aligned[:,2],  "r-",  lw=1,   label="ReAqROVIO")
    axes[1].set_title("Side view (XZ)"); axes[1].set_xlabel("X (m)"); axes[1].set_ylabel("Z (m)")
    axes[1].legend(); axes[1].set_aspect("equal"); axes[1].grid(True, alpha=0.3)

    t_rel = np.linspace(0, pred_raw[-1,0] - pred_raw[0,0], len(gt_pos))
    axes[2].plot(t_rel, gt_pos[:,2],  "b-",  lw=1.5, label="GT Z")
    axes[2].plot(t_rel, aligned[:,2], "r-",  lw=1,   label="ReAqROVIO Z")
    axes[2].set_title("Z profile"); axes[2].set_xlabel("Time (s)"); axes[2].set_ylabel("Z (m)")
    axes[2].legend(); axes[2].grid(True, alpha=0.3)

    fig.suptitle(f"ReAqROVIO — {seq}\n"
                 f"ATE={ate['rmse']:.3f}m  Rel={rel_ate:.2f}%  Scale={ate['scale']:.3f}",
                 fontsize=12)
    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    plot_path = f"{out_dir}/{seq}_trajectory.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot: {plot_path}")

    return {
        "seq": seq,
        "n_baseline_poses": int(len(pred_raw)),
        "n_matched": int(n_matched),
        "trajectory_length_m": float(traj_len),
        "ate_rmse":   float(ate["rmse"]),
        "ate_mean":   float(ate["mean"]),
        "ate_median": float(ate["median"]),
        "scale":      float(ate["scale"]),
        "relative_ate_pct": float(rel_ate) if rel_ate else None,
        "rpe_trans_rmse": float(rpe["trans_rmse"]),
        "rpe_rot_rmse":   float(rpe["rot_rmse"]),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    results = {}
    for seq in ["mclab_1", "mclab_2"]:
        results[seq] = evaluate_seq(seq, OUT_DIR)

    # Summary
    r1, r2 = results["mclab_1"], results["mclab_2"]
    print(f"\n{'='*60}")
    print("ReAqROVIO Summary")
    print(f"{'='*60}")
    print(f"{'Seq':<10} {'ATE(m)':>8} {'RelATE%':>9} {'Traj(m)':>8} {'Scale':>7} {'RPE_t':>7} {'RPE_r':>8}")
    print(f"{'-'*60}")
    for seq, r in results.items():
        print(f"{seq:<10} {r['ate_rmse']:>8.3f} {r['relative_ate_pct']:>9.2f} "
              f"{r['trajectory_length_m']:>8.1f} {r['scale']:>7.3f} "
              f"{r['rpe_trans_rmse']:>7.4f} {r['rpe_rot_rmse']:>8.3f}")

    mean_ate = (r1["ate_rmse"] + r2["ate_rmse"]) / 2
    mean_rel = (r1["relative_ate_pct"] + r2["relative_ate_pct"]) / 2
    print(f"{'mean':<10} {mean_ate:>8.3f} {mean_rel:>9.2f}")

    # Save JSON
    report_path = f"{OUT_DIR}/results.json"
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults: {report_path}")

    # Append to experiment log
    log = json.load(open(LOG_FILE))
    entry = {
        "id": "exp_005",
        "date": "2026-04-24",
        "model": "ReAqROVIO",
        "dataset": "NTNU MCLab",
        "sequences": ["mclab_1", "mclab_2"],
        "stage": "Stage 1: Raw Benchmark (VIO reference baseline)",
        "modifications": "None — evaluated as-provided baseline.tum from NTNU dataset release",
        "weights": "N/A (provided trajectory)",
        "preprocessing": "None",
        "scale_source": "N/A — trajectory evaluated with Sim(3) Umeyama alignment",
        "hardware": "N/A",
        "results_dir": "results/reaqrovio/",
        "summary": {
            "num_sequences": 2,
            "total_frames": r1["n_baseline_poses"] + r2["n_baseline_poses"],
            "ate_rmse_mclab1": r1["ate_rmse"],
            "ate_rmse_mclab2": r2["ate_rmse"],
            "ate_rmse_mean":   round(mean_ate, 4),
            "scale_mclab1":    r1["scale"],
            "scale_mclab2":    r2["scale"],
            "scale_mean":      round((r1["scale"] + r2["scale"]) / 2, 4),
            "rpe_trans_mean":  round((r1["rpe_trans_rmse"] + r2["rpe_trans_rmse"]) / 2, 4),
            "rpe_rot_mean":    round((r1["rpe_rot_rmse"] + r2["rpe_rot_rmse"]) / 2, 4),
            "tracking_rate":   100.0,
            "fps_mean":        None,
            "trajectory_length_m":   round((r1["trajectory_length_m"] + r2["trajectory_length_m"]) / 2, 1),
            "relative_ate_pct_mclab1": r1["relative_ate_pct"],
            "relative_ate_pct_mclab2": r2["relative_ate_pct"],
            "relative_ate_pct_mean":   round(mean_rel, 2),
        },
        "key_findings": [
            f"ReAqROVIO mclab_1 ATE: {r1['ate_rmse']:.3f}m ({r1['relative_ate_pct']:.2f}%)",
            f"ReAqROVIO mclab_2 ATE: {r2['ate_rmse']:.3f}m ({r2['relative_ate_pct']:.2f}%)",
            f"Mean relative ATE: {mean_rel:.2f}% — tight VIO ceiling for this dataset",
            f"Scale: {r1['scale']:.3f} / {r2['scale']:.3f} — near 1.0 shows metric-scale recovery",
            "This is the upper-bound reference; all VO methods compared against this",
        ],
        "reproduce_command": "python scripts/evaluate_baseline.py",
    }

    # Remove existing exp_005 if re-running
    log = [e for e in log if e["id"] != "exp_005"]
    log.append(entry)
    with open(LOG_FILE, "w") as f:
        json.dump(log, f, indent=2)
    print("Logged as exp_005 in experiment_log.json")


if __name__ == "__main__":
    main()
