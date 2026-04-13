"""
Unified evaluation script for all VO models.
Takes predicted poses + GT poses, computes ATE/RPE, saves results.

Usage:
    python scripts/evaluate.py \
        --pred results/tartanvo/ocean_P000_pred_poses.txt \
        --gt "D:/Operation Younas/4 dinoVo/Operation-710/data/tartanair/ocean/Easy/P000/pose_left.txt" \
        --output results/tartanvo/ocean_P000 \
        --model_name TartanVO \
        --sequence ocean/P000
"""

import argparse
import json
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.trajectory import load_tartanair_poses, plot_trajectory
from src.evaluation.metrics import compute_ate, compute_rpe, poses_to_positions, umeyama_alignment


def evaluate(pred_poses, gt_poses, model_name, sequence, output_prefix):
    """Run full evaluation and save results."""

    # Truncate to same length
    n = min(len(pred_poses), len(gt_poses))
    pred_poses = pred_poses[:n]
    gt_poses = gt_poses[:n]

    print(f"\n{'='*60}")
    print(f"Evaluating {model_name} on {sequence}")
    print(f"{'='*60}")
    print(f"Frames: {n}")

    # ATE
    pred_pos = poses_to_positions(pred_poses)
    gt_pos = poses_to_positions(gt_poses)
    ate = compute_ate(pred_pos, gt_pos, align=True)

    print(f"\nATE (after Sim(3) alignment):")
    print(f"  RMSE:   {ate['rmse']:.4f} m")
    print(f"  Mean:   {ate['mean']:.4f} m")
    print(f"  Median: {ate['median']:.4f} m")
    print(f"  Max:    {ate['max']:.4f} m")
    print(f"  Scale:  {ate['scale']:.4f}")

    # RPE
    rpe = compute_rpe(pred_poses, gt_poses, delta=1)
    print(f"\nRPE (delta=1):")
    print(f"  Trans RMSE: {rpe['trans_rmse']:.4f} m/frame")
    print(f"  Trans Mean: {rpe['trans_mean']:.4f} m/frame")
    print(f"  Rot RMSE:   {rpe['rot_rmse']:.2f} deg/frame")
    print(f"  Rot Mean:   {rpe['rot_mean']:.2f} deg/frame")

    # Tracking rate
    tracking_rate = n / len(gt_poses) * 100
    print(f"\nTracking rate: {tracking_rate:.1f}%")

    # Save metrics
    metrics = {
        "model": model_name,
        "sequence": sequence,
        "num_frames": n,
        "tracking_rate": tracking_rate,
        "ate": {k: v for k, v in ate.items() if k != "aligned_positions"},
        "rpe": rpe,
    }

    os.makedirs(os.path.dirname(output_prefix) if os.path.dirname(output_prefix) else ".", exist_ok=True)

    metrics_file = f"{output_prefix}_metrics.json"
    with open(metrics_file, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved metrics: {metrics_file}")

    # Apply alignment for plotting
    s, R, t, _ = umeyama_alignment(pred_pos, gt_pos)
    aligned_poses = []
    for T in pred_poses:
        T_aligned = np.eye(4)
        T_aligned[:3, :3] = s * R @ T[:3, :3]
        T_aligned[:3, 3] = s * R @ T[:3, 3] + t
        aligned_poses.append(T_aligned)

    # Plot
    plot_file = f"{output_prefix}_trajectory.png"
    plot_trajectory(
        gt_poses, aligned_poses,
        title=f"{model_name} on {sequence} (ATE RMSE: {ate['rmse']:.3f}m)",
        save_path=plot_file,
    )

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate VO predictions")
    parser.add_argument("--pred", required=True, help="Predicted poses file (TartanAir format)")
    parser.add_argument("--gt", required=True, help="GT poses file (TartanAir format)")
    parser.add_argument("--output", required=True, help="Output prefix (e.g., results/tartanvo/ocean_P000)")
    parser.add_argument("--model_name", default="Unknown", help="Model name for display")
    parser.add_argument("--sequence", default="Unknown", help="Sequence name for display")
    args = parser.parse_args()

    pred_poses = load_tartanair_poses(args.pred)
    gt_poses = load_tartanair_poses(args.gt)

    evaluate(pred_poses, gt_poses, args.model_name, args.sequence, args.output)


if __name__ == "__main__":
    main()
