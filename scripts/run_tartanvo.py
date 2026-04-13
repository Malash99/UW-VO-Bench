"""
Run TartanVO on TartanAir ocean sequences and evaluate.

Usage:
    python scripts/run_tartanvo.py --trajectory P000
    python scripts/run_tartanvo.py --all
"""

import argparse
import json
import os
import sys
import time
import numpy as np

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# Add TartanVO to path
TARTANVO_DIR = os.path.join(PROJECT_ROOT, "external", "tartanvo")
sys.path.insert(0, TARTANVO_DIR)

from src.datasets.tartanair_bench import TartanAirSequence, list_trajectories
from src.evaluation.metrics import compute_ate, compute_rpe, poses_to_positions
from src.utils.trajectory import (
    load_tartanair_poses, accumulate_relative_poses, plot_trajectory,
    save_trajectory, quat_to_pose_matrix,
)

# TartanAir data root (shared with Operation-710)
TARTANAIR_ROOT = "D:/Operation Younas/4 dinoVo/Operation-710/data/tartanair"
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "tartanvo")


def run_tartanvo_on_sequence(trajectory: str, environment: str = "ocean", difficulty: str = "Easy"):
    """Run TartanVO inference on a single sequence and evaluate."""

    # Import TartanVO components
    from torch.utils.data import DataLoader
    from Datasets.utils import ToTensor, Compose, CropCenter, DownscaleFlow, dataset_intrinsics
    from Datasets.tartanTrajFlowDataset import TrajFolderDataset
    from Datasets.transformation import ses2poses_quat
    from TartanVO import TartanVO

    # Load sequence info
    seq = TartanAirSequence(TARTANAIR_ROOT, environment, difficulty, trajectory)
    print(f"\n{'='*60}")
    print(f"TartanVO on {seq.info()}")
    print(f"{'='*60}")

    # Setup TartanVO — must run from its directory for model path resolution
    original_cwd = os.getcwd()
    os.chdir(TARTANVO_DIR)
    model_name = "tartanvo_1914.pkl"
    testvo = TartanVO(model_name)
    os.chdir(original_cwd)

    # TartanAir intrinsics
    focalx, focaly, centerx, centery = dataset_intrinsics("tartanair")

    # Dataset and dataloader (TartanVO's own)
    image_dir = str(seq.image_dir)
    pose_file = str(seq.pose_file)

    transform = Compose([CropCenter((448, 640)), DownscaleFlow(), ToTensor()])
    test_dataset = TrajFolderDataset(
        image_dir, posefile=pose_file, transform=transform,
        focalx=focalx, focaly=focaly, centerx=centerx, centery=centery,
    )
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)

    # Run inference
    print(f"Running inference on {len(test_dataset)} pairs...")
    motion_list = []
    start_time = time.time()

    for i, sample in enumerate(test_loader):
        motions, flow = testvo.test_batch(sample)
        motion_list.extend(motions)

    total_time = time.time() - start_time
    fps = len(test_dataset) / total_time
    print(f"\nInference complete: {total_time:.1f}s, {fps:.1f} fps")

    # Convert motions to absolute poses (TartanVO format)
    # ses2poses_quat: converts se(3) motions to absolute poses as quaternions
    pose_list = ses2poses_quat(np.array(motion_list))  # (N, 7): x y z qx qy qz qw

    # Convert to 4x4 matrices
    pred_poses = []
    for row in pose_list:
        T = quat_to_pose_matrix(*row)
        pred_poses.append(T)

    # GT poses
    gt_poses = seq.get_gt_poses()

    # Truncate to same length
    n = min(len(pred_poses), len(gt_poses))
    pred_poses = pred_poses[:n]
    gt_poses = gt_poses[:n]

    # Compute metrics
    pred_pos = poses_to_positions(pred_poses)
    gt_pos = poses_to_positions(gt_poses)

    ate = compute_ate(pred_pos, gt_pos, align=True)
    rpe = compute_rpe(pred_poses, gt_poses, delta=1)

    print(f"\n--- Results ---")
    print(f"ATE RMSE:  {ate['rmse']:.4f} m")
    print(f"ATE Mean:  {ate['mean']:.4f} m")
    print(f"ATE Median: {ate['median']:.4f} m")
    print(f"Scale:     {ate['scale']:.4f}")
    print(f"RPE Trans: {rpe['trans_rmse']:.4f} m/frame")
    print(f"RPE Rot:   {rpe['rot_rmse']:.2f} deg/frame")
    print(f"FPS:       {fps:.1f}")

    # Save results
    os.makedirs(RESULTS_DIR, exist_ok=True)
    prefix = f"{RESULTS_DIR}/{environment}_{trajectory}"

    # Save metrics
    metrics = {
        "model": "TartanVO",
        "sequence": f"{environment}/{difficulty}/{trajectory}",
        "num_frames": n,
        "tracking_rate": 100.0,  # TartanVO always produces output
        "fps": round(fps, 1),
        "total_time_s": round(total_time, 1),
        "ate": {k: v for k, v in ate.items() if k != "aligned_positions"},
        "rpe": rpe,
    }
    with open(f"{prefix}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Save predicted poses (TartanAir format)
    np.savetxt(f"{prefix}_pred_poses.txt", pose_list[:n])

    # Plot trajectory
    from src.evaluation.metrics import umeyama_alignment
    s, R, t, _ = umeyama_alignment(pred_pos, gt_pos)
    aligned_poses = []
    for T in pred_poses:
        T_aligned = np.eye(4)
        T_aligned[:3, :3] = s * R @ T[:3, :3]
        T_aligned[:3, 3] = s * R @ T[:3, 3] + t
        aligned_poses.append(T_aligned)

    plot_trajectory(
        gt_poses, aligned_poses,
        title=f"TartanVO on {environment}/{trajectory} (ATE: {ate['rmse']:.3f}m)",
        save_path=f"{prefix}_trajectory.png",
    )

    print(f"\nResults saved to {prefix}_*")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Run TartanVO benchmark")
    parser.add_argument("--trajectory", type=str, default="P000", help="Trajectory name (e.g., P000)")
    parser.add_argument("--environment", type=str, default="ocean", help="TartanAir environment")
    parser.add_argument("--difficulty", type=str, default="Easy", help="Difficulty level")
    parser.add_argument("--all", action="store_true", help="Run on all trajectories")
    args = parser.parse_args()

    if args.all:
        trajectories = list_trajectories(TARTANAIR_ROOT, args.environment, args.difficulty)
        print(f"Running TartanVO on {len(trajectories)} trajectories: {trajectories}")

        all_metrics = []
        for traj in trajectories:
            try:
                metrics = run_tartanvo_on_sequence(traj, args.environment, args.difficulty)
                all_metrics.append(metrics)
            except Exception as e:
                print(f"\nERROR on {traj}: {e}")
                all_metrics.append({"sequence": traj, "error": str(e)})

        # Summary table
        print(f"\n{'='*60}")
        print(f"SUMMARY: TartanVO on {args.environment}/{args.difficulty}")
        print(f"{'='*60}")
        print(f"{'Trajectory':<12} {'ATE RMSE':>10} {'RPE Trans':>10} {'RPE Rot':>10} {'FPS':>6}")
        print("-" * 50)
        for m in all_metrics:
            if "error" in m:
                print(f"{m['sequence']:<12} {'FAILED':>10}")
            else:
                traj = m["sequence"].split("/")[-1]
                print(f"{traj:<12} {m['ate']['rmse']:>10.4f} {m['rpe']['trans_rmse']:>10.4f} {m['rpe']['rot_rmse']:>10.2f} {m['fps']:>6.1f}")

        # Save summary
        os.makedirs(RESULTS_DIR, exist_ok=True)
        with open(f"{RESULTS_DIR}/summary.json", "w") as f:
            json.dump(all_metrics, f, indent=2)
        print(f"\nSummary saved to {RESULTS_DIR}/summary.json")
    else:
        run_tartanvo_on_sequence(args.trajectory, args.environment, args.difficulty)


if __name__ == "__main__":
    main()
