"""
Generate trajectory plots (3D + top-down) from saved pred_poses.txt / gt_poses_matched.txt.

Idempotent — safe to re-run. Produces trajectory.png in the same directory.

Usage:
    python scripts/plot_results.py results/droid_slam_mclab/mclab_1
    python scripts/plot_results.py --all-under results/droid_slam_mclab
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.evaluation.metrics import umeyama_alignment


def plot_one(result_dir: Path):
    pred_path = result_dir / "pred_poses.txt"
    gt_path = result_dir / "gt_poses_matched.txt"
    if not pred_path.exists() or not gt_path.exists():
        print(f"  skip {result_dir.name}: missing pred or gt poses")
        return False

    pred = np.loadtxt(pred_path, skiprows=1)
    gt = np.loadtxt(gt_path, skiprows=1)
    if pred.ndim == 1:
        pred = pred[None, :]
        gt = gt[None, :]
    pred_xyz = pred[:, :3]
    gt_xyz = gt[:, :3]

    s, R, t, aligned = umeyama_alignment(pred_xyz, gt_xyz)

    fig = plt.figure(figsize=(15, 5))

    ax3d = fig.add_subplot(131, projection="3d")
    ax3d.plot(gt_xyz[:, 0], gt_xyz[:, 1], gt_xyz[:, 2], "b-", label="GT", linewidth=1.2)
    ax3d.plot(aligned[:, 0], aligned[:, 1], aligned[:, 2], "r-", label="Predicted", linewidth=1.2)
    ax3d.set_xlabel("X (m)"); ax3d.set_ylabel("Y (m)"); ax3d.set_zlabel("Z (m)")
    ax3d.set_title("3D Trajectory (Sim(3)-aligned)")
    ax3d.legend()

    ax_xy = fig.add_subplot(132)
    ax_xy.plot(gt_xyz[:, 0], gt_xyz[:, 1], "b-", label="GT", linewidth=1.2)
    ax_xy.plot(aligned[:, 0], aligned[:, 1], "r-", label="Predicted", linewidth=1.2)
    ax_xy.set_xlabel("X (m)"); ax_xy.set_ylabel("Y (m)")
    ax_xy.set_title("Top-down (XY)")
    ax_xy.set_aspect("equal", adjustable="datalim")
    ax_xy.legend(); ax_xy.grid(alpha=0.3)

    ax_err = fig.add_subplot(133)
    err = np.linalg.norm(aligned - gt_xyz, axis=1)
    ax_err.plot(err, "k-", linewidth=0.8)
    ax_err.set_xlabel("Frame"); ax_err.set_ylabel("|err| (m)")
    ax_err.set_title(f"Per-frame ATE  (RMSE={np.sqrt((err**2).mean()):.3f}m, scale={s:.3f})")
    ax_err.grid(alpha=0.3)

    plt.suptitle(result_dir.name)
    plt.tight_layout()
    out = result_dir / "trajectory.png"
    plt.savefig(out, dpi=120)
    plt.close(fig)
    print(f"  saved {out}")
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir", nargs="?", help="single result directory")
    p.add_argument("--all-under", help="recurse: plot every subdir with pred_poses.txt")
    args = p.parse_args()

    if args.all_under:
        root = Path(args.all_under)
        targets = sorted({f.parent for f in root.rglob("pred_poses.txt")})
        if not targets:
            print(f"no pred_poses.txt under {root}")
            sys.exit(1)
        for d in targets:
            print(f"plot {d}")
            plot_one(d)
    elif args.dir:
        plot_one(Path(args.dir))
    else:
        p.print_help(); sys.exit(1)


if __name__ == "__main__":
    main()
