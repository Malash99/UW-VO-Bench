"""
Trajectory utilities: pose conversion, accumulation, I/O.
"""

import numpy as np
from scipy.spatial.transform import Rotation
import matplotlib.pyplot as plt
from pathlib import Path


def quat_to_pose_matrix(x, y, z, qx, qy, qz, qw) -> np.ndarray:
    """Convert position + quaternion to 4x4 pose matrix."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
    T[:3, 3] = [x, y, z]
    return T


def pose_matrix_to_quat(T: np.ndarray):
    """Convert 4x4 pose matrix to (x, y, z, qx, qy, qz, qw)."""
    pos = T[:3, 3]
    quat = Rotation.from_matrix(T[:3, :3]).as_quat()  # [qx, qy, qz, qw]
    return np.concatenate([pos, quat])


def load_tartanair_poses(pose_file: str) -> list:
    """
    Load TartanAir pose file.
    Format: x y z qx qy qz qw (one pose per line, NED frame)

    Returns:
        List of (4,4) pose matrices
    """
    data = np.loadtxt(pose_file)
    poses = []
    for row in data:
        T = quat_to_pose_matrix(*row)
        poses.append(T)
    return poses


def accumulate_relative_poses(relative_poses: list, T_init: np.ndarray = None) -> list:
    """
    Accumulate relative poses into absolute trajectory.

    Args:
        relative_poses: list of (4,4) relative transformations T_{i->i+1}
        T_init: initial pose (default: identity)

    Returns:
        List of (4,4) absolute poses (length = len(relative_poses) + 1)
    """
    if T_init is None:
        T_init = np.eye(4)

    trajectory = [T_init.copy()]
    T_current = T_init.copy()

    for T_rel in relative_poses:
        T_current = T_current @ T_rel
        trajectory.append(T_current.copy())

    return trajectory


def save_trajectory(poses: list, filepath: str):
    """Save trajectory as TUM format: x y z qx qy qz qw per line."""
    with open(filepath, "w") as f:
        for i, T in enumerate(poses):
            vals = pose_matrix_to_quat(T)
            line = " ".join(f"{v:.8f}" for v in vals)
            f.write(f"{i} {line}\n")


def plot_trajectory(gt_poses: list, pred_poses: list, title: str, save_path: str = None):
    """
    Plot GT vs predicted trajectory (3D + top-down views).

    Args:
        gt_poses: list of (4,4) GT pose matrices
        pred_poses: list of (4,4) predicted pose matrices (already aligned)
        title: plot title
        save_path: if provided, save figure to this path
    """
    gt_pos = np.array([p[:3, 3] for p in gt_poses])
    pred_pos = np.array([p[:3, 3] for p in pred_poses])

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 3D view
    ax = fig.add_subplot(131, projection="3d")
    axes[0].set_visible(False)
    ax.plot(gt_pos[:, 0], gt_pos[:, 1], gt_pos[:, 2], "b-", label="GT", linewidth=1.5)
    ax.plot(pred_pos[:, 0], pred_pos[:, 1], pred_pos[:, 2], "r-", label="Predicted", linewidth=1.5)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.legend()
    ax.set_title("3D Trajectory")

    # Top-down (XY)
    axes[1].plot(gt_pos[:, 0], gt_pos[:, 1], "b-", label="GT", linewidth=1.5)
    axes[1].plot(pred_pos[:, 0], pred_pos[:, 1], "r-", label="Predicted", linewidth=1.5)
    axes[1].plot(gt_pos[0, 0], gt_pos[0, 1], "go", markersize=8, label="Start")
    axes[1].set_xlabel("X (m)")
    axes[1].set_ylabel("Y (m)")
    axes[1].set_title("Top-Down (XY)")
    axes[1].legend()
    axes[1].set_aspect("equal")
    axes[1].grid(True, alpha=0.3)

    # Side view (XZ)
    axes[2].plot(gt_pos[:, 0], gt_pos[:, 2], "b-", label="GT", linewidth=1.5)
    axes[2].plot(pred_pos[:, 0], pred_pos[:, 2], "r-", label="Predicted", linewidth=1.5)
    axes[2].set_xlabel("X (m)")
    axes[2].set_ylabel("Z (m)")
    axes[2].set_title("Side View (XZ)")
    axes[2].legend()
    axes[2].set_aspect("equal")
    axes[2].grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")

    plt.close()
