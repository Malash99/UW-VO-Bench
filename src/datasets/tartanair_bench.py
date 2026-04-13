"""
TartanAir dataset loader for benchmarking.
Provides image paths and GT poses for a given environment/trajectory.
"""

import os
import numpy as np
from pathlib import Path
from src.utils.trajectory import load_tartanair_poses


class TartanAirSequence:
    """
    Loads a single TartanAir trajectory for benchmarking.

    Usage:
        seq = TartanAirSequence(root, "ocean", "Easy", "P000")
        for i in range(len(seq)):
            img_path = seq.get_image_path(i)
            # feed to VO system
        gt_poses = seq.get_gt_poses()
    """

    # TartanAir default intrinsics (pinhole, no distortion)
    INTRINSICS = {
        "fx": 320.0,
        "fy": 320.0,
        "cx": 320.0,
        "cy": 240.0,
        "width": 640,
        "height": 480,
    }

    def __init__(self, root: str, environment: str, difficulty: str, trajectory: str):
        self.root = Path(root)
        self.env = environment
        self.difficulty = difficulty
        self.traj = trajectory

        self.traj_dir = self.root / environment / difficulty / trajectory
        self.image_dir = self.traj_dir / "image_left"
        self.pose_file = self.traj_dir / "pose_left.txt"

        if not self.traj_dir.exists():
            raise FileNotFoundError(f"Trajectory not found: {self.traj_dir}")

        # Get sorted image list
        self.image_files = sorted(self.image_dir.glob("*.png"))
        if len(self.image_files) == 0:
            raise FileNotFoundError(f"No images found in {self.image_dir}")

        # Load GT poses
        self._gt_poses = load_tartanair_poses(str(self.pose_file))

        # Sanity check
        assert len(self.image_files) == len(self._gt_poses), (
            f"Image count ({len(self.image_files)}) != pose count ({len(self._gt_poses)})"
        )

    def __len__(self):
        return len(self.image_files)

    def get_image_path(self, idx: int) -> str:
        """Get absolute path to image at index idx."""
        return str(self.image_files[idx])

    def get_gt_poses(self) -> list:
        """Get list of (4,4) GT pose matrices."""
        return self._gt_poses

    def get_gt_positions(self) -> np.ndarray:
        """Get (N, 3) GT position array."""
        return np.array([p[:3, 3] for p in self._gt_poses])

    def get_intrinsics(self) -> dict:
        """Get camera intrinsics dict."""
        return self.INTRINSICS.copy()

    def get_intrinsics_matrix(self) -> np.ndarray:
        """Get 3x3 intrinsics matrix."""
        K = np.eye(3)
        K[0, 0] = self.INTRINSICS["fx"]
        K[1, 1] = self.INTRINSICS["fy"]
        K[0, 2] = self.INTRINSICS["cx"]
        K[1, 2] = self.INTRINSICS["cy"]
        return K

    def info(self) -> str:
        return (
            f"TartanAir {self.env}/{self.difficulty}/{self.traj}: "
            f"{len(self)} frames, "
            f"GT trajectory length: {self._trajectory_length():.1f}m"
        )

    def _trajectory_length(self) -> float:
        pos = self.get_gt_positions()
        return float(np.sum(np.linalg.norm(np.diff(pos, axis=0), axis=1)))


def list_trajectories(root: str, environment: str, difficulty: str = "Easy") -> list:
    """List available trajectory names for a given environment."""
    base = Path(root) / environment / difficulty
    if not base.exists():
        return []
    return sorted([d.name for d in base.iterdir() if d.is_dir() and (d / "pose_left.txt").exists()])
