"""
NTNU Underwater dataset loader for benchmarking.
Loads extracted images and matches with GT poses via timestamps.
"""

import numpy as np
from pathlib import Path
from src.utils.trajectory import quat_to_pose_matrix


class NTNUSequence:
    """
    Loads a single NTNU underwater trajectory for benchmarking.

    Usage:
        from src.utils.paths import ntnu_data_root
        seq = NTNUSequence(str(ntnu_data_root() / "dumbbell"))
        for i in range(len(seq)):
            img_path = seq.get_image_path(i)
        gt_poses = seq.get_gt_poses()
    """

    # NTNU AlphaSense cam0 intrinsics (from NTNU repo: ariel/cam0/sensor.yaml)
    # These are approximate — check against actual calibration if available
    INTRINSICS = {
        "fx": 344.416,
        "fy": 344.416,
        "cx": 365.156,
        "cy": 257.198,
        "width": 720,
        "height": 540,
    }

    def __init__(self, data_dir: str, max_gt_offset_s: float = 0.05,
                 intrinsics: dict = None, images_subdir: str = "images"):
        """
        Args:
            data_dir: path containing <images_subdir>/, timestamps.txt, groundtruth.tum
            max_gt_offset_s: max time offset for GT matching (default 50ms)
            images_subdir: which subdir under data_dir holds the frames (default
                "images"; e.g. "images_funiegan" for enhanced variants)
        """
        self.data_dir = Path(data_dir)
        self.image_dir = self.data_dir / images_subdir
        self.max_gt_offset = max_gt_offset_s
        self._intrinsics = intrinsics if intrinsics is not None else self.INTRINSICS.copy()

        # Load timestamps
        ts_file = self.data_dir / "timestamps.txt"
        self.timestamps = []
        self.image_files = []
        with open(ts_file) as f:
            for line in f:
                parts = line.strip().split()
                self.timestamps.append(float(parts[0]))
                self.image_files.append(str(self.image_dir / parts[1]))
        self.timestamps = np.array(self.timestamps)

        # Load GT poses (TUM format: timestamp x y z qx qy qz qw)
        gt_file = self.data_dir / "groundtruth.tum"
        gt_data = np.loadtxt(str(gt_file))
        self.gt_timestamps = gt_data[:, 0]
        self.gt_poses_raw = gt_data[:, 1:]  # (N, 7): x y z qx qy qz qw

        # Match image timestamps to GT
        self._match_gt()

    def _match_gt(self):
        """Match each image timestamp to nearest GT pose."""
        self.matched_gt_poses = []
        self.valid_indices = []

        for i, ts in enumerate(self.timestamps):
            idx = np.argmin(np.abs(self.gt_timestamps - ts))
            offset = abs(self.gt_timestamps[idx] - ts)

            if offset <= self.max_gt_offset:
                pose_data = self.gt_poses_raw[idx]
                # TUM format: x y z qx qy qz qw
                T = quat_to_pose_matrix(
                    pose_data[0], pose_data[1], pose_data[2],
                    pose_data[3], pose_data[4], pose_data[5], pose_data[6],
                )
                self.matched_gt_poses.append(T)
                self.valid_indices.append(i)

        print(f"Matched {len(self.valid_indices)}/{len(self.timestamps)} images to GT "
              f"(max offset: {self.max_gt_offset*1000:.0f}ms)")

    def __len__(self):
        return len(self.valid_indices)

    def get_image_path(self, idx: int) -> str:
        """Get image path for matched index idx."""
        return self.image_files[self.valid_indices[idx]]

    def get_image_timestamp(self, idx: int) -> float:
        """Get timestamp for matched index idx."""
        return self.timestamps[self.valid_indices[idx]]

    def get_gt_poses(self) -> list:
        """Get list of (4,4) GT pose matrices (matched to images)."""
        return self.matched_gt_poses

    def get_gt_positions(self) -> np.ndarray:
        """Get (N, 3) GT position array."""
        return np.array([p[:3, 3] for p in self.matched_gt_poses])

    def get_intrinsics(self) -> dict:
        return self._intrinsics.copy()

    def get_intrinsics_matrix(self) -> np.ndarray:
        K = np.eye(3)
        K[0, 0] = self._intrinsics["fx"]
        K[1, 1] = self._intrinsics["fy"]
        K[0, 2] = self._intrinsics["cx"]
        K[1, 2] = self._intrinsics["cy"]
        return K

    def info(self) -> str:
        pos = self.get_gt_positions()
        traj_len = float(np.sum(np.linalg.norm(np.diff(pos, axis=0), axis=1)))
        return (
            f"NTNU Dumbbell: {len(self)} frames matched, "
            f"GT trajectory length: {traj_len:.1f}m, "
            f"Duration: {self.timestamps[self.valid_indices[-1]] - self.timestamps[self.valid_indices[0]]:.1f}s"
        )
