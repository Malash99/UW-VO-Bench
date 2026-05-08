"""I/O for VO+IMU fusion: trajectory loaders, IMU CSV loader, time alignment.

VO trajectories on disk come in two flavors:
  - TartanVO: 7 cols (tx ty tz qx qy qz qw), no header, no timestamp.
  - DPVO/DROID-SLAM: 7 cols with header line "tx ty tz qx qy qz qw".
Frame timestamps come from <ntnu_root>/<seq>/timestamps.txt (col 0 = unix seconds).

IMU CSV (extracted by scripts/extract_ntnu_mclab_sensors.py) is:
  timestamp,ax,ay,az,wx,wy,wz,qx,qy,qz,qw
We drop the all-zero quaternion columns.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

from src.utils.paths import ntnu_seq_dir


@dataclass
class VOTrajectory:
    timestamps: np.ndarray   # (N,) unix seconds
    poses: np.ndarray        # (N,7) tx ty tz qx qy qz qw  (world frame)


@dataclass
class ImuStream:
    timestamps: np.ndarray   # (M,)
    accel: np.ndarray        # (M,3) m/s^2 in IMU body frame
    gyro: np.ndarray         # (M,3) rad/s


def _gt_matched_timestamps(sequence: str, max_dt: float = 0.05) -> np.ndarray:
    """Return the subset of image timestamps that have a GT match within max_dt seconds.

    The VO scripts run on exactly this subset — so pred_poses.txt rows correspond
    1-to-1 with these timestamps. This mirrors the selection logic in
    scripts/run_tartanvo_mclab.py and equivalents.
    """
    seq_dir = ntnu_seq_dir(sequence)
    ts_all = np.loadtxt(seq_dir / "timestamps.txt", usecols=0, dtype=np.float64)
    gt = np.loadtxt(seq_dir / "groundtruth.tum", dtype=np.float64)
    gt_ts = gt[:, 0]
    matched = []
    for t in ts_all:
        if np.abs(gt_ts - t).min() <= max_dt:
            matched.append(t)
    return np.array(matched, dtype=np.float64)


def load_vo_trajectory(pred_poses_file: str | Path, sequence: str) -> VOTrajectory:
    """Load 7-col VO trajectory + matching frame timestamps.

    Auto-detects header. Timestamps come from the GT-matched image subset
    (same selection logic the VO scripts use). Raises if pose count and
    timestamp count don't agree after matching.
    """
    pred_path = Path(pred_poses_file)
    if not pred_path.is_file():
        raise FileNotFoundError(f"VO pose file missing: {pred_path}")

    with open(pred_path) as f:
        first = f.readline().strip()
    has_header = first.startswith("tx") or first.startswith("# ")
    poses = np.loadtxt(pred_path, skiprows=1 if has_header else 0)
    if poses.ndim != 2 or poses.shape[1] != 7:
        raise ValueError(f"Expected (N,7) pose array from {pred_path}, got {poses.shape}")

    ts = _gt_matched_timestamps(sequence)
    if ts.shape[0] != poses.shape[0]:
        raise ValueError(
            f"Frame count mismatch after GT-matching: {pred_path.name} has {poses.shape[0]} "
            f"rows but found {ts.shape[0]} GT-matched image timestamps for '{sequence}'. "
            f"Check that the VO was run on the same sequence."
        )
    return VOTrajectory(timestamps=ts.astype(np.float64), poses=poses.astype(np.float64))


def load_imu_csv(imu_csv: str | Path) -> ImuStream:
    """Load IMU CSV → ImuStream. Drops columns past wz (which are all-zero in this dataset)."""
    df = pd.read_csv(imu_csv, usecols=["timestamp", "ax", "ay", "az", "wx", "wy", "wz"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    return ImuStream(
        timestamps=df["timestamp"].to_numpy(dtype=np.float64),
        accel=df[["ax", "ay", "az"]].to_numpy(dtype=np.float64),
        gyro=df[["wx", "wy", "wz"]].to_numpy(dtype=np.float64),
    )


def slice_imu_between(imu: ImuStream, t_start: float, t_end: float) -> ImuStream:
    """Return IMU samples with t_start <= t < t_end. Used per VO interval for pre-integration."""
    if t_end < t_start:
        raise ValueError(f"slice_imu_between: t_end ({t_end}) < t_start ({t_start})")
    i0 = int(np.searchsorted(imu.timestamps, t_start, side="left"))
    i1 = int(np.searchsorted(imu.timestamps, t_end, side="left"))
    return ImuStream(
        timestamps=imu.timestamps[i0:i1],
        accel=imu.accel[i0:i1],
        gyro=imu.gyro[i0:i1],
    )


def load_groundtruth_tum(seq: str) -> np.ndarray:
    """Load <seq>/groundtruth.tum → (N,8) [t,tx,ty,tz,qx,qy,qz,qw]."""
    return np.loadtxt(ntnu_seq_dir(seq) / "groundtruth.tum", dtype=np.float64)
