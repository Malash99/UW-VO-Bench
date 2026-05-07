"""IMU initialization: gravity vector + gyro bias from a stationary segment,
plus cam-IMU extrinsic loading.

Key insight from exp_004c failure (and the first riekf run):
  - Stationary-window gravity alignment is unreliable when the AUV is already
    moving at sequence start.
  - The correct approach: use T_cam_imu from Kalibr to set R_world_imu0.
    The VO world frame is the camera frame at t=0, so R_world_cam0 = I, and
    R_world_imu0 = R_cam_imu^T = R_imu_cam.
  - The stationary window is ONLY used for gyro bias estimation; if no
    stationary window is found we use zero bias (which the filter will refine).
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import yaml

from src.fusion.io import ImuStream

GRAVITY_MAGNITUDE = 9.81  # m/s^2

_CFG_CACHE: dict | None = None


def _load_paths_yaml() -> dict:
    global _CFG_CACHE
    if _CFG_CACHE is None:
        cfg_path = Path(__file__).resolve().parents[2] / "configs" / "paths.yaml"
        with open(cfg_path) as f:
            _CFG_CACHE = yaml.safe_load(f)
    return _CFG_CACHE


def load_T_cam_imu() -> np.ndarray:
    """Load cam0-IMU extrinsic (4×4) from configs/paths.yaml.

    T_cam_imu transforms a point from IMU body frame to cam0 frame (Kalibr convention):
        p_cam = T_cam_imu @ p_imu
    """
    cfg = _load_paths_yaml()
    rows = cfg["ntnu_mclab_T_cam_imu"]
    return np.array(rows, dtype=np.float64)


def load_timeshift() -> float:
    """t_cam = t_imu + timeshift_cam_imu (seconds)."""
    return float(_load_paths_yaml()["ntnu_mclab_timeshift_cam_imu"])


@dataclass
class ImuInitResult:
    g_world: np.ndarray       # (3,) gravity in world frame, e.g. [0,0,-9.81]
    R_world_imu0: np.ndarray  # (3,3) rotation world ← IMU at t=0
    T_cam_imu: np.ndarray     # (4,4) from configs — used by the filter for VO meas. transform
    accel_bias: np.ndarray    # (3,)
    gyro_bias: np.ndarray     # (3,)
    stationary_window: tuple[int, int] | None  # indices into imu, None = fallback used


def find_stationary_window(
    imu: ImuStream,
    window_s: float = 2.0,
    accel_var_thresh: float = 0.05,  # (m/s^2)^2  — sum of per-axis variances
    gyro_var_thresh: float = 0.01,   # (rad/s)^2   — std ~0.1 rad/s = 5.7 deg/s
) -> tuple[int, int] | None:
    """Sliding-window search for the first stationary segment.

    Returns (i0, i1) indices into imu arrays, or None if none found.
    """
    if len(imu.timestamps) < 4:
        return None
    dt_med = float(np.median(np.diff(imu.timestamps)))
    n = max(2, int(round(window_s / dt_med)))
    if n >= len(imu.timestamps):
        return None

    A = imu.accel
    G = imu.gyro
    A2 = (A * A).cumsum(axis=0)
    Asum = A.cumsum(axis=0)
    G2 = (G * G).cumsum(axis=0)
    Gsum = G.cumsum(axis=0)

    def window_var(C2, Csum, i0, i1):
        s2 = C2[i1 - 1] - (C2[i0 - 1] if i0 > 0 else 0)
        s = Csum[i1 - 1] - (Csum[i0 - 1] if i0 > 0 else 0)
        m = s / (i1 - i0)
        return (s2 / (i1 - i0) - m * m).sum()

    for i0 in range(0, len(imu.timestamps) - n):
        i1 = i0 + n
        if (window_var(A2, Asum, i0, i1) < accel_var_thresh and
                window_var(G2, Gsum, i0, i1) < gyro_var_thresh):
            return (i0, i1)
    return None


def init_from_imu(imu: ImuStream, window_s: float = 2.0) -> ImuInitResult:
    """Initialize gravity + biases.

    R_world_imu0: from Kalibr T_cam_imu (VO world = camera frame at t=0).
    g_world: from mean accelerometer reading over the available IMU window.
             Under quasi-constant-velocity (or stationary) the specific force mean
             is the negative of gravity in the body frame, so:
             g_world = R_world_imu0 @ (-mean_accel).
             This handles arbitrary IMU mounting orientation and AUV tilt.
    Gyro bias: only from a clearly stationary window (accel+gyro var thresholds);
               zero otherwise — do NOT estimate from a moving window.
    """
    T_cam_imu = load_T_cam_imu()
    R_cam_imu = T_cam_imu[:3, :3]      # IMU → cam  (Kalibr: p_cam = T_cam_imu @ p_imu)
    # R_world_imu0 maps IMU body vectors → world (camera) frame at t=0.
    # World frame = camera frame at t=0, so R_world_imu0 = R_cam_imu.
    R_world_imu0 = R_cam_imu.copy()

    # Gravity: prefer stationary window (clean gravity signal) over first-5s mean
    # (which may be contaminated by vehicle acceleration at mission start).
    win = find_stationary_window(imu, window_s=window_s)
    if win is not None:
        i0, i1 = win
        a_mean = imu.accel[i0:i1].mean(axis=0)
    else:
        n_init = min(len(imu.accel), max(10, int(5.0 * 200)))
        a_mean = imu.accel[:n_init].mean(axis=0)
    a_mag = np.linalg.norm(a_mean)
    if 8.5 < a_mag < 11.0:
        g_world = R_world_imu0 @ (-a_mean)
    else:
        # Fallback: camera Y is down → gravity = [0, g, 0] in world frame
        g_world = np.array([0.0, GRAVITY_MAGNITUDE, 0.0])

    # Gyro bias: ONLY from a stationary window — avoid contaminating with motion
    if win is not None:
        i0, i1 = win
        # Extra guard: gyro mean must be plausible (< 0.1 rad/s ≈ 5.7 deg/s)
        g_mean = imu.gyro[i0:i1].mean(axis=0)
        if np.linalg.norm(g_mean) < 0.10:
            gyro_bias = g_mean
        else:
            gyro_bias = np.zeros(3)
            win = None  # treat as no stationary window found
    else:
        gyro_bias = np.zeros(3)

    return ImuInitResult(
        g_world=g_world,
        R_world_imu0=R_world_imu0,
        T_cam_imu=T_cam_imu,
        accel_bias=np.zeros(3),
        gyro_bias=gyro_bias,
        stationary_window=win,
    )
