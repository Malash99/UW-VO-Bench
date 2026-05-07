"""Direct IMU-anchored scale recovery for monocular VO.

Loose-coupled, non-recursive alternative to the RI-EKF in `riekf.py`. Instead
of running an error-state filter (which suffers from accel-bias unobservability
on slow planar AUV motion — see exp_100 attempt), we exploit a single insight:

    Both the VO and the IMU report relative motion between consecutive
    keyframes. The IMU's metric distance is anchored by gravity. The VO's
    distance is up to an unknown global scale s. Over many short windows,
    the median ratio  d_imu / d_vo  is a robust estimate of s.

We then apply  p_vo_metric = s * p_vo  to recover the metric trajectory.

Why this works where the EKF didn't:
  • No recursion → no drift accumulation. Each window is independent.
  • Median over many windows → robust to outliers (occasional VO failures,
    IMU spikes, brief stationary segments where the ratio is undefined).
  • Accel bias only matters for the *magnitude* of d_imu within a single
    short window (~1s). Over many windows the bias-induced multiplicative
    error averages out (it's signed, motion-direction-dependent).
  • Gravity is removed in the world frame using the gravity vector from
    `imu_init.py` (which we verified is physically correct: ~[0, 9.31, 2.79]
    for MCLab AUV at 17° pitch).

This is a *post-hoc, offline* operation. Output is a re-scaled VO trajectory
in the same TUM format as the raw VO output.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation

from src.fusion.io import VOTrajectory, ImuStream, slice_imu_between
from src.fusion.imu_init import ImuInitResult
from src.fusion.imu_preintegration import preintegrate, predict_state


@dataclass
class ScaleResult:
    scale: float                  # global scale factor s; p_metric = s * p_vo
    scales_per_window: np.ndarray # (M,) per-window scale ratios (debug/audit)
    n_windows: int
    n_valid: int                  # windows that passed the magnitude threshold
    median_d_imu: float           # median |Δp_imu| over valid windows (sanity)
    median_d_vo: float            # median |Δp_vo| over valid windows (sanity)


def _vo_relative_translation_imu(vo: VOTrajectory, i: int, j: int,
                                  T_cam_imu: np.ndarray) -> np.ndarray:
    """Translation between VO keyframes i,j expressed in the IMU body frame at i.

    VO poses are world←camera at each frame, with world = camera frame at t=0.
    The IMU-frame translation is what we need to compare against IMU integration.
    """
    T_imu_cam = np.linalg.inv(T_cam_imu)

    def T_of(idx):
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat(vo.poses[idx, 3:7]).as_matrix()
        T[:3, 3] = vo.poses[idx, 0:3]
        return T

    T_i = T_of(i)
    T_j = T_of(j)
    dT_cam = np.linalg.inv(T_i) @ T_j         # camera frame, body of i
    dT_imu = T_imu_cam @ dT_cam @ T_cam_imu   # IMU frame, body of i
    return dT_imu[:3, 3]


def estimate_scale(
    vo: VOTrajectory,
    imu: ImuStream,
    init: ImuInitResult,
    window_frames: int = 20,
    stride: int = 5,
    min_d_vo: float = 0.05,        # m — skip windows where VO motion is tiny
    min_d_imu: float = 0.05,       # m — skip windows where IMU motion is tiny
    huber_outlier_frac: float = 0.1,  # discard top/bottom 10% of scale ratios
) -> ScaleResult:
    """Estimate global VO→metric scale from windowed IMU integration.

    For each sliding window of `window_frames` VO keyframes:
        1. Pre-integrate IMU between window start/end.
        2. Use predict_state to obtain p_imu_world(window_end), starting from
           v=0, p=0, R=R_world_imu0 — this gives the IMU-implied displacement
           after gravity removal.
        3. Compare its magnitude to ‖p_vo(end)-p_vo(start)‖ (in IMU frame).

    Then take the median of the per-window ratios as the global scale.

    The v=0 assumption introduces error when the AUV is actually moving at
    window start. We mitigate this by:
      - Using short windows (~1s at 20Hz VO) so velocity-induced position
        error stays bounded
      - Median over many windows averages out the per-window velocity error
      - Discarding outliers via huber_outlier_frac
    """
    N = len(vo.timestamps)
    if N < window_frames + 1:
        raise ValueError(f"Need >= {window_frames+1} VO frames, got {N}")

    scales = []
    d_imus = []
    d_vos = []

    for k0 in range(0, N - window_frames, stride):
        k1 = k0 + window_frames
        t0 = float(vo.timestamps[k0])
        t1 = float(vo.timestamps[k1])
        imu_win = slice_imu_between(imu, t0, t1)
        if len(imu_win.timestamps) < 4:
            continue

        pre = preintegrate(imu_win, init.accel_bias, init.gyro_bias)

        # IMU-implied displacement: predict from v=0, p=0, R=R_world_imu0
        # The result p_imu is the metric translation of the IMU body in world
        # frame, including gravity removal. With v=0 assumption this is the
        # double-integral of (a - g_world) over the window.
        _, _, p_imu = predict_state(
            pre, init.R_world_imu0, np.zeros(3), np.zeros(3), init.g_world,
        )
        d_imu = float(np.linalg.norm(p_imu))

        # VO translation between same two keyframes, in IMU body frame at k0
        # (so it's directly comparable in magnitude — frame is irrelevant for ‖·‖
        # but keeping it explicit for clarity)
        t_vo = _vo_relative_translation_imu(vo, k0, k1, init.T_cam_imu)
        d_vo = float(np.linalg.norm(t_vo))

        if d_vo < min_d_vo or d_imu < min_d_imu:
            continue

        scales.append(d_imu / d_vo)
        d_imus.append(d_imu)
        d_vos.append(d_vo)

    scales_arr = np.array(scales, dtype=np.float64)
    if scales_arr.size == 0:
        raise RuntimeError("No valid windows for scale estimation. "
                           "Check that VO and IMU cover the same time range.")

    # Trim outliers — sort and discard tails
    if huber_outlier_frac > 0 and scales_arr.size > 10:
        n_trim = int(huber_outlier_frac * scales_arr.size)
        sorted_s = np.sort(scales_arr)
        trimmed = sorted_s[n_trim: scales_arr.size - n_trim]
        scale_global = float(np.median(trimmed))
    else:
        scale_global = float(np.median(scales_arr))

    return ScaleResult(
        scale=scale_global,
        scales_per_window=scales_arr,
        n_windows=int(np.ceil((N - window_frames) / stride)),
        n_valid=int(scales_arr.size),
        median_d_imu=float(np.median(d_imus)) if d_imus else 0.0,
        median_d_vo=float(np.median(d_vos)) if d_vos else 0.0,
    )


def apply_scale_to_vo(vo: VOTrajectory, scale: float) -> np.ndarray:
    """Return (N,8) TUM array: timestamps + scaled positions + original quats."""
    out = np.zeros((len(vo.timestamps), 8))
    out[:, 0] = vo.timestamps
    out[:, 1:4] = vo.poses[:, 0:3] * scale
    out[:, 4:8] = vo.poses[:, 3:7]
    return out
