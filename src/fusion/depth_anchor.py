"""Depth-anchored fusion (Method C): barometer-Z replacement + optional gyro
yaw drift correction for monocular VO.

Methods A (RI-EKF, riekf.py) and B (direct IMU scale, imu_scale.py) both fail
on AUV depth-keeping motion (Martinelli 2014 unobservability). The only fusion
contribution that consistently helps on this dataset is replacing VO Z with
pressure-sensor depth (exp_004a, -34% ATE on mclab_1 with TartanVO).

This module generalises that approach to all 3 monocular VO baselines and
adds an optional gyro-derived yaw correction with per-window re-anchoring
to bound bias-induced drift.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation

from src.fusion.io import VOTrajectory, ImuStream, slice_imu_between
from src.fusion.imu_init import ImuInitResult
from src.fusion.imu_preintegration import _so3_exp


WATER_RHO = 1025.0   # kg/m^3 (per exp_004a convention)
GRAVITY   = 9.81     # m/s^2
# AUDIT 2026-09-01 (finding C1): barometer.csv::pressure_pa (from /mavros/imu/static_pressure) is NOT in Pa of
# water column on this dataset. Measured sensitivity ~245-250 units per metre of depth (vs rho*g = 10055 Pa/m),
# i.e. the nominal conversion is wrong by ~40x. exp_197-199 used the nominal gain and are INVALID.
# The physical unit of the field has not been identified; any future anchoring must pass an explicit,
# independently determined gain (baro_units_per_m) -- there is no default.


@dataclass
class DepthAnchorResult:
    fused_tum: np.ndarray         # (N, 8) [t, x, y, z, qx, qy, qz, qw]
    z_baro_relative: np.ndarray   # (N,)   depth offset from frame 0 (m)
    baro_slope: float | None
    yaw_offset_applied: bool


def load_barometer_csv(path: Path | str) -> np.ndarray:
    df = pd.read_csv(path, usecols=["timestamp", "pressure_pa"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df.to_numpy(dtype=np.float64)


def _interp_at(ts_src, vals_src, ts_dst):
    f = interp1d(ts_src, vals_src, kind="linear",
                 bounds_error=False, fill_value=np.nan)
    return f(ts_dst)


def _baro_to_depth(pressure_pa, units_per_m=None):
    """Convert the stored barometer column to metres of depth.

    units_per_m: sensitivity of the stored column in units per metre of depth. REQUIRED (see audit note
    above); the nominal rho*g is not a valid default for this dataset.
    """
    if units_per_m is None:
        raise ValueError("barometer column is not in Pa (audit 2026-09-01 C1); pass units_per_m explicitly")
    return pressure_pa / units_per_m


def _compute_imu_yaw(vo: VOTrajectory, imu: ImuStream, init: ImuInitResult) -> np.ndarray:
    N = len(vo.timestamps)
    yaws = np.zeros(N)
    R_world_imu = init.R_world_imu0.copy()
    yaw_axis_world = np.array([0.0, 1.0, 0.0])  # camera Y-down at t=0 = world vertical

    for i in range(1, N):
        win = slice_imu_between(imu, float(vo.timestamps[i - 1]), float(vo.timestamps[i]))
        dR = np.eye(3)
        for k in range(len(win.timestamps) - 1):
            dt = float(win.timestamps[k + 1] - win.timestamps[k])
            if dt <= 0 or dt > 0.5:
                continue
            w = win.gyro[k] - init.gyro_bias
            dR = dR @ _so3_exp(w * dt)
        R_world_imu = R_world_imu @ dR
        rotvec = Rotation.from_matrix(R_world_imu).as_rotvec()
        yaws[i] = float(rotvec @ yaw_axis_world)
    return yaws


def _compute_vo_yaw(vo: VOTrajectory) -> np.ndarray:
    N = len(vo.timestamps)
    yaws = np.zeros(N)
    yaw_axis_world = np.array([0.0, 1.0, 0.0])
    R0 = Rotation.from_quat(vo.poses[0, 3:7]).as_matrix()
    for i in range(N):
        Ri = Rotation.from_quat(vo.poses[i, 3:7]).as_matrix()
        dR = R0.T @ Ri
        rotvec = Rotation.from_matrix(dR).as_rotvec()
        yaws[i] = float(rotvec @ yaw_axis_world)
    return yaws


def _yaw_correction(vo: VOTrajectory, imu: ImuStream, init: ImuInitResult,
                    window_frames: int = 200) -> np.ndarray:
    yaw_imu = _compute_imu_yaw(vo, imu, init)
    yaw_vo = _compute_vo_yaw(vo)
    diff = yaw_imu - yaw_vo
    N = len(diff)
    correction = np.zeros(N)
    for i in range(0, N, window_frames):
        j = min(i + window_frames, N)
        correction[i:j] = float(np.mean(diff[i:j]))
    return correction


def _apply_yaw_to_quat(quat_xyzw, dyaw):
    R = Rotation.from_quat(quat_xyzw).as_matrix()
    R_yaw = Rotation.from_rotvec([0.0, dyaw, 0.0]).as_matrix()
    return Rotation.from_matrix(R_yaw @ R).as_quat()


# Camera(OpenCV: x right, y down, z forward) -> NED (x forward, y right, z down) axis permutation.
# TartanVO reports poses in the NED convention; DROID-SLAM / DPVO in the OpenCV camera convention.
_P_NED_FROM_CV = np.array([[0.0, 0.0, 1.0],
                           [1.0, 0.0, 0.0],
                           [0.0, 1.0, 0.0]])


def gravity_alignment(init: ImuInitResult, vo_frame: str = "cv") -> np.ndarray:
    """Rotation R_up that maps the VO world frame (= camera frame at t=0) onto a gravity-aligned
    frame with +z up, using ONLY the IMU gravity estimate (no reference trajectory involved).

    vo_frame: "cv"  -> VO world axes = OpenCV camera axes at t=0 (DROID-SLAM, DPVO)
              "ned" -> VO world axes = NED camera axes at t=0 (TartanVO)
    """
    g = np.asarray(init.g_world, dtype=float)          # gravity in the OpenCV cam0 frame
    if vo_frame == "ned":
        g = _P_NED_FROM_CV @ g
    elif vo_frame != "cv":
        raise ValueError(f"unknown vo_frame {vo_frame!r}")
    g_hat = g / np.linalg.norm(g)
    target = np.array([0.0, 0.0, -1.0])                 # gravity must point to -z (z up)
    v = np.cross(g_hat, target); s = np.linalg.norm(v); c = float(g_hat @ target)
    if s < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s ** 2)   # Rodrigues


def fuse_depth_anchor(
    vo: VOTrajectory,
    barometer_path,
    imu: ImuStream | None = None,
    init: ImuInitResult | None = None,
    gt_z_at_vo: np.ndarray | None = None,
    yaw_correct: bool = False,
    yaw_window_frames: int = 200,
    gravity_align: bool = False,
    vo_frame: str = "cv",
    baro_units_per_m: float | None = None,
) -> DepthAnchorResult:
    """Replace the VO vertical coordinate by barometer depth.

    LEGACY behaviour (gravity_align=False, gt_z_at_vo given): overwrites column z of the VO's OWN output
    frame and fits the barometer gain against the reference z. For OpenCV-convention outputs (DROID,
    DPVO) column z is the FORWARD axis, so this substituted depth into the wrong axis (audit 2026-08-27,
    finding 15). Kept only for reproducing exp_120-125.

    CORRECTED behaviour (gravity_align=True, gt_z_at_vo=None): the trajectory is first rotated into a
    gravity-aligned frame (+z up) using the IMU gravity estimate, then z is replaced by
    -(depth - depth_0) with the nominal rho*g barometer gain. No reference data is used.
    """
    baro = load_barometer_csv(barometer_path)
    if gt_z_at_vo is not None and baro_units_per_m is None:
        baro_units_per_m = 1.0        # legacy path: the gain is fitted against the reference below, unit absorbed
    baro_depth = _interp_at(baro[:, 0], _baro_to_depth(baro[:, 1], baro_units_per_m), vo.timestamps)

    if gt_z_at_vo is not None:
        valid = np.isfinite(baro_depth) & np.isfinite(gt_z_at_vo)
        slope = float(np.polyfit(baro_depth[valid], gt_z_at_vo[valid], 1)[0])
    else:
        slope = -1.0                                     # z up, depth down: nominal gain, no fit

    z_rel = slope * (baro_depth - baro_depth[0])

    pos = vo.poses[:, 0:3].copy()
    quat = vo.poses[:, 3:7].copy()
    if gravity_align:
        if init is None:
            raise ValueError("gravity_align=True requires the IMU init (gravity in the cam0 frame)")
        R_up = gravity_alignment(init, vo_frame)
        pos = pos @ R_up.T
        quat = (Rotation.from_matrix(R_up) * Rotation.from_quat(quat)).as_quat()
        pos -= pos[0]                                    # anchor at the first frame

    fused = np.zeros((len(vo.timestamps), 8))
    fused[:, 0] = vo.timestamps
    fused[:, 1:4] = pos
    fused[:, 4:8] = quat
    valid_z = np.isfinite(z_rel)
    fused[valid_z, 3] = pos[0, 2] + z_rel[valid_z]

    if yaw_correct:
        if imu is None or init is None:
            raise ValueError("yaw_correct=True requires imu and init")
        correction = _yaw_correction(vo, imu, init, yaw_window_frames)
        for i in range(len(vo.timestamps)):
            fused[i, 4:8] = _apply_yaw_to_quat(fused[i, 4:8], correction[i])
            cy = np.cos(correction[i]); sy = np.sin(correction[i])
            x, z = fused[i, 1], fused[i, 3]
            fused[i, 1] = cy * x + sy * z
            fused[i, 3] = -sy * x + cy * z

    return DepthAnchorResult(
        fused_tum=fused,
        z_baro_relative=z_rel,
        baro_slope=slope,
        yaw_offset_applied=yaw_correct,
    )
