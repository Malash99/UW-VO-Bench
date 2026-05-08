"""Right-Invariant-style Error-State EKF for loose VO+IMU fusion.

State (nominal): x = (R, v, p, b_a, b_g)   with R ∈ SO(3)
Error state: δx = (δθ, δv, δp, δb_a, δb_g) ∈ R^15
Covariance: P (15×15) over δx

This is an *error-state* EKF on SE_2(3) ⊕ R^6, using:
  • Right-multiplicative SO(3) retraction:  R_new = R @ exp(δθ)
  • Pre-integrated IMU between VO keyframes (Forster) for propagation
  • SE(3) loose-coupled VO relative-pose measurements

Why this fixes exp_004c (the previous loose_ekf attempt that degraded TartanVO):
  1. Gravity is initialized from a stationary IMU window (src.fusion.imu_init).
  2. Rotation error lives in tangent space (so(3)) rather than as additive
     quaternion components, eliminating the singular Jacobians that caused
     divergence on aggressive UW rotation segments.
  3. Accelerometer / gyro biases are jointly estimated; their initial guess
     comes from data, not zero.
  4. VO translation is given a realistically large σ to reflect monocular
     scale uncertainty — IMU pre-integration recovers metric scale.

The forward pass also stores the per-keyframe predicted state, posterior state,
covariances, and IMU pre-integration deltas — everything an RTS backward
smoother needs (see rts_smoother.py).
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np
from scipy.spatial.transform import Rotation

from src.fusion.io import VOTrajectory, ImuStream, slice_imu_between
from src.fusion.imu_init import ImuInitResult
from src.fusion.imu_preintegration import (
    PreintegratedImu, preintegrate, predict_state, _so3_exp, _skew, _so3_right_jacobian,
)


def _so3_log(R: np.ndarray) -> np.ndarray:
    """SO(3) logarithm. Returns axis-angle (3,)."""
    return Rotation.from_matrix(R).as_rotvec()


def _project_so3(R: np.ndarray) -> np.ndarray:
    """Project an approximately-orthogonal matrix back onto SO(3) via SVD."""
    U, _, Vt = np.linalg.svd(R)
    R_p = U @ Vt
    if np.linalg.det(R_p) < 0:
        U[:, -1] *= -1
        R_p = U @ Vt
    return R_p


@dataclass
class FilterState:
    R: np.ndarray = field(default_factory=lambda: np.eye(3))
    v: np.ndarray = field(default_factory=lambda: np.zeros(3))
    p: np.ndarray = field(default_factory=lambda: np.zeros(3))
    b_a: np.ndarray = field(default_factory=lambda: np.zeros(3))
    b_g: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def copy(self) -> "FilterState":
        return FilterState(self.R.copy(), self.v.copy(), self.p.copy(),
                           self.b_a.copy(), self.b_g.copy())

    def apply_error(self, dx: np.ndarray) -> None:
        """Inject a 15-dim error correction into the nominal state."""
        self.R = _project_so3(self.R @ _so3_exp(dx[0:3]))
        self.v = self.v + dx[3:6]
        self.p = self.p + dx[6:9]
        self.b_a = self.b_a + dx[9:12]
        self.b_g = self.b_g + dx[12:15]


@dataclass
class FilterStep:
    """All bookkeeping for one VO keyframe — used by RTS smoother."""
    t: float
    state_pred: FilterState
    state_post: FilterState
    P_pred: np.ndarray   # 15×15
    P_post: np.ndarray   # 15×15
    F: np.ndarray        # 15×15 propagation Jacobian (k → k+1; for RTS)
    pre: Optional[PreintegratedImu] = None  # None for the first frame


@dataclass
class FilterConfig:
    """Tunable noise parameters. Defaults calibrated to MCLab + Alphasense."""
    accel_noise_density: float = 0.0186     # m/s²/√Hz  (Kalibr mclab Alphasense)
    gyro_noise_density: float = 5.87e-4     # rad/s/√Hz
    accel_random_walk: float = 4.33e-3      # m/s³/√Hz
    gyro_random_walk: float = 2.866e-3      # rad/s²/√Hz

    # VO measurement noise (loose coupling).
    # sigma_R: RPE rotation ~0.2 deg/frame ≈ 0.004 rad; use 0.05 for margin
    # sigma_t: monocular VO translation unreliable in absolute scale → loose
    sigma_R: float = 0.05                   # rad
    sigma_t: float = 0.50                   # m  (intentionally loose)

    # Initial covariance over δx = (δθ, δv, δp, δb_a, δb_g)
    init_sigma_rot: float = 0.05            # rad (gravity-aligned but yaw free)
    init_sigma_vel: float = 0.5             # m/s
    init_sigma_pos: float = 0.0             # tied at origin
    init_sigma_ba: float = 0.5              # m/s²  (large — barely informed)
    init_sigma_bg: float = 0.05             # rad/s

    # Mahalanobis gate on VO innovation (skip update if exceeded)
    mahalanobis_gate: float = 25.0


def _propagation_jacobian(R_i: np.ndarray, pre: PreintegratedImu, dt: float,
                          g_world: np.ndarray) -> np.ndarray:
    """15×15 Jacobian F = ∂x_{i+1}/∂x_i for the error-state propagation.

    Uses the standard Forster preintegration linearization. We approximate
    the bias-Jacobians using the values stored in `pre`.
    """
    F = np.eye(15)
    # δθ_{i+1}/δθ_i = ΔR^T  (right-mult retraction)
    F[0:3, 0:3] = pre.dR.T
    # δθ depends on δb_g via stored Jacobian
    F[0:3, 12:15] = pre.dR_dbg
    # δv depends on δθ_i, δb_a, δb_g
    F[3:6, 0:3] = -R_i @ _skew(pre.dv)
    F[3:6, 9:12] = R_i @ pre.dv_dba
    F[3:6, 12:15] = R_i @ pre.dv_dbg
    # δp depends on δθ_i, δv_i, δb_a, δb_g
    F[6:9, 0:3] = -R_i @ _skew(pre.dp)
    F[6:9, 3:6] = np.eye(3) * dt
    F[6:9, 9:12] = R_i @ pre.dp_dba
    F[6:9, 12:15] = R_i @ pre.dp_dbg
    return F


def _process_noise(cfg: FilterConfig, dt: float) -> np.ndarray:
    """Diagonal-block process noise Q (15×15) over the interval dt."""
    Q = np.zeros((15, 15))
    if dt <= 0:
        return Q
    sa2 = cfg.accel_noise_density ** 2
    sg2 = cfg.gyro_noise_density ** 2
    ra2 = cfg.accel_random_walk ** 2
    rg2 = cfg.gyro_random_walk ** 2
    Q[0:3, 0:3] = np.eye(3) * (sg2 * dt)            # rotation noise from gyro
    Q[3:6, 3:6] = np.eye(3) * (sa2 * dt)            # vel from accel
    Q[6:9, 6:9] = np.eye(3) * (sa2 * dt ** 3 / 3)   # pos from accel (double-int)
    Q[9:12, 9:12] = np.eye(3) * (ra2 * dt)          # accel-bias rw
    Q[12:15, 12:15] = np.eye(3) * (rg2 * dt)        # gyro-bias rw
    return Q


def _vo_relative_pose(vo: VOTrajectory, i: int,
                      T_cam_imu: np.ndarray | None = None) -> np.ndarray:
    """Return ΔT in the IMU body frame between keyframes i and i+1.

    If T_cam_imu is provided, transforms the camera-frame VO relative pose
    into the IMU body frame:
        ΔT_imu = T_imu_cam @ ΔT_cam @ T_cam_imu
    where T_imu_cam = inv(T_cam_imu).
    """
    def T_of(idx):
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat(vo.poses[idx, 3:7]).as_matrix()
        T[:3, 3] = vo.poses[idx, 0:3]
        return T

    Ti = T_of(i)
    Tj = T_of(i + 1)
    dT_cam = np.linalg.inv(Ti) @ Tj

    if T_cam_imu is None:
        return dT_cam
    T_imu_cam = np.linalg.inv(T_cam_imu)
    return T_imu_cam @ dT_cam @ T_cam_imu


def run_riekf(
    vo: VOTrajectory,
    imu: ImuStream,
    init: ImuInitResult,
    cfg: FilterConfig | None = None,
    verbose: bool = False,
) -> List[FilterStep]:
    """Forward pass. Returns one FilterStep per VO keyframe (length = N)."""
    cfg = cfg or FilterConfig()
    N = len(vo.timestamps)
    if N < 2:
        raise ValueError(f"Need ≥2 VO frames, got {N}")

    # Initial state at keyframe 0
    x = FilterState(
        R=init.R_world_imu0.copy(),
        v=np.zeros(3),
        p=np.zeros(3),
        b_a=init.accel_bias.copy(),
        b_g=init.gyro_bias.copy(),
    )
    P = np.diag([cfg.init_sigma_rot] * 3
                + [cfg.init_sigma_vel] * 3
                + [cfg.init_sigma_pos] * 3
                + [cfg.init_sigma_ba] * 3
                + [cfg.init_sigma_bg] * 3) ** 2

    steps: List[FilterStep] = [FilterStep(
        t=float(vo.timestamps[0]),
        state_pred=x.copy(), state_post=x.copy(),
        P_pred=P.copy(), P_post=P.copy(),
        F=np.eye(15), pre=None,
    )]

    g_world = init.g_world
    n_skipped = 0

    for i in range(N - 1):
        t_i, t_j = float(vo.timestamps[i]), float(vo.timestamps[i + 1])
        dt = t_j - t_i

        # 1. Pre-integrate IMU window (uses CURRENT bias estimate as linearization point)
        imu_win = slice_imu_between(imu, t_i, t_j)
        pre = preintegrate(imu_win, x.b_a, x.b_g)

        # 2. Predict next state (gravity-free preintegration → world-frame state)
        R_pred, v_pred, p_pred = predict_state(pre, x.R, x.v, x.p, g_world)
        x_pred = FilterState(R=_project_so3(R_pred), v=v_pred, p=p_pred,
                             b_a=x.b_a.copy(), b_g=x.b_g.copy())

        # 3. Propagate covariance: P_pred = F P F^T + Q
        F = _propagation_jacobian(x.R, pre, dt, g_world)
        Q = _process_noise(cfg, dt)
        P_pred = F @ P @ F.T + Q
        P_pred = 0.5 * (P_pred + P_pred.T)

        # 4. VO measurement update on the relative pose (in IMU body frame)
        dT_vo = _vo_relative_pose(vo, i, T_cam_imu=init.T_cam_imu)
        R_vo = dT_vo[:3, :3]
        t_vo = dT_vo[:3, 3]

        # Predicted relative pose in our frame
        dR_pred = x.R.T @ x_pred.R
        dt_pred = x.R.T @ (x_pred.p - x.p)

        # Innovation: rotational + translational
        r_rot = _so3_log(dR_pred @ R_vo.T)            # so(3)
        r_pos = dt_pred - t_vo                        # R^3
        y = np.concatenate([r_rot, r_pos])

        # H_j: 6×15. Only depends on x_{i+1} (since x_i is held fixed during this update).
        # ∂(R_i^T @ R_{i+1})/∂δθ_{i+1} = I (right-mult retraction propagates through)
        # ∂(R_i^T @ (p_{i+1} - p_i))/∂δp_{i+1} = R_i^T
        H = np.zeros((6, 15))
        H[0:3, 0:3] = np.eye(3)
        H[3:6, 6:9] = x.R.T

        R_meas = np.diag([cfg.sigma_R ** 2] * 3 + [cfg.sigma_t ** 2] * 3)
        S = H @ P_pred @ H.T + R_meas
        try:
            S_inv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            S_inv = np.linalg.pinv(S)

        # Mahalanobis gate — loose during warm-up (first 200 frames) to allow bias convergence
        gate = cfg.mahalanobis_gate * 100.0 if i < 200 else cfg.mahalanobis_gate
        maha = float(y @ S_inv @ y)
        if maha > gate:
            n_skipped += 1
            x_post = x_pred.copy()
            P_post = P_pred.copy()
        else:
            K = P_pred @ H.T @ S_inv
            dx = -K @ y          # error-state correction (innovation y was ŷ - z; sign flip)
            x_post = x_pred.copy()
            x_post.apply_error(dx)
            I_KH = np.eye(15) - K @ H
            P_post = I_KH @ P_pred @ I_KH.T + K @ R_meas @ K.T  # Joseph form
            P_post = 0.5 * (P_post + P_post.T)

        steps.append(FilterStep(
            t=t_j,
            state_pred=x_pred,
            state_post=x_post,
            P_pred=P_pred,
            P_post=P_post,
            F=F,
            pre=pre,
        ))

        x = x_post
        P = P_post

    if verbose:
        print(f"[RI-EKF] {N} keyframes, {n_skipped} VO updates skipped (Mahalanobis gate).")
    return steps


def states_to_tum(steps: List[FilterStep]) -> np.ndarray:
    """Convert filter-step list → (N,8) TUM array [t, tx,ty,tz, qx,qy,qz,qw]."""
    rows = []
    for s in steps:
        q = Rotation.from_matrix(s.state_post.R).as_quat()
        rows.append([s.t, *s.state_post.p, *q])
    return np.array(rows)
