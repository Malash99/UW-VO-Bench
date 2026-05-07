"""IMU pre-integration on SO(3) × R^3 × R^3 (Forster et al. 2017, RSS).

Given a sequence of IMU samples between two VO keyframes (i, j) and bias estimates
(b_a, b_g), produce ΔR_ij, Δv_ij, Δp_ij in a bias-corrected, gravity-free form.
These compress an arbitrary number of IMU samples into a single relative-motion
factor, which is what both the RI-EKF (engine A) and the GTSAM factor graph
(engine B) consume. Pre-integration is the load-bearing piece of any modern VIO.

We also propagate first-order Jacobians w.r.t. (b_a, b_g) so a small change in
bias estimate doesn't require re-integrating from scratch.

Convention: scipy quaternions [qx, qy, qz, qw]. Rotation matrices are from
scipy.spatial.transform.Rotation.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from scipy.spatial.transform import Rotation

from src.fusion.io import ImuStream


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def _so3_exp(omega: np.ndarray) -> np.ndarray:
    """Rodrigues' formula. Input axis-angle (3,), returns (3,3) rotation."""
    theta = float(np.linalg.norm(omega))
    if theta < 1e-9:
        return np.eye(3) + _skew(omega)
    K = _skew(omega / theta)
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)


def _so3_right_jacobian(omega: np.ndarray) -> np.ndarray:
    """Right Jacobian of SO(3): used for bias-Jacobian propagation."""
    theta = float(np.linalg.norm(omega))
    if theta < 1e-7:
        return np.eye(3) - 0.5 * _skew(omega)
    K = _skew(omega / theta)
    return (np.eye(3)
            - ((1 - np.cos(theta)) / theta) * K
            + ((theta - np.sin(theta)) / theta) * (K @ K))


@dataclass
class PreintegratedImu:
    """Bias-compensated relative motion between two VO keyframes.

    All quantities are in the body frame of keyframe i (i.e. gravity-free).
    To turn into a world-frame motion: see `predict_state`.
    """
    dt: float                         # total integration time (seconds)
    dR: np.ndarray                    # (3,3) ΔR_ij
    dv: np.ndarray                    # (3,)  Δv_ij  (body-i frame)
    dp: np.ndarray                    # (3,)  Δp_ij  (body-i frame)

    # First-order Jacobians w.r.t. linearization-point bias
    dR_dbg: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))
    dv_dba: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))
    dv_dbg: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))
    dp_dba: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))
    dp_dbg: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))

    # Bookkeeping
    n_samples: int = 0
    bias_accel_lin: np.ndarray = field(default_factory=lambda: np.zeros(3))
    bias_gyro_lin: np.ndarray = field(default_factory=lambda: np.zeros(3))


def preintegrate(
    imu_window: ImuStream,
    accel_bias: np.ndarray,
    gyro_bias: np.ndarray,
) -> PreintegratedImu:
    """Forster pre-integration over an IMU window between two VO keyframes.

    `imu_window` is the slice of IMU samples covering the keyframe interval
    (use `src.fusion.io.slice_imu_between`). Bias arguments are the linearization
    point — the returned Jacobians let the consumer correct for small bias changes
    without re-running this function.

    Edge cases:
      - Empty window (no IMU samples): returns identity pre-integration with dt=0.
      - Single sample: integrates trivially with dt = 0 (returns identity).
    """
    n = len(imu_window.timestamps)
    out = PreintegratedImu(
        dt=0.0, dR=np.eye(3), dv=np.zeros(3), dp=np.zeros(3),
        bias_accel_lin=accel_bias.copy(), bias_gyro_lin=gyro_bias.copy(),
    )
    if n < 2:
        return out

    dR = np.eye(3)
    dv = np.zeros(3)
    dp = np.zeros(3)

    dR_dbg = np.zeros((3, 3))
    dv_dba = np.zeros((3, 3))
    dv_dbg = np.zeros((3, 3))
    dp_dba = np.zeros((3, 3))
    dp_dbg = np.zeros((3, 3))

    total_dt = 0.0
    for k in range(n - 1):
        dt = float(imu_window.timestamps[k + 1] - imu_window.timestamps[k])
        if dt <= 0 or dt > 0.5:
            # skip pathological gaps (>0.5s) or non-monotone timestamps
            continue
        a = imu_window.accel[k] - accel_bias
        w = imu_window.gyro[k] - gyro_bias

        # Update Jacobians using the OLD dR (Forster eq. 39-40, RSS '17)
        a_skew = _skew(a)
        Jr = _so3_right_jacobian(w * dt)

        # Position Jacobians (cumulative)
        dp_dba = dp_dba + dv_dba * dt - 0.5 * dR * dt * dt
        dp_dbg = dp_dbg + dv_dbg * dt - 0.5 * (dR @ a_skew) @ dR_dbg * dt * dt
        # Velocity Jacobians
        dv_dba = dv_dba - dR * dt
        dv_dbg = dv_dbg - (dR @ a_skew) @ dR_dbg * dt
        # Rotation Jacobian w.r.t. gyro bias
        dR_dbg = dR.T @ dR_dbg - Jr * dt
        # NOTE: above is one of the standard formulations; small differences
        # exist between papers — we use the GTSAM convention.

        # Integrate state
        dp = dp + dv * dt + 0.5 * dR @ a * dt * dt
        dv = dv + dR @ a * dt
        dR = dR @ _so3_exp(w * dt)
        total_dt += dt

    out.dt = total_dt
    out.dR = dR
    out.dv = dv
    out.dp = dp
    out.dR_dbg = dR_dbg
    out.dv_dba = dv_dba
    out.dv_dbg = dv_dbg
    out.dp_dba = dp_dba
    out.dp_dbg = dp_dbg
    out.n_samples = n
    return out


def predict_state(
    pre: PreintegratedImu,
    R_wi: np.ndarray,    # rotation: world ← body at keyframe i
    v_wi: np.ndarray,    # velocity in world frame at keyframe i
    p_wi: np.ndarray,    # position in world at keyframe i
    g_world: np.ndarray, # gravity in world frame, e.g. [0,0,-9.81]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply pre-integration to predict (R_wj, v_wj, p_wj) from keyframe i state.

    This is the bridge from the body-frame, gravity-free pre-integration deltas
    to a world-frame absolute state at keyframe j.
    """
    dt = pre.dt
    R_wj = R_wi @ pre.dR
    v_wj = v_wi + g_world * dt + R_wi @ pre.dv
    p_wj = p_wi + v_wi * dt + 0.5 * g_world * dt * dt + R_wi @ pre.dp
    return R_wj, v_wj, p_wj
