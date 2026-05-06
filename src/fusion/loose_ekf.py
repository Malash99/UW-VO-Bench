"""
Loose-coupled EKF: fuses TartanVO relative poses with Alphasense IMU.

State vector (15-dim):
    p   [0:3]   position        (m)
    v   [3:6]   velocity        (m/s)
    q   [6:10]  orientation     quaternion (qx qy qz qw)
    ba  [10:13] accelerometer bias (m/s^2)
    bg  [13:16] gyroscope bias  (rad/s)

IMU propagation (200 Hz): integrates accel + gyro, updates p/v/q/bias with noise.
VO measurement update (20 Hz): uses TartanVO relative SE(3) pose as position+orientation measurement.

Calibration (Kalibr, air extrinsics):
    T_cam_imu:  transforms a point from IMU frame to camera frame
    timeshift:  t_cam = t_imu + timeshift  (0.00177 s)

Reference: Mourikis & Roumeliotis (2007), Joan Sola EKF tutorial.
"""

import numpy as np
from scipy.spatial.transform import Rotation


# ──────────────────────────────────────────────────────────────
# Quaternion helpers  (scalar-last convention: [qx qy qz qw])
# ──────────────────────────────────────────────────────────────

def quat_mult(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
    ])


def quat_norm(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q)
    return q / n if n > 1e-9 else q


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    return Rotation.from_quat(q).as_matrix()


def rot_to_quat(R: np.ndarray) -> np.ndarray:
    return Rotation.from_matrix(R).as_quat()


def skew(v: np.ndarray) -> np.ndarray:
    return np.array([
        [ 0,    -v[2],  v[1]],
        [ v[2],  0,    -v[0]],
        [-v[1],  v[0],  0   ],
    ])


# ──────────────────────────────────────────────────────────────
# EKF class
# ──────────────────────────────────────────────────────────────

class LooseCoupledEKF:
    """
    Loose-coupled EKF fusing IMU propagation with VO pose measurements.

    Parameters
    ----------
    accel_noise   : accelerometer noise density (m/s²/√Hz)
    gyro_noise    : gyroscope noise density (rad/s/√Hz)
    accel_rw      : accelerometer random walk (m/s³/√Hz)
    gyro_rw       : gyroscope random walk (rad/s²/√Hz)
    imu_rate      : IMU sampling rate (Hz)
    R_pos         : VO position measurement noise (m), scalar -> 3x3 diagonal
    R_rot         : VO rotation measurement noise (rad), scalar -> 3x3 diagonal
    gravity       : gravity vector in world frame (m/s²)
    T_cam_imu     : (4,4) transformation from IMU to camera frame (Kalibr convention)
    """

    def __init__(
        self,
        accel_noise: float = 1.86e-2,
        gyro_noise:  float = 5.87e-4,
        accel_rw:    float = 4.33e-3,
        gyro_rw:     float = 2.866e-3,
        imu_rate:    float = 200.0,
        R_pos:       float = 0.05,
        R_rot:       float = 0.02,
        gravity:     np.ndarray = None,
        T_cam_imu:   np.ndarray = None,
    ):
        dt = 1.0 / imu_rate
        self.dt_imu = dt

        # Convert continuous noise densities to discrete covariances
        self._q_accel = (accel_noise ** 2) * dt      # position/velocity noise
        self._q_gyro  = (gyro_noise  ** 2) * dt      # orientation noise
        self._q_ba    = (accel_rw    ** 2) * dt      # bias random walk
        self._q_bg    = (gyro_rw     ** 2) * dt

        # Measurement noise
        self._R_pos = R_pos ** 2
        self._R_rot = R_rot ** 2

        self.gravity = gravity if gravity is not None else np.array([0, 0, 9.81])

        # Camera-IMU extrinsics: T_cam_imu  (IMU -> camera)
        if T_cam_imu is not None:
            self.R_ci = T_cam_imu[:3, :3]
            self.t_ci = T_cam_imu[:3,  3]
        else:
            self.R_ci = np.eye(3)
            self.t_ci = np.zeros(3)

        self.reset()

    def reset(self):
        self.x = np.zeros(16)          # state: p(3) v(3) q(4) ba(3) bg(3)
        self.x[9] = 1.0                # qw = 1 (identity quaternion)
        self.P = np.eye(15) * 0.01     # 15x15 covariance (orientation as 3-vec in error state)
        self._initialized = False

    def initialize(self, p0: np.ndarray, q0: np.ndarray, v0: np.ndarray = None,
                   ba0: np.ndarray = None, bg0: np.ndarray = None):
        self.x[:3]  = p0
        self.x[3:6] = v0 if v0 is not None else np.zeros(3)
        self.x[6:10] = quat_norm(q0)
        self.x[10:13] = ba0 if ba0 is not None else np.zeros(3)
        self.x[13:16] = bg0 if bg0 is not None else np.zeros(3)
        self.P = np.eye(15) * 0.01
        self._initialized = True

    @staticmethod
    def static_bias_estimate(accel_static: np.ndarray, gyro_static: np.ndarray,
                             gravity_world: np.ndarray = None,
                             R_world_imu: np.ndarray = None):
        """Estimate accel/gyro biases from a stationary IMU window.

        Args:
            accel_static: (M, 3) accel samples in IMU frame (m/s^2)
            gyro_static: (M, 3) gyro samples in IMU frame (rad/s)
            gravity_world: world-frame gravity (default [0, 0, 9.81])
            R_world_imu: (3, 3) world<-IMU rotation; if None, assume IMU is
                gravity-aligned at rest (identity).

        Returns: (ba, bg) each (3,)
        """
        if gravity_world is None:
            gravity_world = np.array([0., 0., 9.81])
        if R_world_imu is None:
            R_world_imu = np.eye(3)
        # When stationary, accel reads -gravity (in IMU frame, with bias):
        #   accel_meas = R_imu_world @ (-gravity_world) + ba
        # so ba = mean(accel_meas) + R_imu_world @ gravity_world
        ba = accel_static.mean(axis=0) + R_world_imu.T @ gravity_world
        # Gyro bias: just mean (no rotation needed)
        bg = gyro_static.mean(axis=0)
        return ba, bg

    # ── IMU propagation ──────────────────────────────────────

    def propagate(self, accel_meas: np.ndarray, gyro_meas: np.ndarray, dt: float = None):
        if not self._initialized:
            return

        if dt is None:
            dt = self.dt_imu

        p  = self.x[:3].copy()
        v  = self.x[3:6].copy()
        q  = self.x[6:10].copy()
        ba = self.x[10:13].copy()
        bg = self.x[13:16].copy()

        R = quat_to_rot(q)

        # Correct measurements
        a_c = accel_meas - ba
        w_c = gyro_meas  - bg

        # Position & velocity
        a_world = R @ a_c - self.gravity
        p_new = p + v * dt + 0.5 * a_world * dt**2
        v_new = v + a_world * dt

        # Orientation (first-order integration)
        angle = np.linalg.norm(w_c) * dt
        if angle > 1e-9:
            axis  = w_c / np.linalg.norm(w_c)
            dq    = np.append(np.sin(angle/2) * axis, np.cos(angle/2))  # [x,y,z,w]
        else:
            dq = np.array([0, 0, 0, 1.0])
        q_new = quat_norm(quat_mult(q, dq))

        # Update state
        self.x[:3]   = p_new
        self.x[3:6]  = v_new
        self.x[6:10] = q_new
        # biases unchanged (random walk)

        # ── Covariance propagation (linearised) ───────────
        # Error-state Jacobian F (15x15): skip full derivation, use simplified block form
        R_new = quat_to_rot(q_new)

        F = np.eye(15)
        F[0:3, 3:6]   = np.eye(3) * dt
        F[0:3, 6:9]   = -0.5 * R @ skew(a_c) * dt**2
        F[0:3, 9:12]  = -0.5 * R * dt**2
        F[3:6, 6:9]   = -R @ skew(a_c) * dt
        F[3:6, 9:12]  = -R * dt
        F[6:9, 6:9]   = np.eye(3) - skew(w_c) * dt
        F[6:9, 12:15] = -np.eye(3) * dt

        # Process noise Q
        Q = np.zeros((15, 15))
        Q[0:3,  0:3]   = np.eye(3) * self._q_accel * dt**2
        Q[3:6,  3:6]   = np.eye(3) * self._q_accel
        Q[6:9,  6:9]   = np.eye(3) * self._q_gyro
        Q[9:12, 9:12]  = np.eye(3) * self._q_ba
        Q[12:15,12:15] = np.eye(3) * self._q_bg

        self.P = F @ self.P @ F.T + Q

    # ── VO measurement update ────────────────────────────────

    def update_vo_absolute(self, p_vo: np.ndarray, q_vo: np.ndarray,
                           translation_only: bool = False):
        """
        Update with absolute position + orientation from VO.

        p_vo : (3,) position in world frame (from accumulated TartanVO poses)
        q_vo : (4,) quaternion [qx qy qz qw] in world frame
        translation_only : if True, skip the orientation update (for cases
            where VO rotation is more reliable than the EKF prior, or when
            R_rot is hard to tune — e.g. monocular UW VO has good rotation
            but the gyro/accel bias drift makes the IMU rotation prior weak).
        """
        if not self._initialized:
            return

        # ── Position update ──────────────────────────────────
        H_p = np.zeros((3, 15))
        H_p[:, 0:3] = np.eye(3)

        R_meas_p = np.eye(3) * self._R_pos
        S_p = H_p @ self.P @ H_p.T + R_meas_p
        K_p = self.P @ H_p.T @ np.linalg.inv(S_p)

        # Residual: VO position - EKF predicted position
        y_p = p_vo - self.x[:3]
        dx_p = K_p @ y_p
        self._apply_correction(dx_p)

        # Joseph form covariance update
        I_KH = np.eye(15) - K_p @ H_p
        self.P = I_KH @ self.P @ I_KH.T + K_p @ R_meas_p @ K_p.T

        if translation_only:
            # Hard-snap orientation to VO (treat VO rotation as truth)
            self.x[6:10] = quat_norm(q_vo)
            return

        # ── Orientation update ────────────────────────────────
        H_r = np.zeros((3, 15))
        H_r[:, 6:9] = np.eye(3)

        R_meas_r = np.eye(3) * self._R_rot
        S_r = H_r @ self.P @ H_r.T + R_meas_r
        K_r = self.P @ H_r.T @ np.linalg.inv(S_r)

        # Residual: rotation error as rotation vector
        q_ekf = self.x[6:10]
        R_err = quat_to_rot(q_vo) @ quat_to_rot(q_ekf).T
        angle_err = Rotation.from_matrix(R_err).as_rotvec()
        dx_r = K_r @ angle_err  # (15,) full state correction
        self._apply_correction(dx_r, orient_only=True)

        I_KH_r = np.eye(15) - K_r @ H_r
        self.P = I_KH_r @ self.P @ I_KH_r.T + K_r @ R_meas_r @ K_r.T

    def _apply_correction(self, dx: np.ndarray, orient_only: bool = False):
        if not orient_only:
            self.x[:3]   += dx[:3]
            self.x[3:6]  += dx[3:6]
            self.x[10:13] += dx[9:12]
            self.x[13:16] += dx[12:15]

        # Orientation correction via small-angle approximation
        dq_err = np.append(0.5 * dx[6:9], 1.0)
        self.x[6:10] = quat_norm(quat_mult(self.x[6:10], dq_err))

    @property
    def position(self) -> np.ndarray:
        return self.x[:3].copy()

    @property
    def quaternion(self) -> np.ndarray:
        return self.x[6:10].copy()

    @property
    def pose_7(self) -> np.ndarray:
        return np.concatenate([self.position, self.quaternion])
