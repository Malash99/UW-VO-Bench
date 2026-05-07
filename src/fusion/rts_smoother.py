"""Rauch-Tung-Striebel backward smoother on top of the RI-EKF forward pass.

For our chain-structured graph (sequential VO keyframes, no loop closures),
the RTS smoother computes posterior estimates equivalent to a full factor-graph
batch optimization (e.g. GTSAM ImuFactor + BetweenFactor chain). This sidesteps
GTSAM's lack of Python 3.13 wheels while giving us the same offline/batch
output for the paper's "online vs offline fusion" comparison.

Reference: Rauch, Tung, Striebel (1965); for the IMU+VO error-state EKF
formulation we use, see Sola "Quaternion kinematics for the error-state KF".
"""

from __future__ import annotations
from typing import List
import numpy as np

from src.fusion.riekf import FilterStep, FilterState, _project_so3
from src.fusion.imu_preintegration import _so3_exp


def _smoother_correction(
    state_post_k: FilterState,
    state_smooth_kp1: FilterState,
    state_pred_kp1: FilterState,
) -> np.ndarray:
    """Compute the 15-vector difference (smooth - pred) at k+1, expressed in
    the right-multiplicative tangent space about state_pred_kp1.
    """
    # Rotation: log(R_pred^T @ R_smooth)
    R_err = state_pred_kp1.R.T @ state_smooth_kp1.R
    from scipy.spatial.transform import Rotation
    delta_theta = Rotation.from_matrix(R_err).as_rotvec()
    delta_v = state_smooth_kp1.v - state_pred_kp1.v
    delta_p = state_smooth_kp1.p - state_pred_kp1.p
    delta_ba = state_smooth_kp1.b_a - state_pred_kp1.b_a
    delta_bg = state_smooth_kp1.b_g - state_pred_kp1.b_g
    return np.concatenate([delta_theta, delta_v, delta_p, delta_ba, delta_bg])


def smooth(steps: List[FilterStep]) -> List[FilterStep]:
    """Backward RTS pass. Returns a NEW list of FilterStep with smoothed
    posteriors filled in (state_post / P_post fields are overwritten with
    smoothed values; state_pred / P_pred / F / pre are left as-is for ref).
    """
    n = len(steps)
    if n < 2:
        return [steps[0]]

    out = [None] * n
    out[-1] = FilterStep(
        t=steps[-1].t,
        state_pred=steps[-1].state_pred.copy(),
        state_post=steps[-1].state_post.copy(),
        P_pred=steps[-1].P_pred.copy(),
        P_post=steps[-1].P_post.copy(),
        F=steps[-1].F.copy(),
        pre=steps[-1].pre,
    )

    for k in range(n - 2, -1, -1):
        # Forward posterior at k, predicted at k+1, smoothed at k+1
        Pk_post = steps[k].P_post
        Pkp1_pred = steps[k + 1].P_pred
        F = steps[k + 1].F  # propagation Jacobian k → k+1

        try:
            P_inv = np.linalg.inv(Pkp1_pred)
        except np.linalg.LinAlgError:
            P_inv = np.linalg.pinv(Pkp1_pred)
        # Smoother gain
        C = Pk_post @ F.T @ P_inv

        # Difference between smoothed and predicted at k+1, on tangent space
        diff = _smoother_correction(
            steps[k].state_post, out[k + 1].state_post, steps[k + 1].state_pred
        )

        # Apply correction to forward posterior at k
        smoothed = steps[k].state_post.copy()
        dx = C @ diff
        smoothed.apply_error(dx)
        smoothed.R = _project_so3(smoothed.R)

        # Smoothed covariance
        P_smooth = Pk_post + C @ (out[k + 1].P_post - Pkp1_pred) @ C.T
        P_smooth = 0.5 * (P_smooth + P_smooth.T)

        out[k] = FilterStep(
            t=steps[k].t,
            state_pred=steps[k].state_pred.copy(),
            state_post=smoothed,
            P_pred=steps[k].P_pred.copy(),
            P_post=P_smooth,
            F=steps[k].F.copy(),
            pre=steps[k].pre,
        )

    return out
