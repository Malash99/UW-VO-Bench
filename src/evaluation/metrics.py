"""
Evaluation metrics for Visual Odometry benchmark.
Implements ATE, RPE, and Sim(3) Umeyama alignment.
"""

import numpy as np
from scipy.spatial.transform import Rotation


def umeyama_alignment(pred_positions: np.ndarray, gt_positions: np.ndarray):
    """
    Sim(3) Umeyama alignment: find s, R, t that minimize
        ||gt - (s * R @ pred + t)||^2

    Args:
        pred_positions: (N, 3) predicted positions
        gt_positions: (N, 3) ground truth positions

    Returns:
        s: scale factor
        R: (3, 3) rotation matrix
        t: (3,) translation vector
        aligned: (N, 3) aligned predicted positions
    """
    assert pred_positions.shape == gt_positions.shape
    n = pred_positions.shape[0]

    # Centroids
    mu_pred = pred_positions.mean(axis=0)
    mu_gt = gt_positions.mean(axis=0)

    # Centered
    pred_c = pred_positions - mu_pred
    gt_c = gt_positions - mu_gt

    # Covariance
    H = pred_c.T @ gt_c / n

    # SVD
    U, S, Vt = np.linalg.svd(H)

    # Ensure proper rotation (det = +1)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T

    # Scale
    var_pred = np.sum(pred_c ** 2) / n
    s = np.trace(np.diag(S) @ D) / var_pred if var_pred > 1e-10 else 1.0

    # Translation
    t = mu_gt - s * R @ mu_pred

    # Apply alignment
    aligned = s * (pred_positions @ R.T) + t

    return s, R, t, aligned


def umeyama_alignment_se3(pred_positions: np.ndarray, gt_positions: np.ndarray):
    """
    SE(3) Umeyama alignment: find R, t (no scale) that minimize
        ||gt - (R @ pred + t)||^2

    Use this when scale is meaningful (e.g. after pressure-anchored scale recovery)
    so the metric does not absorb scale errors. Returns the same shape as
    umeyama_alignment() with s=1.0 hardcoded.
    """
    assert pred_positions.shape == gt_positions.shape
    n = pred_positions.shape[0]

    mu_pred = pred_positions.mean(axis=0)
    mu_gt = gt_positions.mean(axis=0)

    pred_c = pred_positions - mu_pred
    gt_c = gt_positions - mu_gt

    H = pred_c.T @ gt_c / n
    U, S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T

    t = mu_gt - R @ mu_pred
    aligned = pred_positions @ R.T + t

    return 1.0, R, t, aligned


def trajectory_length(positions: np.ndarray) -> float:
    """Compute total arc length of a trajectory (N, 3)."""
    return float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())


def compute_ate(pred_positions: np.ndarray, gt_positions: np.ndarray,
                align: bool = True, scale_align: bool = True):
    """
    Compute Absolute Trajectory Error (ATE).

    Args:
        pred_positions: (N, 3) predicted positions
        gt_positions: (N, 3) ground truth positions
        align: if True, apply Umeyama alignment first
        scale_align: if True (default), use Sim(3) (scale, R, t). If False, use SE(3)
            (R, t only, scale fixed at 1.0). Pass False after metric-scale recovery
            so the metric does not absorb residual scale errors.

    Returns:
        dict with rmse, mean, median, std, scale, relative_ate_pct, trajectory_length_m,
             aligned_positions
    """
    if align:
        if scale_align:
            s, R, t, aligned = umeyama_alignment(pred_positions, gt_positions)
        else:
            s, R, t, aligned = umeyama_alignment_se3(pred_positions, gt_positions)
    else:
        s = 1.0
        aligned = pred_positions

    errors = np.linalg.norm(aligned - gt_positions, axis=1)

    traj_len = trajectory_length(gt_positions)
    rmse = float(np.sqrt(np.mean(errors ** 2)))

    return {
        "rmse": rmse,
        "mean": float(np.mean(errors)),
        "median": float(np.median(errors)),
        "std": float(np.std(errors)),
        "max": float(np.max(errors)),
        "scale": float(s),
        "trajectory_length_m": traj_len,
        "relative_ate_pct": float(rmse / traj_len * 100) if traj_len > 0 else None,
        "aligned_positions": aligned,
    }


def compute_rpe(pred_poses: list, gt_poses: list, delta: int = 1):
    """
    Compute Relative Pose Error (RPE).

    Args:
        pred_poses: list of (4,4) predicted poses
        gt_poses: list of (4,4) ground truth poses
        delta: frame interval for relative pose computation

    Returns:
        dict with trans_rmse, trans_mean, rot_rmse, rot_mean (degrees)
    """
    trans_errors = []
    rot_errors = []

    for i in range(len(pred_poses) - delta):
        # GT relative pose
        gt_rel = np.linalg.inv(gt_poses[i]) @ gt_poses[i + delta]
        # Predicted relative pose
        pred_rel = np.linalg.inv(pred_poses[i]) @ pred_poses[i + delta]
        # Error
        err = np.linalg.inv(gt_rel) @ pred_rel

        # Translation error
        trans_errors.append(np.linalg.norm(err[:3, 3]))

        # Rotation error (angle of rotation matrix)
        cos_angle = (np.trace(err[:3, :3]) - 1) / 2
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        rot_errors.append(np.degrees(np.arccos(cos_angle)))

    trans_errors = np.array(trans_errors)
    rot_errors = np.array(rot_errors)

    return {
        "trans_rmse": float(np.sqrt(np.mean(trans_errors ** 2))),
        "trans_mean": float(np.mean(trans_errors)),
        "rot_rmse": float(np.sqrt(np.mean(rot_errors ** 2))),
        "rot_mean": float(np.mean(rot_errors)),
    }


def poses_to_positions(poses: list) -> np.ndarray:
    """Extract (N, 3) position array from list of (4,4) pose matrices."""
    return np.array([p[:3, 3] for p in poses])
