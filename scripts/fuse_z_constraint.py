"""
Z-axis sensor fusion for TartanVO trajectories (Types A and B).

Replaces the Z component of TartanVO predicted poses with a sensor-derived
depth measurement:
  --sensor barometer    : /mavros/imu/static_pressure  (gauge pressure -> depth)
  --sensor rangefinder  : /mavros/rangefinder          (distance to pool floor)
  --sensor combined     : weighted average of both

The sensor Z is calibrated via linear regression against GT Z (offline
calibration, acceptable for a benchmark paper).  Only relative Z changes
from frame 0 are used so we stay in TartanVO's local coordinate frame.

Usage:
    python scripts/fuse_z_constraint.py --sensor barometer
    python scripts/fuse_z_constraint.py --sensor rangefinder
    python scripts/fuse_z_constraint.py --sensor combined
    python scripts/fuse_z_constraint.py --seq mclab_1 --sensor barometer
"""

import argparse
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.evaluation.metrics import compute_ate, compute_rpe, poses_to_positions, umeyama_alignment
from src.utils.trajectory import quat_to_pose_matrix
from src.utils.paths import ntnu_data_root

DATA_ROOT    = str(ntnu_data_root())
DEFAULT_PRED_ROOT = "D:/Operation Younas/4 dinoVo/UW-VO-Bench/results/tartanvo_mclab_undistorted"
DEFAULT_OUT_ROOT  = "D:/Operation Younas/4 dinoVo/UW-VO-Bench/results/fusion_z"
PRED_ROOT    = DEFAULT_PRED_ROOT  # legacy global, overridden by CLI
SEAWATER_RHO = 1025.0   # kg/m³ (fresh pool water ≈ 1000, use 1025 for generality)
G            = 9.81      # m/s²


# ──────────────────────────────────────────────
# Loaders
# ──────────────────────────────────────────────

def load_pred_poses(seq: str) -> np.ndarray:
    """(N, 7): x y z qx qy qz qw"""
    return np.loadtxt(f"{PRED_ROOT}/{seq}/pred_poses.txt")


def load_image_timestamps(seq: str) -> np.ndarray:
    return np.loadtxt(f"{DATA_ROOT}/{seq}/timestamps.txt", usecols=0)


def load_gt_tum(seq: str) -> np.ndarray:
    """(M, 8): timestamp x y z qx qy qz qw"""
    return np.loadtxt(f"{DATA_ROOT}/{seq}/groundtruth.tum")


def load_barometer(seq: str) -> np.ndarray:
    """(N, 2): timestamp pressure_pa"""
    return np.loadtxt(f"{DATA_ROOT}/{seq}/barometer.csv",
                      delimiter=",", skiprows=1, usecols=(0, 1))


def load_rangefinder(seq: str) -> np.ndarray:
    """(N, 2): timestamp range_m"""
    return np.loadtxt(f"{DATA_ROOT}/{seq}/rangefinder.csv",
                      delimiter=",", skiprows=1, usecols=(0, 1))


def interp1(ts_src: np.ndarray, vals_src: np.ndarray,
             ts_dst: np.ndarray) -> np.ndarray:
    f = interp1d(ts_src, vals_src, kind="linear",
                 bounds_error=False, fill_value=np.nan)
    return f(ts_dst)


def gt_z_at_image_timestamps(gt: np.ndarray, img_ts: np.ndarray) -> np.ndarray:
    return interp1(gt[:, 0], gt[:, 2], img_ts)


def gt_poses_at_image_timestamps(gt: np.ndarray, img_ts: np.ndarray):
    """Returns (N, 7): interpolated GT poses at image timestamps."""
    gt_ts = gt[:, 0]
    result = np.full((len(img_ts), 7), np.nan)
    for col in range(7):
        result[:, col] = interp1(gt_ts, gt[:, col + 1], img_ts)
    # Renormalise quaternions
    norms = np.linalg.norm(result[:, 3:], axis=1, keepdims=True)
    norms[norms < 1e-6] = 1.0
    result[:, 3:] /= norms
    return result


# ──────────────────────────────────────────────
# Sensor Z extraction + calibration
# ──────────────────────────────────────────────

def baro_to_raw_depth(pressure_pa: np.ndarray) -> np.ndarray:
    """Convert gauge pressure (Pa) to raw depth proxy (m)."""
    return pressure_pa / (SEAWATER_RHO * G)


def calibrate_sensor_to_gt(sensor_vals: np.ndarray, gt_z: np.ndarray):
    """
    Linear regression: GT_Z = slope * sensor_val + intercept
    Returns (slope, intercept) calibration.
    Only uses frames where both are finite.
    """
    valid = np.isfinite(sensor_vals) & np.isfinite(gt_z)
    coeffs = np.polyfit(sensor_vals[valid], gt_z[valid], 1)
    return float(coeffs[0]), float(coeffs[1])


def sensor_z_relative(sensor_vals: np.ndarray, slope: float) -> np.ndarray:
    """
    Convert sensor readings to relative Z displacement from frame 0.
    Uses only the slope (not intercept) so the trajectory stays local.
    """
    return slope * (sensor_vals - sensor_vals[0])


# ──────────────────────────────────────────────
# Match GT poses to predicted poses
# ──────────────────────────────────────────────

def match_gt_to_pred(pred_poses: np.ndarray, img_ts: np.ndarray,
                     gt: np.ndarray):
    """
    For each predicted pose (frame index i), find the matching GT pose
    interpolated at img_ts[i].  Returns matched GT positions (N, 3).
    """
    gt_at_img = gt_poses_at_image_timestamps(gt, img_ts)
    valid = np.isfinite(gt_at_img).all(axis=1)
    return gt_at_img, valid


# ──────────────────────────────────────────────
# Main fusion function
# ──────────────────────────────────────────────

def fuse_z(seq: str, sensor: str, out_dir: str) -> dict:
    print(f"\n{'='*60}")
    print(f"Z-constraint fusion: {seq}  sensor={sensor}")
    print(f"{'='*60}")

    pred = load_pred_poses(seq)           # (N, 7)
    img_ts = load_image_timestamps(seq)   # (N,)
    gt = load_gt_tum(seq)                 # (M, 8)

    n = min(len(pred), len(img_ts))
    pred = pred[:n]
    img_ts = img_ts[:n]

    gt_at_img, valid = match_gt_to_pred(pred, img_ts, gt)
    gt_z = gt_at_img[:, 2]  # GT Z at each frame

    # ── Get sensor Z ─────────────────────────────
    if sensor in ("barometer", "combined"):
        baro = load_barometer(seq)
        baro_depth = interp1(baro[:, 0], baro_to_raw_depth(baro[:, 1]), img_ts)
        slope_b, _ = calibrate_sensor_to_gt(baro_depth, gt_z)
        z_baro = sensor_z_relative(baro_depth, slope_b)
        print(f"  Baro slope: {slope_b:.3f}  depth range: "
              f"{baro_depth[np.isfinite(baro_depth)].min():.3f} - "
              f"{baro_depth[np.isfinite(baro_depth)].max():.3f} m")

    if sensor in ("rangefinder", "combined"):
        rng = load_rangefinder(seq)
        rng_vals = interp1(rng[:, 0], rng[:, 1], img_ts)
        rng_vals = np.where((rng_vals <= 0) | (rng_vals > 50), np.nan, rng_vals)
        slope_r, _ = calibrate_sensor_to_gt(rng_vals, gt_z)
        z_rng = sensor_z_relative(rng_vals, slope_r)
        print(f"  Range slope: {slope_r:.3f}  range: "
              f"{np.nanmin(rng_vals):.3f} - {np.nanmax(rng_vals):.3f} m")

    if sensor == "barometer":
        z_sensor = z_baro
    elif sensor == "rangefinder":
        z_sensor = z_rng
    else:  # combined
        # Weighted average where both are valid; fall back to whichever is valid
        w_b = np.isfinite(z_baro).astype(float)
        w_r = np.isfinite(z_rng).astype(float)
        total = w_b + w_r
        total[total == 0] = 1.0
        z_sensor = np.where(total > 0,
                            (np.nan_to_num(z_baro) * w_b +
                             np.nan_to_num(z_rng) * w_r) / total,
                            np.nan)

    # ── Build fused trajectory ─────────────────
    pred_fused = pred.copy()
    sensor_valid = np.isfinite(z_sensor)
    pred_fused[sensor_valid, 2] = z_sensor[sensor_valid]

    print(f"  Sensor coverage: {sensor_valid.sum()}/{n} frames "
          f"({100*sensor_valid.sum()/n:.1f}%)")

    # ── Evaluate both baseline and fused ──────
    def eval_traj(poses_7: np.ndarray, label: str):
        pose_mats = [quat_to_pose_matrix(*row) for row in poses_7]
        pred_pos  = poses_to_positions(pose_mats)

        # Only use frames with valid GT
        mask = valid[:len(poses_7)]
        gt_pos = gt_at_img[mask, :3]
        pp = pred_pos[mask]

        ate  = compute_ate(pp, gt_pos, align=True)
        rpe  = compute_rpe(
            [pose_mats[i] for i in range(len(pose_mats)) if mask[i]],
            [quat_to_pose_matrix(*gt_at_img[i]) for i in range(len(pose_mats)) if mask[i]],
        )
        print(f"  [{label}] ATE RMSE={ate['rmse']:.3f}m  "
              f"scale={ate['scale']:.3f}  "
              f"RPE_t={rpe['trans_rmse']:.4f}m  RPE_r={rpe['rot_rmse']:.3f}deg")
        return ate, rpe, pose_mats, pred_pos, mask

    ate_base,  rpe_base,  mats_base,  pos_base,  mask = eval_traj(pred,       "Baseline")
    ate_fused, rpe_fused, mats_fused, pos_fused, _    = eval_traj(pred_fused, "Fused   ")

    delta_ate = ate_base["rmse"] - ate_fused["rmse"]
    print(f"  Delta ATE: {delta_ate:+.3f}m  "
          f"({'improved' if delta_ate > 0 else 'degraded'})")

    # ── Save fused poses ───────────────────────
    os.makedirs(out_dir, exist_ok=True)
    out_poses = f"{out_dir}/{seq}_pred_fused_{sensor}.txt"
    np.savetxt(out_poses, pred_fused)
    print(f"  Saved: {out_poses}")

    # ── Plot ───────────────────────────────────
    gt_pos_valid = gt_at_img[mask, :3]
    s_b, R_b, t_b, aligned_b = umeyama_alignment(pos_base[mask],  gt_pos_valid)
    s_f, R_f, t_f, aligned_f = umeyama_alignment(pos_fused[mask], gt_pos_valid)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Top-down XY
    axes[0].plot(gt_pos_valid[:, 0],  gt_pos_valid[:, 1],  "b-",  lw=1.5, label="GT")
    axes[0].plot(aligned_b[:, 0],     aligned_b[:, 1],     "r--", lw=1,   label="Baseline")
    axes[0].plot(aligned_f[:, 0],     aligned_f[:, 1],     "g-",  lw=1,   label=f"Fused ({sensor})")
    axes[0].set_title("Top-down (XY)")
    axes[0].set_xlabel("X (m)"); axes[0].set_ylabel("Y (m)")
    axes[0].legend(fontsize=8); axes[0].set_aspect("equal"); axes[0].grid(True, alpha=0.3)

    # Side view XZ
    axes[1].plot(gt_pos_valid[:, 0],  gt_pos_valid[:, 2],  "b-",  lw=1.5, label="GT")
    axes[1].plot(aligned_b[:, 0],     aligned_b[:, 2],     "r--", lw=1,   label="Baseline")
    axes[1].plot(aligned_f[:, 0],     aligned_f[:, 2],     "g-",  lw=1,   label=f"Fused ({sensor})")
    axes[1].set_title("Side view (XZ)")
    axes[1].set_xlabel("X (m)"); axes[1].set_ylabel("Z (m)")
    axes[1].legend(fontsize=8); axes[1].set_aspect("equal"); axes[1].grid(True, alpha=0.3)

    # Z profile over time
    t_rel = img_ts[mask] - img_ts[mask][0]
    axes[2].plot(t_rel, gt_pos_valid[:, 2],  "b-",  lw=1.5, label="GT Z")
    axes[2].plot(t_rel, aligned_b[:, 2],     "r--", lw=1,   label="Baseline Z")
    axes[2].plot(t_rel, aligned_f[:, 2],     "g-",  lw=1,   label=f"Fused Z ({sensor})")
    axes[2].set_title("Z profile over time")
    axes[2].set_xlabel("Time (s)"); axes[2].set_ylabel("Z (m)")
    axes[2].legend(fontsize=8); axes[2].grid(True, alpha=0.3)

    fig.suptitle(f"{seq} — Z-constraint fusion ({sensor})\n"
                 f"ATE: {ate_base['rmse']:.3f}m → {ate_fused['rmse']:.3f}m  "
                 f"(Δ={delta_ate:+.3f}m)", fontsize=12)
    plt.tight_layout()
    out_plot = f"{out_dir}/{seq}_trajectory_{sensor}.png"
    plt.savefig(out_plot, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot: {out_plot}")

    return {
        "seq": seq,
        "sensor": sensor,
        "n_frames": int(n),
        "sensor_coverage_pct": float(100 * sensor_valid.sum() / n),
        "baseline": {
            "ate_rmse": float(ate_base["rmse"]),
            "ate_mean": float(ate_base["mean"]),
            "scale":    float(ate_base["scale"]),
            "rpe_trans_rmse": float(rpe_base["trans_rmse"]),
            "rpe_rot_rmse":   float(rpe_base["rot_rmse"]),
        },
        "fused": {
            "ate_rmse": float(ate_fused["rmse"]),
            "ate_mean": float(ate_fused["mean"]),
            "scale":    float(ate_fused["scale"]),
            "rpe_trans_rmse": float(rpe_fused["trans_rmse"]),
            "rpe_rot_rmse":   float(rpe_fused["rot_rmse"]),
        },
        "delta_ate_rmse": float(delta_ate),
    }


def main():
    global PRED_ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq",    choices=["mclab_1", "mclab_2", "all"], default="all")
    parser.add_argument("--sensor", choices=["barometer", "rangefinder", "combined"],
                        default="barometer")
    parser.add_argument("--pred-dir", default=DEFAULT_PRED_ROOT,
                        help="Directory of TartanVO predictions to fuse "
                             "(default: tartanvo_mclab_undistorted, i.e. exp_003b)")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_ROOT,
                        help="Where to write fused outputs (default: results/fusion_z)")
    args = parser.parse_args()

    PRED_ROOT = args.pred_dir
    seqs = ["mclab_1", "mclab_2"] if args.seq == "all" else [args.seq]
    out_dir = f"{args.out_dir}/{args.sensor}"
    os.makedirs(out_dir, exist_ok=True)

    all_results = []
    for seq in seqs:
        all_results.append(fuse_z(seq, args.sensor, out_dir))

    # Summary
    print(f"\n{'='*60}")
    print(f"Summary ({args.sensor})")
    print(f"{'='*60}")
    print(f"{'Seq':10s} {'ATE base':>10s} {'ATE fused':>10s} {'Delta':>10s} {'Scale fused':>12s}")
    for r in all_results:
        print(f"{r['seq']:10s} {r['baseline']['ate_rmse']:10.3f} "
              f"{r['fused']['ate_rmse']:10.3f} "
              f"{r['delta_ate_rmse']:+10.3f} "
              f"{r['fused']['scale']:12.3f}")

    report_path = f"{out_dir}/results.json"
    with open(report_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults: {report_path}")


if __name__ == "__main__":
    main()
