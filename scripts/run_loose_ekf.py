"""
Loose-coupled EKF fusion: TartanVO + Alphasense IMU.

Reads TartanVO relative poses (exp_003b results), integrates them through
the EKF alongside 200Hz IMU data, and evaluates the resulting trajectory.

Usage:
    python scripts/run_loose_ekf.py
    python scripts/run_loose_ekf.py --seq mclab_1
    python scripts/run_loose_ekf.py --R_pos 0.1 --R_rot 0.05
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
from src.fusion.loose_ekf import LooseCoupledEKF
from src.evaluation.metrics import compute_ate, compute_rpe, poses_to_positions, umeyama_alignment
from src.utils.trajectory import quat_to_pose_matrix
from src.utils.paths import ntnu_data_root

DATA_ROOT = str(ntnu_data_root())
PRED_ROOT = "D:/Operation Younas/4 dinoVo/UW-VO-Bench/results/tartanvo_mclab_undistorted"
OUT_ROOT  = "D:/Operation Younas/4 dinoVo/UW-VO-Bench/results/fusion_ekf"

# Kalibr calibration — cam0
T_CAM_IMU = np.array([
    [ 0.00574589,  0.99998328, -0.00065504, -0.04828148],
    [ 0.00598717,  0.00062063,  0.99998188,  0.00945095],
    [ 0.99996557, -0.00574970, -0.00598350, -0.04817561],
    [ 0.0,         0.0,         0.0,         1.0       ],
])
IMU_TIMESHIFT = 0.0017656238   # t_cam = t_imu + shift


def load_pred_poses(seq: str) -> np.ndarray:
    return np.loadtxt(f"{PRED_ROOT}/{seq}/pred_poses.txt")


def load_image_timestamps(seq: str) -> np.ndarray:
    return np.loadtxt(f"{DATA_ROOT}/{seq}/timestamps.txt", usecols=0)


def load_gt_tum(seq: str) -> np.ndarray:
    return np.loadtxt(f"{DATA_ROOT}/{seq}/groundtruth.tum")


def load_imu(seq: str) -> np.ndarray:
    """(N, 7): timestamp ax ay az wx wy wz"""
    return np.loadtxt(f"{DATA_ROOT}/{seq}/imu_alphasense.csv",
                      delimiter=",", skiprows=1, usecols=range(7))


def interp1(ts_src, vals_src, ts_dst):
    f = interp1d(ts_src, vals_src, axis=0, kind="linear",
                 bounds_error=False, fill_value=np.nan)
    return f(ts_dst)


def gt_at_timestamps(gt: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """Interpolate GT to given timestamps. Returns (N,7): x y z qx qy qz qw"""
    gt_ts = gt[:, 0]
    result = np.full((len(ts), 7), np.nan)
    for col in range(7):
        result[:, col] = interp1(gt_ts, gt[:, col+1], ts)
    norms = np.linalg.norm(result[:, 3:], axis=1, keepdims=True)
    norms[norms < 1e-6] = 1.0
    result[:, 3:] /= norms
    return result


def relative_poses_from_absolute(poses_7: np.ndarray):
    """Convert absolute pose array (N,7) to list of (4,4) relative SE(3) transforms."""
    mats = [quat_to_pose_matrix(*row) for row in poses_7]
    rels = []
    for i in range(len(mats) - 1):
        T_rel = np.linalg.inv(mats[i]) @ mats[i+1]
        rels.append(T_rel)
    return rels, mats


def run_ekf(seq: str, R_pos: float, R_rot: float, out_dir: str,
            translation_only: bool = False, static_bias: bool = False,
            static_window_s: float = 1.0) -> dict:
    print(f"\n{'='*60}")
    print(f"Loose EKF: {seq}  R_pos={R_pos}  R_rot={R_rot}  "
          f"trans_only={translation_only}  static_bias={static_bias}")
    print(f"{'='*60}")

    pred   = load_pred_poses(seq)
    img_ts = load_image_timestamps(seq)
    gt     = load_gt_tum(seq)
    imu    = load_imu(seq)

    n = min(len(pred), len(img_ts))
    pred   = pred[:n]
    img_ts = img_ts[:n]

    # IMU timestamps corrected for timeshift
    imu_ts = imu[:, 0] + IMU_TIMESHIFT
    imu_ax, imu_ay, imu_az = imu[:, 1], imu[:, 2], imu[:, 3]
    imu_wx, imu_wy, imu_wz = imu[:, 4], imu[:, 5], imu[:, 6]

    print(f"  Frames: {n}  IMU samples: {len(imu)}")
    print(f"  Image time range: {img_ts[0]:.3f} - {img_ts[-1]:.3f}")
    print(f"  IMU   time range: {imu_ts[0]:.3f} - {imu_ts[-1]:.3f}")

    # Initialize EKF from first predicted pose
    ekf = LooseCoupledEKF(
        accel_noise=1.86e-2,
        gyro_noise=5.87e-4,
        accel_rw=4.33e-3,
        gyro_rw=2.866e-3,
        imu_rate=200.0,
        R_pos=R_pos,
        R_rot=R_rot,
        gravity=np.array([0.0, 0.0, 9.81]),
        T_cam_imu=T_CAM_IMU,
    )

    q0 = pred[0, 3:7]  # qx qy qz qw

    # Optional: estimate accel/gyro bias from a stationary window before t0
    ba0 = None; bg0 = None
    if static_bias:
        t0_img = img_ts[0]
        mask = (imu_ts >= t0_img - static_window_s) & (imu_ts < t0_img)
        if mask.sum() > 20:
            accel_static = np.column_stack([imu_ax[mask], imu_ay[mask], imu_az[mask]])
            gyro_static = np.column_stack([imu_wx[mask], imu_wy[mask], imu_wz[mask]])
            ba0, bg0 = LooseCoupledEKF.static_bias_estimate(
                accel_static, gyro_static,
                gravity_world=np.array([0., 0., 9.81]),
                R_world_imu=Rotation.from_quat(q0).as_matrix(),
            )
            print(f"  static bias init: ba={ba0}  bg={bg0}  (n={mask.sum()})")
        else:
            print(f"  static bias init: insufficient samples ({mask.sum()}) before t0; using zeros")
    ekf.initialize(p0=pred[0, :3], q0=q0, v0=np.zeros(3), ba0=ba0, bg0=bg0)

    ekf_poses_7 = [pred[0].copy()]

    # Interleave: between each VO frame pair, feed IMU samples, then VO update
    for frame_idx in range(n - 1):
        t0 = img_ts[frame_idx]
        t1 = img_ts[frame_idx + 1]

        # IMU samples in [t0, t1]
        imu_mask = (imu_ts > t0) & (imu_ts <= t1)
        imu_in_window = np.where(imu_mask)[0]

        if len(imu_in_window) > 0:
            t_prev = t0
            for k in imu_in_window:
                dt = imu_ts[k] - t_prev
                if dt <= 0 or dt > 0.1:
                    continue
                a = np.array([imu_ax[k], imu_ay[k], imu_az[k]])
                w = np.array([imu_wx[k], imu_wy[k], imu_wz[k]])
                ekf.propagate(a, w, dt)
                t_prev = imu_ts[k]
        else:
            dt = t1 - t0
            t_mid = 0.5 * (t0 + t1)
            a_mid = np.array([
                float(interp1(imu_ts, imu_ax, np.array([t_mid]))[0]),
                float(interp1(imu_ts, imu_ay, np.array([t_mid]))[0]),
                float(interp1(imu_ts, imu_az, np.array([t_mid]))[0]),
            ])
            w_mid = np.array([
                float(interp1(imu_ts, imu_wx, np.array([t_mid]))[0]),
                float(interp1(imu_ts, imu_wy, np.array([t_mid]))[0]),
                float(interp1(imu_ts, imu_wz, np.array([t_mid]))[0]),
            ])
            if np.isfinite(a_mid).all():
                ekf.propagate(a_mid, w_mid, dt)

        # VO update with absolute pose at frame i+1
        next_frame = frame_idx + 1
        p_vo = pred[next_frame, :3]
        q_vo = pred[next_frame, 3:7]   # qx qy qz qw
        ekf.update_vo_absolute(p_vo, q_vo, translation_only=translation_only)

        ekf_poses_7.append(ekf.pose_7)

    ekf_poses_7 = np.array(ekf_poses_7)
    print(f"  EKF trajectory: {len(ekf_poses_7)} poses")

    # ── Evaluate ────────────────────────────────────────────
    gt_at_img = gt_at_timestamps(gt, img_ts)
    valid = np.isfinite(gt_at_img).all(axis=1)

    def eval_traj(poses_7: np.ndarray, label: str):
        mats    = [quat_to_pose_matrix(*row) for row in poses_7]
        pred_pos = poses_to_positions(mats)
        gt_pos   = gt_at_img[valid, :3]
        pp       = pred_pos[valid]
        ate = compute_ate(pp, gt_pos, align=True)
        rpe = compute_rpe(
            [mats[i]                           for i in range(len(mats)) if valid[i]],
            [quat_to_pose_matrix(*gt_at_img[i]) for i in range(len(mats)) if valid[i]],
        )
        print(f"  [{label}] ATE RMSE={ate['rmse']:.3f}m  scale={ate['scale']:.3f}  "
              f"RPE_t={rpe['trans_rmse']:.4f}m  RPE_r={rpe['rot_rmse']:.3f}deg")
        return ate, rpe, pred_pos

    ate_base, rpe_base, pos_base  = eval_traj(pred,        "Baseline")
    ate_ekf,  rpe_ekf,  pos_ekf   = eval_traj(ekf_poses_7, "EKF     ")

    delta_ate = ate_base["rmse"] - ate_ekf["rmse"]
    print(f"  Delta ATE: {delta_ate:+.3f}m  ({'improved' if delta_ate > 0 else 'degraded'})")

    # ── Save ────────────────────────────────────────────────
    os.makedirs(out_dir, exist_ok=True)
    out_poses = f"{out_dir}/{seq}_pred_ekf.txt"
    np.savetxt(out_poses, ekf_poses_7)
    print(f"  Saved: {out_poses}")

    # ── Plot ─────────────────────────────────────────────────
    gt_pos_valid = gt_at_img[valid, :3]
    s_b, R_b, t_b, aligned_b = umeyama_alignment(pos_base[valid], gt_pos_valid)
    s_e, R_e, t_e, aligned_e = umeyama_alignment(pos_ekf[valid],  gt_pos_valid)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    t_rel = img_ts[valid] - img_ts[valid][0]

    axes[0].plot(gt_pos_valid[:,0], gt_pos_valid[:,1], "b-",  lw=1.5, label="GT")
    axes[0].plot(aligned_b[:,0],   aligned_b[:,1],    "r--", lw=1,   label="TartanVO")
    axes[0].plot(aligned_e[:,0],   aligned_e[:,1],    "g-",  lw=1,   label="EKF fused")
    axes[0].set_title("Top-down (XY)"); axes[0].set_xlabel("X (m)"); axes[0].set_ylabel("Y (m)")
    axes[0].legend(fontsize=8); axes[0].set_aspect("equal"); axes[0].grid(True, alpha=0.3)

    axes[1].plot(gt_pos_valid[:,0], gt_pos_valid[:,2], "b-",  lw=1.5, label="GT")
    axes[1].plot(aligned_b[:,0],   aligned_b[:,2],    "r--", lw=1,   label="TartanVO")
    axes[1].plot(aligned_e[:,0],   aligned_e[:,2],    "g-",  lw=1,   label="EKF fused")
    axes[1].set_title("Side view (XZ)"); axes[1].set_xlabel("X (m)"); axes[1].set_ylabel("Z (m)")
    axes[1].legend(fontsize=8); axes[1].set_aspect("equal"); axes[1].grid(True, alpha=0.3)

    axes[2].plot(t_rel, gt_pos_valid[:,2], "b-",  lw=1.5, label="GT Z")
    axes[2].plot(t_rel, aligned_b[:,2],   "r--", lw=1,   label="TartanVO Z")
    axes[2].plot(t_rel, aligned_e[:,2],   "g-",  lw=1,   label="EKF Z")
    axes[2].set_title("Z profile"); axes[2].set_xlabel("Time (s)"); axes[2].set_ylabel("Z (m)")
    axes[2].legend(fontsize=8); axes[2].grid(True, alpha=0.3)

    fig.suptitle(f"{seq} — Loose-coupled EKF (TartanVO + Alphasense IMU)\n"
                 f"ATE: {ate_base['rmse']:.3f}m -> {ate_ekf['rmse']:.3f}m  "
                 f"(delta={delta_ate:+.3f}m)", fontsize=12)
    plt.tight_layout()
    out_plot = f"{out_dir}/{seq}_trajectory_ekf.png"
    plt.savefig(out_plot, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot: {out_plot}")

    return {
        "seq": seq,
        "R_pos": R_pos,
        "R_rot": R_rot,
        "n_frames": int(n),
        "baseline": {
            "ate_rmse": float(ate_base["rmse"]),
            "ate_mean": float(ate_base["mean"]),
            "scale":    float(ate_base["scale"]),
            "rpe_trans_rmse": float(rpe_base["trans_rmse"]),
            "rpe_rot_rmse":   float(rpe_base["rot_rmse"]),
        },
        "ekf": {
            "ate_rmse": float(ate_ekf["rmse"]),
            "ate_mean": float(ate_ekf["mean"]),
            "scale":    float(ate_ekf["scale"]),
            "rpe_trans_rmse": float(rpe_ekf["trans_rmse"]),
            "rpe_rot_rmse":   float(rpe_ekf["rot_rmse"]),
        },
        "delta_ate_rmse": float(delta_ate),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq",   choices=["mclab_1", "mclab_2", "all"], default="all")
    parser.add_argument("--R_pos", type=float, default=0.05,
                        help="VO position measurement noise std (m)")
    parser.add_argument("--R_rot", type=float, default=0.02,
                        help="VO rotation measurement noise std (rad)")
    parser.add_argument("--no-rotation-update", action="store_true",
                        help="exp_034 fix: skip orientation update (VO rotation hard-snap), "
                             "test the hypothesis that monocular VO rotation is more reliable "
                             "than EKF prior on this dataset")
    parser.add_argument("--static-bias-init", action="store_true",
                        help="exp_034 fix: estimate accel/gyro bias from 1s of stationary "
                             "IMU samples before first frame")
    parser.add_argument("--out-dir", default=OUT_ROOT)
    args = parser.parse_args()

    seqs = ["mclab_1", "mclab_2"] if args.seq == "all" else [args.seq]
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    all_results = []
    for seq in seqs:
        all_results.append(run_ekf(seq, args.R_pos, args.R_rot, out_dir,
                                   translation_only=args.no_rotation_update,
                                   static_bias=args.static_bias_init))

    print(f"\n{'='*60}")
    print("Summary — Loose EKF")
    print(f"{'='*60}")
    print(f"{'Seq':10s} {'ATE base':>10s} {'ATE EKF':>10s} {'Delta':>10s} {'Scale EKF':>10s}")
    for r in all_results:
        print(f"{r['seq']:10s} {r['baseline']['ate_rmse']:10.3f} "
              f"{r['ekf']['ate_rmse']:10.3f} "
              f"{r['delta_ate_rmse']:+10.3f} "
              f"{r['ekf']['scale']:10.3f}")

    report_path = f"{out_dir}/results.json"
    with open(report_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults: {report_path}")


if __name__ == "__main__":
    main()
