"""
Pressure-anchored scale recovery for monocular VO (Stage 3 — exp_030/031/032).

Method: replace the predicted Z component with the calibrated barometer Z.
This anchors the trajectory's vertical dimension to a metric ground-truth
sensor; Sim(3) alignment then propagates that anchor to recover XY scale.

Why not joint-LS scale recovery? Because in shallow pool data (Z extent ~0.7m
vs horizontal extent 10–20m), the predicted Z column is dominated by rotational
drift, not vertical motion. A least-squares fit on Z alone collapses to noise.
Z-replacement side-steps this by injecting metric Z directly, leaving Sim(3)
to handle the rotational alignment.

Critical evaluation choice: use BOTH Sim(3) ATE (existing benchmark) and SE(3)
ATE (no scale absorbed). The SE(3) value is the true metric error.

Usage:
    python scripts/fuse_pressure_scale.py \
        --pred-dir results/tartanvo_mclab_undistorted \
        --out-dir  results/scale_pressure/tartanvo \
        --label    exp_030_tartanvo

    python scripts/fuse_pressure_scale.py \
        --pred-dir results/droid_slam_mclab_semiuir \
        --out-dir  results/scale_pressure/droid_semiuir \
        --label    exp_031_droid

    python scripts/fuse_pressure_scale.py \
        --pred-dir results/dpvo_mclab_clahe_sharpen \
        --out-dir  results/scale_pressure/dpvo_clahesharp \
        --label    exp_032_dpvo
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.evaluation.metrics import compute_ate, trajectory_length, umeyama_alignment_se3
from src.utils.paths import ntnu_data_root

DATA_ROOT = ntnu_data_root()
SEAWATER_RHO = 1025.0
G = 9.81


def _load_pred(seq_dir: Path) -> tuple[np.ndarray, bool]:
    """Return (poses Nx7 tx ty tz qx qy qz qw, has_header).
    Auto-detects header via try-skip-first-line."""
    p = seq_dir / "pred_poses.txt"
    try:
        arr = np.loadtxt(p, skiprows=1)
        return arr, True
    except ValueError:
        return np.loadtxt(p), False


def _interp(ts_src, vals_src, ts_dst):
    f = interp1d(ts_src, vals_src, kind="linear",
                 bounds_error=False, fill_value=np.nan)
    return f(ts_dst)


def _gt_at(gt: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """Interpolate GT (M x [t,x,y,z,qx,qy,qz,qw]) at image timestamps -> N x 7."""
    out = np.full((len(ts), 7), np.nan)
    for c in range(7):
        out[:, c] = _interp(gt[:, 0], gt[:, c + 1], ts)
    qn = np.linalg.norm(out[:, 3:], axis=1, keepdims=True)
    qn[qn < 1e-6] = 1.0
    out[:, 3:] /= qn
    return out


def run_seq(seq: str, pred_dir: Path, out_dir: Path, label: str):
    print(f"\n{'='*60}\n{seq}  ({label})\n{'='*60}")

    seq_in = pred_dir / seq
    pred, has_header = _load_pred(seq_in)
    print(f"  loaded pred: {pred.shape}  (header={'yes' if has_header else 'no'})")

    img_ts = np.loadtxt(DATA_ROOT / seq / "timestamps.txt", usecols=0)
    gt = np.loadtxt(DATA_ROOT / seq / "groundtruth.tum")
    baro = np.loadtxt(DATA_ROOT / seq / "barometer.csv",
                      delimiter=",", skiprows=1, usecols=(0, 1))

    n = min(len(pred), len(img_ts))
    pred = pred[:n]; img_ts = img_ts[:n]
    gt_full = _gt_at(gt, img_ts)
    valid = np.isfinite(gt_full).all(axis=1)

    # Calibrate barometer to metric Z via linear regression vs GT (offline)
    baro_depth_raw = _interp(baro[:, 0], baro[:, 1] / (SEAWATER_RHO * G), img_ts)
    bv = np.isfinite(baro_depth_raw) & valid
    slope, intercept = np.polyfit(baro_depth_raw[bv], gt_full[bv, 2], 1)
    print(f"  baro calib: GT_z = {slope:.3f} * baro_depth + {intercept:.3f}")

    # Sensor Z = relative depth in metric frame, anchored at frame 0
    z_sensor_abs = slope * baro_depth_raw + intercept
    pred0_z = pred[0, 2]
    z_sensor0 = z_sensor_abs[bv][0]
    z_sensor_rel = z_sensor_abs - z_sensor0 + pred0_z

    coverage = np.isfinite(z_sensor_rel).sum() / n
    print(f"  sensor coverage: {coverage*100:.1f}%")

    # Replace Z component
    pred_fused = pred.copy()
    sensor_valid = np.isfinite(z_sensor_rel)
    pred_fused[sensor_valid, 2] = z_sensor_rel[sensor_valid]

    # ----- evaluate (only frames with valid GT) ----------------------------
    pp_base = pred[valid, :3]
    pp_fused = pred_fused[valid, :3]
    gt_v = gt_full[valid, :3]

    sim3_base = compute_ate(pp_base, gt_v, scale_align=True)
    se3_base = compute_ate(pp_base, gt_v, scale_align=False)
    sim3_fused = compute_ate(pp_fused, gt_v, scale_align=True)
    se3_fused = compute_ate(pp_fused, gt_v, scale_align=False)
    traj_len = trajectory_length(gt_v)

    print(f"  Baseline:  Sim(3)={sim3_base['rmse']:.3f}m  SE(3)={se3_base['rmse']:.3f}m  scale={sim3_base['scale']:.3f}")
    print(f"  Z-fused:   Sim(3)={sim3_fused['rmse']:.3f}m  SE(3)={se3_fused['rmse']:.3f}m  scale={sim3_fused['scale']:.3f}")
    print(f"  dSE3:      {se3_base['rmse'] - se3_fused['rmse']:+.3f}m  (positive = Z-fusion recovered scale)")
    print(f"  scale gap baseline: {se3_base['rmse']-sim3_base['rmse']:.3f}m -> fused: {se3_fused['rmse']-sim3_fused['rmse']:.3f}m")

    # ----- save ------------------------------------------------------------
    out_seq = out_dir / seq
    out_seq.mkdir(parents=True, exist_ok=True)

    np.savetxt(out_seq / "pred_poses.txt", pred_fused,
               header="tx ty tz qx qy qz qw", comments="")
    np.savetxt(out_seq / "gt_poses_matched.txt", gt_full,
               header="tx ty tz qx qy qz qw", comments="")

    metrics = {
        "experiment": label,
        "method": "pressure_z_replacement",
        "sequence": seq,
        "source_pred_dir": str(pred_dir),
        "n_frames": int(n),
        "n_valid_gt": int(valid.sum()),
        "sensor_coverage_pct": float(coverage * 100),
        "trajectory_length_m": float(traj_len),
        "baro_calib": {"slope": float(slope), "intercept": float(intercept)},
        "baseline": {
            "sim3_ate_rmse": sim3_base["rmse"],
            "se3_ate_rmse": se3_base["rmse"],
            "sim3_scale": sim3_base["scale"],
            "scale_gap_m": float(se3_base["rmse"] - sim3_base["rmse"]),
        },
        "fused": {
            "sim3_ate_rmse": sim3_fused["rmse"],
            "se3_ate_rmse": se3_fused["rmse"],
            "sim3_scale": sim3_fused["scale"],
            "scale_gap_m": float(se3_fused["rmse"] - sim3_fused["rmse"]),
        },
        "delta_se3_rmse": float(se3_base["rmse"] - se3_fused["rmse"]),
    }
    (out_seq / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # ----- plot ------------------------------------------------------------
    _, _, _, aligned_base = umeyama_alignment_se3(pp_base, gt_v)
    _, _, _, aligned_fused = umeyama_alignment_se3(pp_fused, gt_v)

    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    ax[0].plot(gt_v[:, 0], gt_v[:, 1], "b-", lw=1.5, label="GT")
    ax[0].plot(aligned_base[:, 0], aligned_base[:, 1], "r--", lw=1, label="Baseline (SE3)")
    ax[0].plot(aligned_fused[:, 0], aligned_fused[:, 1], "g-", lw=1, label="Z-fused (SE3)")
    ax[0].set_aspect("equal"); ax[0].grid(alpha=0.3); ax[0].legend(fontsize=8)
    ax[0].set_title("Top-down (XY)"); ax[0].set_xlabel("X (m)"); ax[0].set_ylabel("Y (m)")

    ax[1].plot(gt_v[:, 0], gt_v[:, 2], "b-", lw=1.5, label="GT")
    ax[1].plot(aligned_base[:, 0], aligned_base[:, 2], "r--", lw=1, label="Baseline")
    ax[1].plot(aligned_fused[:, 0], aligned_fused[:, 2], "g-", lw=1, label="Z-fused")
    ax[1].set_aspect("equal"); ax[1].grid(alpha=0.3); ax[1].legend(fontsize=8)
    ax[1].set_title("Side (XZ)"); ax[1].set_xlabel("X (m)"); ax[1].set_ylabel("Z (m)")

    t = img_ts[valid] - img_ts[valid][0]
    ax[2].plot(t, gt_v[:, 2], "b-", lw=1.5, label="GT Z")
    ax[2].plot(t, aligned_base[:, 2], "r--", lw=1, label="Baseline Z")
    ax[2].plot(t, aligned_fused[:, 2], "g-", lw=1, label="Z-fused")
    ax[2].set_xlabel("t (s)"); ax[2].set_ylabel("Z (m)"); ax[2].grid(alpha=0.3); ax[2].legend(fontsize=8)
    ax[2].set_title("Z over time")

    fig.suptitle(f"{label} -- {seq}\nSE(3) ATE: {se3_base['rmse']:.3f} -> {se3_fused['rmse']:.3f} m   "
                 f"(scale gap {se3_base['rmse']-sim3_base['rmse']:.3f} -> {se3_fused['rmse']-sim3_fused['rmse']:.3f} m)",
                 fontsize=11)
    plt.tight_layout()
    plt.savefig(out_seq / "trajectory.png", dpi=130, bbox_inches="tight")
    plt.close()

    print(f"  wrote {out_seq}")
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", required=True,
                    help="dir containing mclab_1/, mclab_2/ subdirs with pred_poses.txt")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--label", required=True, help="experiment label (e.g. exp_031_droid)")
    ap.add_argument("--seq", choices=["mclab_1", "mclab_2", "all"], default="all")
    args = ap.parse_args()

    seqs = ["mclab_1", "mclab_2"] if args.seq == "all" else [args.seq]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for s in seqs:
        try:
            summary.append(run_seq(s, Path(args.pred_dir), out_dir, args.label))
        except Exception as e:
            print(f"  ERROR on {s}: {e}")

    print(f"\n{'='*60}\nSummary  ({args.label})\n{'='*60}")
    print(f"{'seq':10s} {'SE3 base':>10s} {'SE3 fused':>10s} {'dSE3':>9s}  "
          f"{'Sim3 base':>11s} {'Sim3 fused':>11s} {'scale fused':>12s}")
    for r in summary:
        print(f"{r['sequence']:10s} {r['baseline']['se3_ate_rmse']:10.3f} "
              f"{r['fused']['se3_ate_rmse']:10.3f} "
              f"{r['delta_se3_rmse']:+9.3f}  "
              f"{r['baseline']['sim3_ate_rmse']:11.3f} {r['fused']['sim3_ate_rmse']:11.3f} "
              f"{r['fused']['sim3_scale']:12.3f}")

    (out_dir / "results.json").write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {out_dir}/results.json")


if __name__ == "__main__":
    main()
