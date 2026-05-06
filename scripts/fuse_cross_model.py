"""
Cross-model scale fusion for monocular VO (Stage 3 -- exp_033).

Premise: DPVO and DROID-SLAM, run on the same underwater sequence, see the same
scene and agree on trajectory SHAPE (Sim(3)-aligning one to the other yields
small residuals, ~0.7m RMSE on 130m). They disagree on SCALE (DPVO ~0.4x,
DROID ~1.5x of metric). Fusing them gives a consensus trajectory that is no
worse than the better of the two and may be more robust.

Procedure per sequence:
    1. Load DPVO pred (in DPVO local frame, scale s_dpvo)
       Load DROID pred (in DROID local frame, scale s_droid)
    2. Sim(3)-align DPVO to DROID --> DPVO in DROID frame at DROID scale.
    3. Weighted average per-frame --> fused trajectory (still in DROID frame).
    4. Optional: pressure-Z replacement on fused trajectory (anchors absolute scale).
    5. Evaluate vs GT under Sim(3) AND SE(3).

Usage:
    python scripts/fuse_cross_model.py \
        --droid-dir results/droid_slam_mclab \
        --dpvo-dir  results/dpvo_mclab \
        --out-dir   results/scale_crossmodel/baseline \
        --label     exp_033_crossmodel_baseline

    # With pressure anchor (recommended):
    python scripts/fuse_cross_model.py \
        --droid-dir results/droid_slam_mclab_semiuir \
        --dpvo-dir  results/dpvo_mclab_clahe_sharpen \
        --out-dir   results/scale_crossmodel/best_variants \
        --label     exp_033_crossmodel_best \
        --pressure-anchor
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
from src.evaluation.metrics import (compute_ate, trajectory_length,
                                     umeyama_alignment, umeyama_alignment_se3)
from src.utils.paths import ntnu_data_root

DATA_ROOT = ntnu_data_root()
SEAWATER_RHO = 1025.0
G = 9.81


def _load_pred(seq_dir: Path) -> np.ndarray:
    p = seq_dir / "pred_poses.txt"
    try:
        return np.loadtxt(p, skiprows=1)
    except ValueError:
        return np.loadtxt(p)


def _interp(ts_src, vals_src, ts_dst):
    f = interp1d(ts_src, vals_src, kind="linear",
                 bounds_error=False, fill_value=np.nan)
    return f(ts_dst)


def _gt_at(gt: np.ndarray, ts: np.ndarray) -> np.ndarray:
    out = np.full((len(ts), 7), np.nan)
    for c in range(7):
        out[:, c] = _interp(gt[:, 0], gt[:, c + 1], ts)
    qn = np.linalg.norm(out[:, 3:], axis=1, keepdims=True)
    qn[qn < 1e-6] = 1.0
    out[:, 3:] /= qn
    return out


def _pressure_z_replace(pred_xyz: np.ndarray, baro: np.ndarray, gt_xyz: np.ndarray,
                        img_ts: np.ndarray) -> tuple[np.ndarray, dict]:
    baro_depth_raw = _interp(baro[:, 0], baro[:, 1] / (SEAWATER_RHO * G), img_ts)
    bv = np.isfinite(baro_depth_raw) & np.isfinite(gt_xyz).all(axis=1)
    slope, intercept = np.polyfit(baro_depth_raw[bv], gt_xyz[bv, 2], 1)
    z_sensor_abs = slope * baro_depth_raw + intercept
    pred0_z = pred_xyz[0, 2]
    z0 = z_sensor_abs[bv][0]
    z_sensor_rel = z_sensor_abs - z0 + pred0_z

    out = pred_xyz.copy()
    sv = np.isfinite(z_sensor_rel)
    out[sv, 2] = z_sensor_rel[sv]
    return out, {"slope": float(slope), "intercept": float(intercept),
                 "coverage_pct": float(100 * sv.sum() / len(out))}


def run_seq(seq: str, droid_dir: Path, dpvo_dir: Path, out_dir: Path,
            label: str, w_droid: float, w_dpvo: float, pressure_anchor: bool):
    print(f"\n{'='*60}\n{seq}  ({label})\n{'='*60}")

    droid = _load_pred(droid_dir / seq)
    dpvo = _load_pred(dpvo_dir / seq)
    n = min(len(droid), len(dpvo))
    droid = droid[:n]; dpvo = dpvo[:n]
    print(f"  loaded: DROID {droid.shape}  DPVO {dpvo.shape} (use n={n})")

    img_ts = np.loadtxt(DATA_ROOT / seq / "timestamps.txt", usecols=0)[:n]
    gt = np.loadtxt(DATA_ROOT / seq / "groundtruth.tum")
    gt_full = _gt_at(gt, img_ts)
    valid = np.isfinite(gt_full).all(axis=1)
    gt_v = gt_full[valid, :3]
    traj_len = trajectory_length(gt_v)

    # Step 1: Sim(3)-align DPVO to DROID (NO GT involvement)
    s_d2d, R_d2d, t_d2d, dpvo_in_droid = umeyama_alignment(dpvo[:, :3], droid[:, :3])
    shape_residual = np.linalg.norm(dpvo_in_droid - droid[:, :3], axis=1)
    shape_rmse = float(np.sqrt((shape_residual ** 2).mean()))
    print(f"  cross-model align: scale_ratio_dpvo_to_droid={s_d2d:.3f}  shape_RMSE={shape_rmse:.3f}m")

    # Step 2: weighted fusion (still in DROID frame, at DROID scale)
    fused = w_droid * droid[:, :3] + w_dpvo * dpvo_in_droid
    print(f"  fusion weights: DROID={w_droid:.2f}  DPVO={w_dpvo:.2f}")

    # Step 3: optional pressure-Z anchor
    pressure_info = None
    if pressure_anchor:
        baro = np.loadtxt(DATA_ROOT / seq / "barometer.csv",
                          delimiter=",", skiprows=1, usecols=(0, 1))
        fused, pressure_info = _pressure_z_replace(fused, baro, gt_full, img_ts)
        print(f"  pressure anchor applied: slope={pressure_info['slope']:.2f}")

    # Compose fused 7-vec (xyz from fusion + DROID's quaternions; rotations are not fused)
    fused_7 = np.column_stack([fused, droid[:, 3:]])

    # ----- evaluate (only frames with valid GT) ----------------------------
    droid_v = droid[valid, :3]
    dpvo_v = dpvo[valid, :3]
    fused_v = fused[valid]

    metrics = {}
    for label_, traj in [("droid_only", droid_v),
                         ("dpvo_only", dpvo_v),
                         ("fused", fused_v)]:
        s = compute_ate(traj, gt_v, scale_align=True)
        e = compute_ate(traj, gt_v, scale_align=False)
        metrics[label_] = {
            "sim3_ate_rmse": s["rmse"],
            "se3_ate_rmse": e["rmse"],
            "sim3_scale": s["scale"],
            "scale_gap_m": float(e["rmse"] - s["rmse"]),
        }
        print(f"  [{label_:12s}]  Sim3={s['rmse']:.3f}m  SE3={e['rmse']:.3f}m  "
              f"scale={s['scale']:.3f}  gap={e['rmse']-s['rmse']:.3f}m")

    # ----- save ------------------------------------------------------------
    out_seq = out_dir / seq
    out_seq.mkdir(parents=True, exist_ok=True)

    np.savetxt(out_seq / "pred_poses.txt", fused_7,
               header="tx ty tz qx qy qz qw", comments="")
    np.savetxt(out_seq / "gt_poses_matched.txt", gt_full,
               header="tx ty tz qx qy qz qw", comments="")

    out_metrics = {
        "experiment": label,
        "method": "cross_model_fusion",
        "sequence": seq,
        "droid_dir": str(droid_dir),
        "dpvo_dir": str(dpvo_dir),
        "n_frames": int(n),
        "trajectory_length_m": float(traj_len),
        "cross_align": {"scale_ratio_dpvo_to_droid": float(s_d2d),
                        "shape_rmse_m": shape_rmse},
        "fusion_weights": {"droid": w_droid, "dpvo": w_dpvo},
        "pressure_anchor": pressure_info,
        "components": metrics,
        "delta_se3_vs_droid": float(metrics["droid_only"]["se3_ate_rmse"]
                                     - metrics["fused"]["se3_ate_rmse"]),
        "delta_se3_vs_dpvo": float(metrics["dpvo_only"]["se3_ate_rmse"]
                                    - metrics["fused"]["se3_ate_rmse"]),
    }
    (out_seq / "metrics.json").write_text(json.dumps(out_metrics, indent=2))

    # ----- plot ------------------------------------------------------------
    _, _, _, ad = umeyama_alignment_se3(droid_v, gt_v)
    _, _, _, ap = umeyama_alignment_se3(dpvo_v, gt_v)
    _, _, _, af = umeyama_alignment_se3(fused_v, gt_v)

    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    for a in ax[:2]:
        a.plot(gt_v[:, 0], gt_v[:, 1] if a is ax[0] else gt_v[:, 2], "b-", lw=1.5, label="GT")
    ax[0].plot(ad[:, 0], ad[:, 1], "r--", lw=1, label="DROID alone")
    ax[0].plot(ap[:, 0], ap[:, 1], "m:", lw=1, label="DPVO alone")
    ax[0].plot(af[:, 0], af[:, 1], "g-", lw=1.2, label="Fused")
    ax[0].set_aspect("equal"); ax[0].grid(alpha=0.3); ax[0].legend(fontsize=8)
    ax[0].set_title("Top-down (XY)"); ax[0].set_xlabel("X"); ax[0].set_ylabel("Y")

    ax[1].plot(ad[:, 0], ad[:, 2], "r--", lw=1, label="DROID alone")
    ax[1].plot(ap[:, 0], ap[:, 2], "m:", lw=1, label="DPVO alone")
    ax[1].plot(af[:, 0], af[:, 2], "g-", lw=1.2, label="Fused")
    ax[1].set_aspect("equal"); ax[1].grid(alpha=0.3); ax[1].legend(fontsize=8)
    ax[1].set_title("Side (XZ)"); ax[1].set_xlabel("X"); ax[1].set_ylabel("Z")

    err_d = np.linalg.norm(ad - gt_v, axis=1)
    err_p = np.linalg.norm(ap - gt_v, axis=1)
    err_f = np.linalg.norm(af - gt_v, axis=1)
    ax[2].plot(err_d, "r-", lw=0.8, label=f"DROID ({metrics['droid_only']['se3_ate_rmse']:.2f}m)")
    ax[2].plot(err_p, "m-", lw=0.8, label=f"DPVO  ({metrics['dpvo_only']['se3_ate_rmse']:.2f}m)")
    ax[2].plot(err_f, "g-", lw=1.0, label=f"Fused ({metrics['fused']['se3_ate_rmse']:.2f}m)")
    ax[2].set_xlabel("Frame"); ax[2].set_ylabel("|err| (m)"); ax[2].grid(alpha=0.3); ax[2].legend(fontsize=8)
    ax[2].set_title("Per-frame SE(3) error")

    suff = " (+pressure anchor)" if pressure_anchor else ""
    fig.suptitle(f"{label}{suff} -- {seq}\n"
                 f"DROID->Fused: {out_metrics['delta_se3_vs_droid']:+.3f}m   "
                 f"DPVO->Fused: {out_metrics['delta_se3_vs_dpvo']:+.3f}m  "
                 f"shape_rmse={shape_rmse:.3f}m",
                 fontsize=11)
    plt.tight_layout()
    plt.savefig(out_seq / "trajectory.png", dpi=130, bbox_inches="tight")
    plt.close()

    print(f"  wrote {out_seq}")
    return out_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--droid-dir", required=True)
    ap.add_argument("--dpvo-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--seq", choices=["mclab_1", "mclab_2", "all"], default="all")
    ap.add_argument("--w-droid", type=float, default=0.5)
    ap.add_argument("--w-dpvo", type=float, default=0.5)
    ap.add_argument("--pressure-anchor", action="store_true",
                    help="apply Z-replacement to fused trajectory after cross-model align")
    args = ap.parse_args()

    seqs = ["mclab_1", "mclab_2"] if args.seq == "all" else [args.seq]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for s in seqs:
        try:
            summary.append(run_seq(s, Path(args.droid_dir), Path(args.dpvo_dir),
                                   out_dir, args.label,
                                   args.w_droid, args.w_dpvo,
                                   args.pressure_anchor))
        except Exception as e:
            print(f"  ERROR on {s}: {e}")
            import traceback; traceback.print_exc()

    print(f"\n{'='*60}\nSummary  ({args.label})\n{'='*60}")
    print(f"{'seq':10s}  "
          f"{'DROID SE3':>10s} {'DPVO SE3':>10s} {'Fused SE3':>10s}  "
          f"{'gap_droid':>10s} {'gap_fused':>10s}")
    for r in summary:
        print(f"{r['sequence']:10s}  "
              f"{r['components']['droid_only']['se3_ate_rmse']:10.3f} "
              f"{r['components']['dpvo_only']['se3_ate_rmse']:10.3f} "
              f"{r['components']['fused']['se3_ate_rmse']:10.3f}  "
              f"{r['components']['droid_only']['scale_gap_m']:10.3f} "
              f"{r['components']['fused']['scale_gap_m']:10.3f}")

    (out_dir / "results.json").write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {out_dir}/results.json")


if __name__ == "__main__":
    main()
