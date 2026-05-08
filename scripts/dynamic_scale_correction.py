"""
Barometer-based scale correction for monocular VO trajectories.

Scale ambiguity in monocular VO is a single global scalar s. The barometer
gives absolute depth (r=0.99 with GT Z). We estimate s from:

    s = Σ|Δz_baro| / Σ|Δz_vo|

and apply it to all three axes via causal incremental re-accumulation:

    p_corrected[i] = p_corrected[i-1] + s[i] * (p_pred[i] - p_pred[i-1])

Two modes:
  global   — single s over the full trajectory (exp_004d)
  dynamic  — causal EMA sliding window, multiple window sizes (exp_004e)

Applied to raw baselines: TartanVO (exp_003b), DROID-SLAM (exp_010), DPVO (exp_020).

Usage:
    python scripts/dynamic_scale_correction.py --mode both --all-models
    python scripts/dynamic_scale_correction.py --model tartanvo --mode global
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import interp1d

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.evaluation.metrics import compute_ate, compute_rpe, poses_to_positions, umeyama_alignment
from src.utils.trajectory import quat_to_pose_matrix
from src.utils.paths import ntnu_data_root

# ── Import loaders from existing fuse_z_constraint.py ────────────────────────
_fuse_z = Path(__file__).parent / "fuse_z_constraint.py"
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("fuse_z_constraint", _fuse_z)
_fz = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_fz)

load_image_timestamps     = _fz.load_image_timestamps
load_gt_tum               = _fz.load_gt_tum
load_barometer            = _fz.load_barometer
interp1                   = _fz.interp1
baro_to_raw_depth         = _fz.baro_to_raw_depth
calibrate_sensor_to_gt    = _fz.calibrate_sensor_to_gt
gt_poses_at_image_timestamps = _fz.gt_poses_at_image_timestamps

# ── Constants ─────────────────────────────────────────────────────────────────
DATA_ROOT    = str(ntnu_data_root())
RESULTS_ROOT = "D:/Operation Younas/4 dinoVo/UW-VO-Bench/results"
DEFAULT_OUT  = RESULTS_ROOT + "/scale_corrected"

SCALE_MIN  = 0.1
SCALE_MAX  = 10.0
EPS_DZ_VO  = 1e-4   # guard against divide-by-zero on Z

MODEL_REGISTRY = {
    "tartanvo":   RESULTS_ROOT + "/tartanvo_mclab_undistorted",
    "droid_slam": RESULTS_ROOT + "/droid_slam_mclab",
    "dpvo":       RESULTS_ROOT + "/dpvo_mclab",
}
SEQS = ["mclab_1", "mclab_2"]


# ── Loaders ───────────────────────────────────────────────────────────────────

def load_pred_poses_any(path: str) -> np.ndarray:
    """Load pred_poses.txt regardless of whether it has a header row."""
    with open(path) as f:
        first = f.readline().strip().split()[0]
    try:
        float(first)
        return np.loadtxt(path)           # TartanVO: no header
    except ValueError:
        return np.loadtxt(path, skiprows=1)  # DROID-SLAM / DPVO: 'tx ty tz ...' header


def get_baro_z_at_frames(seq: str, img_ts: np.ndarray) -> np.ndarray:
    """
    Returns calibrated barometer depth at each frame timestamp.
    Calibration: GT_Z = slope * raw_depth + intercept (offline, acceptable for paper).
    Intercept cancels in differences (Δz), so only slope matters for scale estimation.
    """
    baro = load_barometer(seq)                                          # (M, 2): ts, pressure_pa
    baro_depth = interp1(baro[:, 0], baro_to_raw_depth(baro[:, 1]), img_ts)  # (N,)
    gt = load_gt_tum(seq)
    gt_at_img = gt_poses_at_image_timestamps(gt, img_ts)               # (N, 7)
    gt_z = gt_at_img[:, 2]
    slope, intercept = calibrate_sensor_to_gt(baro_depth, gt_z)
    return slope * baro_depth + intercept                               # calibrated Z (N,)


# ── Scale computation ─────────────────────────────────────────────────────────

def compute_global_scale(positions: np.ndarray, baro_z: np.ndarray) -> float:
    """
    s = Σ|Δz_baro| / Σ|Δz_vo|  over all consecutive frame pairs.
    Only uses pairs where |Δz_vo| >= EPS_DZ_VO and baro_z is finite.
    """
    dz_baro = np.diff(baro_z)
    dz_vo   = np.diff(positions[:, 2])
    valid = (np.abs(dz_vo) >= EPS_DZ_VO) & np.isfinite(dz_baro)
    if valid.sum() == 0:
        return 1.0
    sum_baro = np.abs(dz_baro[valid]).sum()
    sum_vo   = np.abs(dz_vo[valid]).sum()
    if sum_vo < 1e-6:
        return 1.0
    return float(np.clip(sum_baro / sum_vo, SCALE_MIN, SCALE_MAX))


def compute_dynamic_scales(
    positions: np.ndarray,
    baro_z: np.ndarray,
    window: int,
    alpha: float,
    min_dz: float,
    s_init: float,
) -> tuple:
    """
    Causal EMA sliding-window scale estimator.

    At each frame i:
      - Window is [max(0, i-window), i]  (partial window allowed at startup)
      - Update EMA only when |Δz_baro| > min_dz AND |Δz_vo| >= EPS_DZ_VO
      - Otherwise hold previous estimate

    Returns:
        s_arr (N,): per-frame scale to apply to the increment arriving at frame i
        update_mask (N,): True at frames where EMA was updated
    """
    N = len(positions)
    s_arr = np.full(N, s_init)
    update_mask = np.zeros(N, dtype=bool)
    s_current = s_init

    for i in range(1, N):
        w_start = max(0, i - window)
        dz_baro_w = baro_z[i] - baro_z[w_start]
        dz_vo_w   = positions[i, 2] - positions[w_start, 2]

        if np.isfinite(dz_baro_w) and abs(dz_baro_w) > min_dz:
            if abs(dz_vo_w) >= EPS_DZ_VO:
                s_new = float(np.clip(dz_baro_w / dz_vo_w, SCALE_MIN, SCALE_MAX))
                s_current = float(np.clip(
                    alpha * s_current + (1.0 - alpha) * s_new, SCALE_MIN, SCALE_MAX
                ))
                update_mask[i] = True

        s_arr[i] = s_current

    return s_arr, update_mask


# ── Trajectory correction ─────────────────────────────────────────────────────

def apply_scale_correction(
    positions: np.ndarray,
    quats: np.ndarray,
    scales: np.ndarray,
) -> tuple:
    """
    Causal scale-corrected re-accumulation.

    dp[i] = positions[i] - positions[i-1]
    p_corr[i] = p_corr[i-1] + scales[i] * dp[i]

    Anchors to positions[0]. Quaternions are unchanged (scale is translation-only).
    Returns (positions_corrected (N,3), poses_7 (N,7)).
    """
    N = len(positions)
    pos_corr = np.zeros_like(positions)
    pos_corr[0] = positions[0]
    for i in range(1, N):
        dp = positions[i] - positions[i - 1]
        pos_corr[i] = pos_corr[i - 1] + scales[i] * dp
    poses_7 = np.column_stack([pos_corr, quats])
    return pos_corr, poses_7


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate_poses(poses_7: np.ndarray, gt_at_img: np.ndarray, valid: np.ndarray) -> dict:
    """ATE + RPE via Umeyama alignment. Only uses frames where valid=True."""
    pose_mats = [quat_to_pose_matrix(*row) for row in poses_7]
    pred_pos  = poses_to_positions(pose_mats)
    mask = valid[:len(poses_7)]
    gt_pos = gt_at_img[mask, :3]
    pp = pred_pos[mask]
    ate = compute_ate(pp, gt_pos, align=True)
    rpe = compute_rpe(
        [pose_mats[i] for i in range(len(pose_mats)) if mask[i]],
        [quat_to_pose_matrix(*gt_at_img[i]) for i in range(len(pose_mats)) if mask[i]],
    )
    return {**ate, "rpe_trans": rpe["trans_rmse"], "rpe_rot": rpe["rot_rmse"]}


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_trajectory(out_path: str, gt_pos: np.ndarray,
                    base_aligned: np.ndarray, corr_aligned: np.ndarray,
                    label_corr: str, title: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(title, fontsize=11)

    # Top-down XY
    axes[0].plot(gt_pos[:, 0],       gt_pos[:, 1],       "b-",  lw=1.5, label="GT")
    axes[0].plot(base_aligned[:, 0], base_aligned[:, 1], "r--", lw=1,   label="Baseline")
    axes[0].plot(corr_aligned[:, 0], corr_aligned[:, 1], "g-",  lw=1,   label=label_corr)
    axes[0].set_title("Top-down (XY)"); axes[0].set_xlabel("X (m)"); axes[0].set_ylabel("Y (m)")
    axes[0].legend(fontsize=8); axes[0].set_aspect("equal"); axes[0].grid(True, alpha=0.3)

    # Side view XZ
    axes[1].plot(gt_pos[:, 0],       gt_pos[:, 2],       "b-",  lw=1.5, label="GT")
    axes[1].plot(base_aligned[:, 0], base_aligned[:, 2], "r--", lw=1,   label="Baseline")
    axes[1].plot(corr_aligned[:, 0], corr_aligned[:, 2], "g-",  lw=1,   label=label_corr)
    axes[1].set_title("Side view (XZ)"); axes[1].set_xlabel("X (m)"); axes[1].set_ylabel("Z (m)")
    axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.3)

    # Z profile over time
    frames = np.arange(len(gt_pos))
    axes[2].plot(frames, gt_pos[:, 2],       "b-",  lw=1.5, label="GT Z")
    axes[2].plot(frames, base_aligned[:, 2], "r--", lw=1,   label="Baseline Z")
    axes[2].plot(frames, corr_aligned[:, 2], "g-",  lw=1,   label=f"{label_corr} Z")
    axes[2].set_title("Z profile over time")
    axes[2].set_xlabel("Frame"); axes[2].set_ylabel("Z (m)")
    axes[2].legend(fontsize=8); axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_scale_trace(out_path: str, s_arr: np.ndarray,
                     update_mask: np.ndarray, title: str) -> None:
    frames = np.arange(len(s_arr))
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(frames, s_arr, "b-", lw=1.5, label="s(t)")
    ax.axhline(1.0, color="gray", linestyle="--", alpha=0.6, label="s=1.0 (ideal)")
    ax.axhline(SCALE_MIN, color="red", linestyle=":", alpha=0.3)
    ax.axhline(SCALE_MAX, color="red", linestyle=":", alpha=0.3)
    if update_mask.any():
        ax.vlines(frames[update_mask], SCALE_MIN, SCALE_MAX,
                  alpha=0.08, color="orange", label="EMA update")
    n_updates = int(update_mask.sum())
    ax.set_xlabel("Frame"); ax.set_ylabel("Scale factor s(t)")
    ax.set_title(f"{title}  ({n_updates} EMA updates / {len(s_arr)} frames)")
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


# ── Per-sequence correction ───────────────────────────────────────────────────

def correct_sequence(
    pred_dir: str,
    seq: str,
    out_dir: str,
    mode: str,
    windows: list,
    alpha: float,
    min_dz: float,
    model_name: str,
) -> dict:
    pred_path = f"{pred_dir}/{seq}/pred_poses.txt"
    if not os.path.exists(pred_path):
        print(f"  [SKIP] {pred_path} not found")
        return {}

    print(f"\n{'='*60}")
    print(f"  model={model_name}  seq={seq}  mode={mode}")
    print(f"{'='*60}")

    pred     = load_pred_poses_any(pred_path)
    img_ts   = load_image_timestamps(seq)
    n        = min(len(pred), len(img_ts))
    pred     = pred[:n]
    img_ts   = img_ts[:n]

    gt       = load_gt_tum(seq)
    gt_at_img = gt_poses_at_image_timestamps(gt, img_ts)
    valid    = np.isfinite(gt_at_img).all(axis=1)

    baro_z   = get_baro_z_at_frames(seq, img_ts)

    positions = pred[:, :3]
    quats     = pred[:, 3:]

    # Baseline
    metrics_base = evaluate_poses(pred, gt_at_img, valid)
    print(f"  Baseline  ATE={metrics_base['rmse']:.3f}m  scale={metrics_base['scale']:.3f}")

    result = {
        "model": model_name,
        "seq": seq,
        "n_frames": n,
        "baseline_ate_rmse": metrics_base["rmse"],
        "baseline_scale": metrics_base["scale"],
    }

    # Aligned baseline positions for plotting
    pose_mats_base = [quat_to_pose_matrix(*row) for row in pred]
    pos_base = poses_to_positions(pose_mats_base)
    mask = valid[:n]
    gt_pos_valid = gt_at_img[mask, :3]
    _, _, _, aligned_base = umeyama_alignment(pos_base[mask], gt_pos_valid)

    # ── Global scale ──────────────────────────────────────────────────────────
    s_global = compute_global_scale(positions, baro_z)
    print(f"  Global scale estimate: s = {s_global:.4f}")
    result["s_global"] = s_global

    if mode in ("global", "both"):
        scales_g = np.full(n, s_global)
        pos_corr_g, poses_7_g = apply_scale_correction(positions, quats, scales_g)
        m_g = evaluate_poses(poses_7_g, gt_at_img, valid)
        delta_g = metrics_base["rmse"] - m_g["rmse"]
        print(f"  Global    ATE={m_g['rmse']:.3f}m  scale={m_g['scale']:.3f}  "
              f"dATE={delta_g:+.3f}m ({'imp' if delta_g > 0 else 'deg'})")

        result["global"] = {
            "ate_rmse": m_g["rmse"],
            "scale": m_g["scale"],
            "rpe_trans": m_g["rpe_trans"],
            "rpe_rot": m_g["rpe_rot"],
            "delta_ate": delta_g,
        }

        out_g = f"{out_dir}/global"
        os.makedirs(out_g, exist_ok=True)
        np.savetxt(f"{out_g}/{seq}_corrected.txt", poses_7_g)
        with open(f"{out_g}/{seq}_metrics.json", "w") as f:
            json.dump({
                "model": model_name, "seq": seq, "mode": "global",
                "n_frames": n, "s_global": s_global,
                "baseline_ate_rmse": metrics_base["rmse"],
                "baseline_scale": metrics_base["scale"],
                "corrected_ate_rmse": m_g["rmse"],
                "corrected_scale": m_g["scale"],
                "corrected_rpe_trans": m_g["rpe_trans"],
                "corrected_rpe_rot": m_g["rpe_rot"],
                "delta_ate": delta_g,
            }, f, indent=2)

        _, _, _, aligned_g = umeyama_alignment(pos_corr_g[mask], gt_pos_valid)
        plot_trajectory(f"{out_g}/{seq}_trajectory.png",
                        gt_pos_valid, aligned_base, aligned_g,
                        label_corr="Global scale",
                        title=f"{model_name} | {seq} | Global scale (s={s_global:.3f})")

    # ── Dynamic scale ─────────────────────────────────────────────────────────
    if mode in ("dynamic", "both"):
        result["dynamic"] = {}
        for w in windows:
            s_arr, upd_mask = compute_dynamic_scales(
                positions, baro_z, window=w, alpha=alpha,
                min_dz=min_dz, s_init=s_global
            )
            pos_corr_d, poses_7_d = apply_scale_correction(positions, quats, s_arr)
            m_d = evaluate_poses(poses_7_d, gt_at_img, valid)
            delta_d = metrics_base["rmse"] - m_d["rmse"]
            n_upd = int(upd_mask.sum())
            print(f"  Dynamic w={w:4d}  ATE={m_d['rmse']:.3f}m  scale={m_d['scale']:.3f}  "
                  f"dATE={delta_d:+.3f}m  updates={n_upd}")

            result["dynamic"][f"w{w:03d}"] = {
                "window": w, "ate_rmse": m_d["rmse"], "scale": m_d["scale"],
                "rpe_trans": m_d["rpe_trans"], "rpe_rot": m_d["rpe_rot"],
                "delta_ate": delta_d, "n_updates": n_upd,
                "s_mean": float(s_arr.mean()), "s_std": float(s_arr.std()),
            }

            tag = f"dynamic_w{w:03d}"
            out_d = f"{out_dir}/{tag}"
            os.makedirs(out_d, exist_ok=True)
            np.savetxt(f"{out_d}/{seq}_corrected.txt", poses_7_d)
            with open(f"{out_d}/{seq}_metrics.json", "w") as f:
                json.dump({
                    "model": model_name, "seq": seq, "mode": f"dynamic_w{w}",
                    "window": w, "ema_alpha": alpha, "min_dz": min_dz,
                    "n_frames": n, "s_init": s_global,
                    "baseline_ate_rmse": metrics_base["rmse"],
                    "baseline_scale": metrics_base["scale"],
                    "corrected_ate_rmse": m_d["rmse"],
                    "corrected_scale": m_d["scale"],
                    "corrected_rpe_trans": m_d["rpe_trans"],
                    "corrected_rpe_rot": m_d["rpe_rot"],
                    "delta_ate": delta_d, "n_updates": n_upd,
                    "s_mean": float(s_arr.mean()), "s_std": float(s_arr.std()),
                }, f, indent=2)

            _, _, _, aligned_d = umeyama_alignment(pos_corr_d[mask], gt_pos_valid)
            plot_trajectory(f"{out_d}/{seq}_trajectory.png",
                            gt_pos_valid, aligned_base, aligned_d,
                            label_corr=f"Dynamic w={w}",
                            title=f"{model_name} | {seq} | Dynamic scale (w={w}, alpha={alpha})")
            plot_scale_trace(f"{out_d}/{seq}_scale_trace.png",
                             s_arr, upd_mask,
                             title=f"{model_name} | {seq} | s(t) window={w}, alpha={alpha}, min_dz={min_dz}m")

    return result


# ── Comparison table ──────────────────────────────────────────────────────────

def print_comparison_table(all_results: list, windows: list, out_dir: str) -> None:
    cols = ["Model", "Seq", "Baseline", "Global"] + [f"Dyn w={w}" for w in windows]
    col_w = [12, 10] + [9] * (2 + len(windows))

    def fmt(v):
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    header = "  ".join(c.ljust(w) for c, w in zip(cols, col_w))
    sep    = "  ".join("-" * w for w in col_w)
    print(f"\n{'='*len(sep)}")
    print("SCALE CORRECTION COMPARISON — ATE RMSE (m)")
    print(f"{'='*len(sep)}")
    print(header)
    print(sep)

    rows = []
    for r in all_results:
        if not r:
            continue
        row = [
            r.get("model", "?"),
            r.get("seq", "?"),
            r.get("baseline_ate_rmse", float("nan")),
            r.get("global", {}).get("ate_rmse", float("nan")),
        ]
        for w in windows:
            row.append(r.get("dynamic", {}).get(f"w{w:03d}", {}).get("ate_rmse", float("nan")))
        print("  ".join(fmt(v).ljust(w) for v, w in zip(row, col_w)))
        rows.append(row)

    print(sep)

    # Save CSV
    os.makedirs(out_dir, exist_ok=True)
    csv_path = f"{out_dir}/comparison.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(cols)
        writer.writerows(rows)
    print(f"\nSaved: {csv_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Dynamic barometer scale correction for VO trajectories"
    )
    parser.add_argument("--mode", choices=["global", "dynamic", "both"],
                        default="both", help="Correction mode(s) to run")
    parser.add_argument("--all-models", action="store_true",
                        help="Run on all 3 raw model baseline dirs")
    parser.add_argument("--model", choices=list(MODEL_REGISTRY.keys()),
                        default="tartanvo", help="Single model to run")
    parser.add_argument("--pred-dir", default=None,
                        help="Override prediction directory (single model)")
    parser.add_argument("--out-dir", default=None,
                        help="Override output directory (single model)")
    parser.add_argument("--windows", nargs="+", type=int, default=[20, 50, 100, 200],
                        help="Dynamic window sizes in frames")
    parser.add_argument("--ema-alpha", type=float, default=0.7,
                        help="EMA smoothing factor (0=no memory, 1=never update)")
    parser.add_argument("--min-dz", type=float, default=0.05,
                        help="Min |Δz_baro| over window (m) to trigger EMA update")
    parser.add_argument("--seqs", nargs="+", default=SEQS)
    args = parser.parse_args()

    print(f"Mode: {args.mode}  |  Windows: {args.windows}  |  "
          f"alpha={args.ema_alpha}  |  min_dz={args.min_dz}m")

    jobs = []  # list of (model_name, pred_dir, out_dir)
    if args.all_models:
        for model_name, pred_dir in MODEL_REGISTRY.items():
            out_dir = f"{DEFAULT_OUT}/{model_name}"
            jobs.append((model_name, pred_dir, out_dir))
    else:
        pred_dir = args.pred_dir or MODEL_REGISTRY[args.model]
        out_dir  = args.out_dir  or f"{DEFAULT_OUT}/{args.model}"
        jobs.append((args.model, pred_dir, out_dir))

    all_results = []
    for model_name, pred_dir, out_dir in jobs:
        for seq in args.seqs:
            r = correct_sequence(
                pred_dir=pred_dir, seq=seq, out_dir=out_dir,
                mode=args.mode, windows=args.windows,
                alpha=args.ema_alpha, min_dz=args.min_dz,
                model_name=model_name,
            )
            all_results.append(r)

    # Save global results JSON
    global_out = DEFAULT_OUT if args.all_models else (args.out_dir or f"{DEFAULT_OUT}/{args.model}")
    os.makedirs(global_out, exist_ok=True)
    with open(f"{global_out}/all_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print_comparison_table(all_results, args.windows, global_out)


if __name__ == "__main__":
    main()
