"""Oracle-bound computation for adaptive (method, enhancement) selection.

Computes three bounds per sequence:
  1. Best single method (ATE) — the strongest baseline you currently have.
  2. Per-sequence oracle — pick the best method for each sequence.
  3. Per-window oracle — within each W-frame window, pick the lowest-RMSE method.
  4. Per-frame oracle — at each frame, take the smallest aligned error across methods.
     (Loosest upper bound; not physically realisable online but useful as ceiling.)

Each method is independently aligned to GT via Sim(3) Umeyama, so the oracle
inherits a fresh alignment per method. The per-window and per-frame oracle is
therefore *very generous* to the adaptive idea — if even this ceiling is close
to the best single method, the adaptive direction is hopeless.

Only frame-matched VO/SLAM methods are included (TartanVO, DROID, DPVO; 21 cells).
ORB-SLAM3 and VINS-Fusion use timestamps and dropped frames, so they need a
second pass with interpolation — added at the bottom if the VO-only ceiling looks
promising.
"""
import json
import numpy as np
from pathlib import Path
import sys

ROOT = Path(r"D:\Operation Younas\4 dinoVo\UW-VO-Bench")
sys.path.insert(0, str(ROOT))
from src.evaluation.metrics import umeyama_alignment

NTNU = Path(r"E:\NTNTU DATASET")

# VIO cells: (label, results-subdir, file_relative, ts_col, xyz_cols, ts_unit_s)
VIO_CELLS = [
    ("ORB-SLAM3 raw",            "orbslam3_mclab_raw",          "pred_poses.txt", 0, (1, 2, 3), 1.0),
    ("ORB-SLAM3 + CLAHE",        "orbslam3_mclab_clahe",        "pred_poses.txt", 0, (1, 2, 3), 1.0),
    ("ORB-SLAM3 + HE+Denoise",   "orbslam3_mclab_hedenoise",    "pred_poses.txt", 0, (1, 2, 3), 1.0),
    ("ORB-SLAM3 + CLAHE+Sharpen","orbslam3_mclab_clahesharpen", "pred_poses.txt", 0, (1, 2, 3), 1.0),
    ("ORB-SLAM3 + FUnIE-GAN",    "orbslam3_mclab_funiegan",     "pred_poses.txt", 0, (1, 2, 3), 1.0),
    ("ORB-SLAM3 + U-Shape",      "orbslam3_mclab_ushape",       "pred_poses.txt", 0, (1, 2, 3), 1.0),
    ("ORB-SLAM3 + Semi-UIR",     "orbslam3_mclab_semiuir",      "pred_poses.txt", 0, (1, 2, 3), 1.0),
    ("VINS-Fusion raw",          "vinsfusion_mclab_raw",        "vio.csv",        0, (1, 2, 3), 1e-9),
    ("VINS-Fusion + CLAHE",      "vinsfusion_mclab_clahe",      "vio.csv",        0, (1, 2, 3), 1e-9),
    ("VINS-Fusion + HE+Denoise", "vinsfusion_mclab_hedenoise",  "vio.csv",        0, (1, 2, 3), 1e-9),
    ("VINS-Fusion + CLAHE+Sharpen","vinsfusion_mclab_clahesharpen","vio.csv",     0, (1, 2, 3), 1e-9),
    ("VINS-Fusion + FUnIE-GAN",  "vinsfusion_mclab_funiegan",   "vio.csv",        0, (1, 2, 3), 1e-9),
    ("VINS-Fusion + U-Shape",    "vinsfusion_mclab_ushape",     "vio.csv",        0, (1, 2, 3), 1e-9),
    ("VINS-Fusion + Semi-UIR",   "vinsfusion_mclab_semiuir",    "vio.csv",        0, (1, 2, 3), 1e-9),
]


def matched_camera_timestamps(seq: str, tol: float = 0.05):
    """Re-do camera<->GT matching to get the N timestamps that gt_poses_matched.txt is on."""
    cam_ts = np.loadtxt(NTNU / seq / "timestamps.txt", usecols=0)
    gt = np.loadtxt(NTNU / seq / "groundtruth.tum")
    gt_ts = gt[:, 0]
    matched_ts, matched_gt = [], []
    for t in cam_ts:
        i = int(np.argmin(np.abs(gt_ts - t)))
        if abs(gt_ts[i] - t) <= tol:
            matched_ts.append(t)
            matched_gt.append(gt[i, 1:4])
    return np.array(matched_ts), np.array(matched_gt)


def load_vio_resampled(path: Path, ts_col: int, xyz_cols: tuple, ts_unit_s: float,
                       target_ts: np.ndarray):
    """Load VIO trajectory, convert timestamps to seconds, linearly interpolate XYZ to target_ts."""
    if not path.exists():
        return None
    try:
        if path.suffix == ".csv":
            data = np.loadtxt(path, delimiter=",", usecols=(ts_col, *xyz_cols))
        else:
            # text file, may have header line
            first = open(path).readline().strip().split()[0]
            skip = 1 if first in {"ts", "tx"} else 0
            data = np.loadtxt(path, skiprows=skip, usecols=(ts_col, *xyz_cols))
    except Exception as e:
        print(f"  load fail {path}: {e}")
        return None
    if len(data) < 100:
        return None
    ts = data[:, 0] * ts_unit_s
    xyz = data[:, 1:4]
    # Drop NaN and ensure monotonic
    keep = np.isfinite(ts) & np.isfinite(xyz).all(axis=1)
    ts, xyz = ts[keep], xyz[keep]
    order = np.argsort(ts)
    ts, xyz = ts[order], xyz[order]
    # Linear interpolation
    out = np.zeros((len(target_ts), 3))
    for k in range(3):
        out[:, k] = np.interp(target_ts, ts, xyz[:, k], left=np.nan, right=np.nan)
    return out


# (label, results-subdir) — every cell has <subdir>/<seq>/pred_poses.txt + gt_poses_matched.txt
CELLS = [
    # TartanVO skipped: no gt_poses_matched.txt; mean ATE 5x worse than DROID/DPVO
    # so oracle would never pick it. Re-add if you want a complete oracle including it.
    # DROID-SLAM
    ("DROID raw",               "droid_slam_mclab"),
    ("DROID + CLAHE",           "droid_slam_mclab_clahe"),
    ("DROID + HE+Denoise",      "droid_slam_mclab_he_denoise"),
    ("DROID + CLAHE+Sharpen",   "droid_slam_mclab_clahe_sharpen"),
    ("DROID + FUnIE-GAN",       "droid_slam_mclab_funiegan"),
    ("DROID + U-Shape",         "droid_slam_mclab_ushape"),
    ("DROID + Semi-UIR",        "droid_slam_mclab_semiuir"),
    # DPVO
    ("DPVO raw",                "dpvo_mclab"),
    ("DPVO + CLAHE",            "dpvo_mclab_clahe"),
    ("DPVO + HE+Denoise",       "dpvo_mclab_he_denoise"),
    ("DPVO + CLAHE+Sharpen",    "dpvo_mclab_clahe_sharpen"),
    ("DPVO + FUnIE-GAN",        "dpvo_mclab_funiegan"),
    ("DPVO + U-Shape",          "dpvo_mclab_ushape"),
    ("DPVO + Semi-UIR",         "dpvo_mclab_semiuir"),
]

SEQS = ["mclab_1", "mclab_2"]
WINDOW = 200  # ~10 s at 20 Hz


def load_xyz(path: Path) -> np.ndarray:
    """Load tx ty tz from a 7-col (tx ty tz qx qy qz qw) file; handles header."""
    data = np.loadtxt(path, skiprows=1) if open(path).readline().strip().split()[0] in {"tx", "ts"} else np.loadtxt(path)
    return data[:, :3] if data.shape[1] >= 3 else data


def per_frame_aligned(pred_path: Path, gt_path: Path):
    """Sim(3) align pred to GT; return (aligned_xyz, gt_xyz, errors, scale). None on failure."""
    try:
        pred = load_xyz(pred_path)
        gt = load_xyz(gt_path)
    except Exception as e:
        print(f"  skip {pred_path}: {e}")
        return None
    n = min(len(pred), len(gt))
    pred, gt = pred[:n], gt[:n]
    if n < 50 or not np.isfinite(pred).all() or not np.isfinite(gt).all():
        return None
    try:
        s, _, _, aligned = umeyama_alignment(pred, gt)
    except Exception:
        return None
    errs = np.linalg.norm(aligned - gt, axis=1)
    return aligned, gt, errs, s


def rmse(arr: np.ndarray) -> float:
    arr = arr[np.isfinite(arr)]
    return float(np.sqrt(np.mean(arr ** 2))) if arr.size else float("nan")


def honest_single_sim3_oracle(raw_by_label: dict, err_mat: np.ndarray,
                              labels: list[str], window: int, gt: np.ndarray):
    """Honest oracle: selector picks the best method per window, but the final
    trajectory is built by integrating that method's RAW position deltas in the
    method's local frame, then a SINGLE Sim(3) is applied at the end. No
    per-segment re-alignment to GT.

    This matches what an online adaptive selector could realistically achieve:
    it knows when to switch, but cannot retroactively rescale each segment.
    """
    M, N = err_mat.shape
    stitched_raw = np.zeros((N, 3))
    cum = np.zeros(3)
    chosen = []
    for start in range(0, N, window):
        end = min(start + window, N)
        block = err_mat[:, start:end]
        win_rmse = np.array([rmse(row) for row in block])
        valid = np.isfinite(win_rmse)
        if not valid.any():
            stitched_raw[start:end] = np.nan
            chosen.append((start, end, "NONE"))
            continue
        best = int(np.argmin(np.where(valid, win_rmse, np.inf)))
        lab = labels[best]
        raw_block = raw_by_label[lab][start:end]      # method's own frame
        deltas = raw_block - raw_block[0]              # within-window deltas
        stitched_raw[start:end] = cum + deltas
        cum = stitched_raw[end - 1]
        chosen.append((start, end, lab))
    # ONE Sim(3) alignment to GT
    valid_mask = np.isfinite(stitched_raw).all(axis=1)
    s, _, _, aligned = umeyama_alignment(stitched_raw[valid_mask], gt[valid_mask])
    full_aligned = np.full_like(stitched_raw, np.nan)
    full_aligned[valid_mask] = aligned
    errs = np.linalg.norm(full_aligned - gt, axis=1)
    # Also SE(3) only (no scale) — even more honest if you want to forbid post-hoc scale
    from src.evaluation.metrics import umeyama_alignment_se3
    _, _, _, se3_aligned = umeyama_alignment_se3(stitched_raw[valid_mask], gt[valid_mask])
    full_se3 = np.full_like(stitched_raw, np.nan)
    full_se3[valid_mask] = se3_aligned
    errs_se3 = np.linalg.norm(full_se3 - gt, axis=1)
    return {
        "stitched_raw": stitched_raw,
        "aligned_sim3": full_aligned,
        "aligned_se3": full_se3,
        "ate_sim3": rmse(errs),
        "ate_se3": rmse(errs_se3),
        "scale": float(s),
        "chosen": chosen,
    }


def per_window_oracle(err_mat: np.ndarray, aligned_stack: np.ndarray,
                      labels: list[str], window: int):
    """err_mat: (M, N) per-frame errors. aligned_stack: (M, N, 3) aligned positions.
    For each window pick row with lowest window-RMSE; stitch positions and errors."""
    M, N = err_mat.shape
    stitched_err = np.empty(N)
    stitched_pos = np.empty((N, 3))
    chosen = []
    for start in range(0, N, window):
        end = min(start + window, N)
        block = err_mat[:, start:end]
        win_rmse = np.array([rmse(row) for row in block])
        valid = np.isfinite(win_rmse)
        if not valid.any():
            stitched_err[start:end] = np.nan
            stitched_pos[start:end] = np.nan
            chosen.append((start, end, "NONE"))
            continue
        masked = np.where(valid, win_rmse, np.inf)
        best = int(np.argmin(masked))
        stitched_err[start:end] = block[best]
        stitched_pos[start:end] = aligned_stack[best, start:end]
        chosen.append((start, end, labels[best]))
    return rmse(stitched_err), stitched_pos, chosen


def errors_with_fixed_scale(pred_xyz: np.ndarray, gt_xyz: np.ndarray, scale: float):
    """Apply a FIXED scale (from cross-seq calibration), then SE(3) Umeyama (R,t only)."""
    from src.evaluation.metrics import umeyama_alignment_se3
    n = min(len(pred_xyz), len(gt_xyz))
    pred = pred_xyz[:n] * scale
    gt = gt_xyz[:n]
    keep = np.isfinite(pred).all(axis=1) & np.isfinite(gt).all(axis=1)
    if keep.sum() < 100:
        return None
    _, _, _, aligned = umeyama_alignment_se3(pred[keep], gt[keep])
    errs = np.full(n, np.nan)
    errs[keep] = np.linalg.norm(aligned - gt[keep], axis=1)
    return errs


def cross_sequence_oracle(per_label_by_seq: dict, raw_by_seq: dict, gt_by_seq: dict,
                          window: int, calib_seq: str, deploy_seq: str):
    """Calibrate per-method scale on calib_seq; deploy on deploy_seq.
    Returns dict with per-method transferred ATEs, best single, per-window oracle.
    """
    transferred_errs = {}
    transferred_ate = {}
    for label, info in per_label_by_seq[calib_seq].items():
        if label not in per_label_by_seq[deploy_seq]:
            continue
        s_calib = info["scale"]
        if not np.isfinite(s_calib) or s_calib < 0.01:
            continue
        pred_deploy = raw_by_seq[deploy_seq][label]
        gt_deploy = gt_by_seq[deploy_seq]
        e = errors_with_fixed_scale(pred_deploy, gt_deploy, s_calib)
        if e is None:
            continue
        transferred_errs[label] = e
        transferred_ate[label] = rmse(e)

    if not transferred_ate:
        return None

    labels = list(transferred_errs.keys())
    N = max(len(e) for e in transferred_errs.values())
    err_mat = np.full((len(labels), N), np.nan)
    for i, lab in enumerate(labels):
        err_mat[i, :len(transferred_errs[lab])] = transferred_errs[lab]

    best_label = min(transferred_ate, key=transferred_ate.get)
    best_ate = transferred_ate[best_label]

    # Per-window oracle on transferred errors
    M, _N = err_mat.shape
    stitched = np.empty(N)
    chosen = []
    for start in range(0, N, window):
        end = min(start + window, N)
        block = err_mat[:, start:end]
        win_rmse = np.array([rmse(row) for row in block])
        valid = np.isfinite(win_rmse)
        if not valid.any():
            stitched[start:end] = np.nan
            chosen.append((start, end, "NONE"))
            continue
        best = int(np.argmin(np.where(valid, win_rmse, np.inf)))
        stitched[start:end] = block[best]
        chosen.append((start, end, labels[best]))
    oracle_pw = rmse(stitched)
    oracle_pf = rmse(np.nanmin(err_mat, axis=0))

    from collections import Counter
    share = Counter(c[2] for c in chosen)

    return {
        "calib_seq": calib_seq, "deploy_seq": deploy_seq,
        "per_method_ate_transferred": transferred_ate,
        "best_single_label": best_label, "best_single_ate": best_ate,
        "per_window_oracle_ate": oracle_pw,
        "per_frame_oracle_ate": oracle_pf,
        "window_share": dict(share),
    }


def main():
    import matplotlib.pyplot as plt
    from src.evaluation.metrics import umeyama_alignment_se3
    results = {}
    out_dir = ROOT / "results" / "oracle"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = ROOT / "paper_assets" / "figures" / "presentation"
    fig_dir.mkdir(parents=True, exist_ok=True)
    per_label_by_seq = {}
    raw_by_seq = {}
    gt_by_seq = {}
    for seq in SEQS:
        print(f"\n=== {seq} ===")
        per_label = {}
        gt_ref = None
        for label, subdir in CELLS:
            pred = ROOT / "results" / subdir / seq / "pred_poses.txt"
            gt = ROOT / "results" / subdir / seq / "gt_poses_matched.txt"
            if not pred.exists() or not gt.exists():
                continue
            out = per_frame_aligned(pred, gt)
            if out is None:
                continue
            aligned, gt_xyz, errs, scale = out
            # also load raw (unaligned) positions for the honest oracle
            raw = load_xyz(ROOT / "results" / subdir / seq / "pred_poses.txt")[:len(errs)]
            per_label[label] = {"aligned": aligned, "errs": errs, "scale": scale, "raw": raw}
            gt_ref = gt_xyz
            print(f"  {label:30s} ATE={rmse(errs):.4f}  scale={scale:.3f}  N={len(errs)}")

        # Get matched camera timestamps for VIO resampling
        target_ts, gt_matched = matched_camera_timestamps(seq)
        N_target = len(target_ts)
        # Sanity: VO methods use this N already
        assert abs(N_target - len(gt_ref)) < 50, f"GT-match mismatch: VO={len(gt_ref)} re-matched={N_target}"

        # Load VIOs, resample to target_ts
        for label, subdir, fname, ts_col, xyz_cols, ts_unit in VIO_CELLS:
            p = ROOT / "results" / subdir / seq / fname
            xyz = load_vio_resampled(p, ts_col, xyz_cols, ts_unit, target_ts)
            if xyz is None:
                print(f"  VIO missing: {label}")
                continue
            valid = np.isfinite(xyz).all(axis=1)
            if valid.sum() < 100:
                print(f"  VIO unusable (no overlap): {label}")
                continue
            # Trim to overlapping region only (interp returned NaN outside VIO time range)
            xyz_v = xyz[valid][:len(gt_matched[valid])]
            gt_v = gt_matched[valid][:len(xyz_v)]
            try:
                s, _, _, aligned = umeyama_alignment(xyz_v, gt_v)
            except Exception:
                continue
            # Re-expand to full N with NaNs where VIO didn't cover
            aligned_full = np.full((N_target, 3), np.nan)
            errs_full = np.full(N_target, np.nan)
            aligned_full[valid] = aligned
            errs_full[valid] = np.linalg.norm(aligned - gt_v, axis=1)
            per_label[label] = {
                "aligned": aligned_full, "errs": errs_full, "scale": float(s),
                "raw": xyz,  # NaN-padded raw
            }
            print(f"  {label:30s} ATE={rmse(errs_full):.4f}  scale={s:.3f}  N_valid={valid.sum()}/{N_target}")

        # Rebuild labels list after adding VIOs
        labels = list(per_label.keys())
        M = len(labels)
        N = min(len(per_label[l]["errs"]) for l in labels)
        gt_ref = gt_ref[:N] if len(gt_ref) >= N else gt_matched[:N]
        err_mat = np.stack([per_label[l]["errs"][:N] for l in labels])
        aligned_stack = np.stack([per_label[l]["aligned"][:N] for l in labels])

        per_method_ate = {lab: rmse(err_mat[i]) for i, lab in enumerate(labels)}
        best_label = min(per_method_ate, key=per_method_ate.get)
        best_ate = per_method_ate[best_label]

        # Per-frame oracle (positions: pick aligned position from winning method per frame)
        winner_pf = np.argmin(err_mat, axis=0)
        oracle_pf_pos = aligned_stack[winner_pf, np.arange(N)]
        oracle_pf = np.linalg.norm(oracle_pf_pos - gt_ref, axis=1)
        oracle_pf_ate = rmse(oracle_pf)

        # Per-window oracle (generous: per-method retroactive Sim(3))
        oracle_pw_ate, oracle_pw_pos, chosen = per_window_oracle(
            err_mat, aligned_stack, labels, WINDOW)

        # HONEST oracle: same selector choice, but stitch raw deltas + ONE global Sim(3)
        raw_by_label = {lab: per_label[lab]["raw"][:N] for lab in labels}
        honest = honest_single_sim3_oracle(raw_by_label, err_mat, labels, WINDOW, gt_ref)

        # HONEST + metric-only filter: restrict candidates to methods with scale in [0.7, 1.5]
        SCALE_LO, SCALE_HI = 0.7, 1.5
        metric_labels = [l for l in labels if SCALE_LO <= per_label[l]["scale"] <= SCALE_HI]
        if metric_labels:
            metric_idx = [labels.index(l) for l in metric_labels]
            err_mat_metric = err_mat[metric_idx]
            raw_by_metric = {l: raw_by_label[l] for l in metric_labels}
            honest_m = honest_single_sim3_oracle(raw_by_metric, err_mat_metric,
                                                 metric_labels, WINDOW, gt_ref)
            best_metric_label = min(metric_labels, key=lambda l: per_method_ate[l])
            best_metric_ate = per_method_ate[best_metric_label]
        else:
            honest_m = None
            best_metric_ate = float("nan")
            best_metric_label = None

        # Scale check: re-Umeyama the stitched per-window oracle vs GT (Sim3)
        s_pw, _, _, _ = umeyama_alignment(oracle_pw_pos, gt_ref)
        # SE3 (no scale freedom) re-ATE — realistic deployment number
        _, _, _, se3_aligned = umeyama_alignment_se3(oracle_pw_pos, gt_ref)
        oracle_pw_se3_ate = rmse(np.linalg.norm(se3_aligned - gt_ref, axis=1))

        # Save oracle trajectories
        np.savetxt(out_dir / f"oracle_per_window_{seq}.txt",
                   np.column_stack([oracle_pw_pos, gt_ref]),
                   header="oracle_x oracle_y oracle_z gt_x gt_y gt_z", comments="")
        np.savetxt(out_dir / f"oracle_per_frame_{seq}.txt",
                   np.column_stack([oracle_pf_pos, gt_ref]),
                   header="oracle_x oracle_y oracle_z gt_x gt_y gt_z", comments="")
        np.savetxt(out_dir / f"oracle_honest_single_sim3_{seq}.txt",
                   np.column_stack([honest["aligned_sim3"], gt_ref]),
                   header="oracle_x oracle_y oracle_z gt_x gt_y gt_z", comments="")

        # Plot: top-down (XY) trajectory comparison
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
        # Left: top-down
        ax = axes[0]
        ax.plot(gt_ref[:, 0], gt_ref[:, 1], "k-", lw=1.5, label="Ground truth")
        ax.plot(oracle_pw_pos[:, 0], oracle_pw_pos[:, 1], "r-", lw=1.0,
                label=f"Per-window oracle (ATE {oracle_pw_ate:.3f} m)", alpha=0.85)
        ax.plot(oracle_pf_pos[:, 0], oracle_pf_pos[:, 1], "b:", lw=0.7,
                label=f"Per-frame oracle (ATE {oracle_pf_ate:.3f} m)", alpha=0.6)
        ax.plot(honest["aligned_sim3"][:, 0], honest["aligned_sim3"][:, 1], "m-", lw=1.1,
                label=f"Honest single-Sim(3) oracle (ATE {honest['ate_sim3']:.3f} m, s={honest['scale']:.3f})", alpha=0.9)
        best_aligned = per_label[best_label]["aligned"][:N]
        ax.plot(best_aligned[:, 0], best_aligned[:, 1], "g--", lw=0.8,
                label=f"Best single: {best_label} ({best_ate:.3f} m)", alpha=0.7)
        ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]")
        ax.set_title(f"{seq} - top-down trajectory")
        ax.legend(fontsize=8, loc="best")
        ax.axis("equal"); ax.grid(alpha=0.3)
        # Right: depth (Z) over frame index
        ax = axes[1]
        ax.plot(gt_ref[:, 2], "k-", lw=1.5, label="GT Z")
        ax.plot(oracle_pw_pos[:, 2], "r-", lw=0.8, label="Oracle Z (per-window)")
        ax.plot(best_aligned[:, 2], "g--", lw=0.7, label=f"Best single Z", alpha=0.7)
        ax.set_xlabel("Frame index"); ax.set_ylabel("Z [m]")
        ax.set_title(f"{seq} - depth profile")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
        fig.tight_layout()
        plot_path = fig_dir / f"oracle_{seq}_trajectory.png"
        fig.savefig(plot_path, dpi=130); plt.close(fig)
        print(f"  -> wrote {plot_path}")

        # Stash for cross-sequence pass
        per_label_by_seq[seq] = {l: {"scale": per_label[l]["scale"]} for l in labels}
        raw_by_seq[seq] = {l: per_label[l]["raw"] for l in labels}
        gt_by_seq[seq] = gt_ref

        results[seq] = {
            "best_single": (best_label, best_ate),
            "per_window_oracle_ate_sim3": oracle_pw_ate,
            "per_window_oracle_ate_se3": oracle_pw_se3_ate,
            "per_window_residual_scale_sim3": float(s_pw),
            "per_frame_oracle_ate_sim3": oracle_pf_ate,
            "honest_single_sim3_ate": honest["ate_sim3"],
            "honest_single_sim3_scale": honest["scale"],
            "honest_se3_ate": honest["ate_se3"],
            "honest_metric_only_ate": honest_m["ate_sim3"] if honest_m else None,
            "honest_metric_only_scale": honest_m["scale"] if honest_m else None,
            "honest_metric_only_se3_ate": honest_m["ate_se3"] if honest_m else None,
            "metric_candidates": metric_labels,
            "best_metric_single": (best_metric_label, best_metric_ate),
            "per_method_ate": per_method_ate,
            "per_method_scale": {lab: per_label[lab]["scale"] for lab in labels},
            "window_chosen": chosen,
        }

        print(f"\n  BEST SINGLE METHOD   : {best_label} -> ATE {best_ate:.4f} m  scale={per_label[best_label]['scale']:.3f}")
        print(f"  PER-WINDOW ORACLE Sim3: ATE {oracle_pw_ate:.4f} m  residual scale={s_pw:.3f}  "
              f"({100*(best_ate - oracle_pw_ate)/best_ate:+.1f}% vs best single)")
        print(f"  PER-WINDOW ORACLE SE3 : ATE {oracle_pw_se3_ate:.4f} m  (no scale re-fit)")
        print(f"  PER-FRAME ORACLE   Sim3: ATE {oracle_pf_ate:.4f} m  "
              f"({100*(best_ate - oracle_pf_ate)/best_ate:+.1f}% vs best single)")
        print(f"  --- HONEST single-Sim(3) (no per-segment leakage) ---")
        print(f"  ATE Sim3: {honest['ate_sim3']:.4f} m  "
              f"scale={honest['scale']:.3f}  "
              f"({100*(best_ate - honest['ate_sim3'])/best_ate:+.1f}% vs best single)")
        print(f"  ATE SE3 : {honest['ate_se3']:.4f} m  (no post-hoc scale)")
        if honest_m is not None:
            print(f"  --- HONEST + METRIC-ONLY filter (scale in [{SCALE_LO},{SCALE_HI}], "
                  f"{len(metric_labels)} of {len(labels)} candidates) ---")
            print(f"  Best metric single: {best_metric_label} -> ATE {best_metric_ate:.4f} m")
            print(f"  ATE Sim3: {honest_m['ate_sim3']:.4f} m  scale={honest_m['scale']:.3f}  "
                  f"({100*(best_metric_ate - honest_m['ate_sim3'])/best_metric_ate:+.1f}% vs best metric single)")
            print(f"  ATE SE3 : {honest_m['ate_se3']:.4f} m")

        # Distribution of chosen methods (per-window)
        from collections import Counter
        share = Counter(c[2] for c in chosen)
        total = sum(share.values())
        print(f"  Per-window method share:")
        for lab, cnt in share.most_common():
            print(f"    {lab:30s} {100*cnt/total:5.1f}%")

    # Mean across sequences
    print("\n=== MEAN ACROSS SEQUENCES ===")
    bs = np.mean([results[s]["best_single"][1] for s in SEQS])
    pw = np.mean([results[s]["per_window_oracle_ate_sim3"] for s in SEQS])
    pf = np.mean([results[s]["per_frame_oracle_ate_sim3"] for s in SEQS])
    print(f"  Best single   (mean):  {bs:.4f} m")
    print(f"  Per-window oracle (leaky):  {pw:.4f} m  ({100*(bs-pw)/bs:+.1f}%)")
    print(f"  Per-frame oracle  (leaky):  {pf:.4f} m  ({100*(bs-pf)/bs:+.1f}%)")
    hs = np.mean([results[s]["honest_single_sim3_ate"] for s in SEQS])
    hse3 = np.mean([results[s]["honest_se3_ate"] for s in SEQS])
    print(f"  HONEST single-Sim(3):       {hs:.4f} m  ({100*(bs-hs)/bs:+.1f}%)")
    print(f"  HONEST SE(3) (no scale):    {hse3:.4f} m  ({100*(bs-hse3)/bs:+.1f}%)")
    if all(results[s]["honest_metric_only_ate"] is not None for s in SEQS):
        hm = np.mean([results[s]["honest_metric_only_ate"] for s in SEQS])
        bms = np.mean([results[s]["best_metric_single"][1] for s in SEQS])
        print(f"  HONEST metric-only Sim3:    {hm:.4f} m  ({100*(bms-hm)/bms:+.1f}% vs best metric single {bms:.4f})")

    # =====================================================================
    # CROSS-SEQUENCE VALIDATION: calibrate on A, deploy on B
    # =====================================================================
    print("\n" + "="*65)
    print("CROSS-SEQUENCE VALIDATION (calibrate on A, deploy on B)")
    print("="*65)
    cross = {}
    for calib_seq, deploy_seq in [("mclab_1", "mclab_2"), ("mclab_2", "mclab_1")]:
        out_cs = cross_sequence_oracle(per_label_by_seq, raw_by_seq, gt_by_seq,
                                       WINDOW, calib_seq, deploy_seq)
        if out_cs is None:
            continue
        cross[f"{calib_seq}_to_{deploy_seq}"] = out_cs

        print(f"\n--- Calibrate {calib_seq} -> Deploy {deploy_seq} ---")
        # Print top transferred ATEs
        sorted_methods = sorted(out_cs["per_method_ate_transferred"].items(), key=lambda kv: kv[1])
        print(f"  Top-5 transferred best single methods on {deploy_seq}:")
        for lab, ate in sorted_methods[:5]:
            same_seq_ate = results[deploy_seq]["per_method_ate"].get(lab, float("nan"))
            print(f"    {lab:32s} transferred={ate:.4f}  same-seq={same_seq_ate:.4f}")
        print(f"  BEST SINGLE TRANSFERRED: {out_cs['best_single_label']} -> {out_cs['best_single_ate']:.4f} m")
        # Same-seq baseline for comparison
        same_seq_best = results[deploy_seq]["best_single"][1]
        print(f"  (Same-seq best single on {deploy_seq}: {same_seq_best:.4f} m)")
        print(f"  PER-WINDOW ORACLE (transferred): {out_cs['per_window_oracle_ate']:.4f} m  "
              f"({100*(out_cs['best_single_ate'] - out_cs['per_window_oracle_ate'])/out_cs['best_single_ate']:+.1f}%)")
        print(f"  PER-FRAME ORACLE  (transferred): {out_cs['per_frame_oracle_ate']:.4f} m")
        # Same-seq oracle for comparison
        same_seq_pw = results[deploy_seq]["per_window_oracle_ate_sim3"]
        print(f"  (Same-seq per-window oracle on {deploy_seq}: {same_seq_pw:.4f} m)")

    # Cross-seq summary
    if len(cross) == 2:
        print("\n--- CROSS-SEQUENCE MEAN ---")
        bs_cs = np.mean([cross[k]["best_single_ate"] for k in cross])
        pw_cs = np.mean([cross[k]["per_window_oracle_ate"] for k in cross])
        pf_cs = np.mean([cross[k]["per_frame_oracle_ate"] for k in cross])
        bs_ss = np.mean([results[s]["best_single"][1] for s in SEQS])
        pw_ss = np.mean([results[s]["per_window_oracle_ate_sim3"] for s in SEQS])
        print(f"  Best single (transferred mean):   {bs_cs:.4f} m   (same-seq: {bs_ss:.4f})")
        print(f"  Per-window oracle (transferred):  {pw_cs:.4f} m   (same-seq: {pw_ss:.4f})")
        print(f"  Per-frame  oracle (transferred):  {pf_cs:.4f} m")
        print(f"  Adaptive gain over best single (transferred):  "
              f"{100*(bs_cs - pw_cs)/bs_cs:+.1f}% per-window, "
              f"{100*(bs_cs - pf_cs)/bs_cs:+.1f}% per-frame")

    out = ROOT / "results" / "oracle_bound.json"
    payload = {
        "per_sequence": {s: {k: (v if not isinstance(v, np.ndarray) else v.tolist())
                             for k, v in r.items() if k != "window_chosen"}
                         for s, r in results.items()},
        "cross_sequence": cross,
    }
    with open(out, "w") as f:
        json.dump(payload, f, indent=2, default=str)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
