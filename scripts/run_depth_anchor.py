"""Driver for depth-anchored fusion experiments (exp_120-125).

Runs barometer-Z + optional gyro-yaw correction on TartanVO/DPVO/DROID-SLAM
× mclab_1/mclab_2 and emits trajectory plots, metrics, and experiment_log entries.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.fusion.io import load_vo_trajectory, load_imu_csv, load_groundtruth_tum
from src.fusion.imu_init import init_from_imu
from src.fusion.depth_anchor import fuse_depth_anchor
from src.evaluation.metrics import compute_ate
from src.utils.paths import ntnu_seq_dir

VO_RESULT_PATHS = {
    "tartanvo":   "results/tartanvo_mclab_undistorted/{seq}/pred_poses.txt",
    "dpvo":       "results/dpvo_mclab/{seq}/pred_poses.txt",
    "droid":      "results/droid_slam_mclab/{seq}/pred_poses.txt",
    "tartanvo_sf": "results/tartanvo_sf_mclab_raw/{seq}/pred_poses.txt",   # scale-free re-run (exp_190)
}

# exp_id -> (vo_name, yaw_correct)            [LEGACY: z of the VO's own frame overwritten; gain fitted to pGT]
# exp_id -> (vo_name, yaw_correct, "corrected", vo_frame)   [gravity-aligned via IMU, nominal gain, no pGT]
EXP_CONFIGS = {
    "exp_120": ("tartanvo", False),
    "exp_121": ("tartanvo", True),
    "exp_122": ("dpvo",     False),
    "exp_123": ("dpvo",     True),
    "exp_124": ("droid",    False),
    "exp_125": ("droid",    True),
    "exp_197": ("tartanvo_sf", False, "corrected", "ned"),   # TartanVO scale-free, gravity-aligned, no pGT
    "exp_198": ("dpvo",        False, "corrected", "cv"),
    "exp_199": ("droid",       False, "corrected", "cv"),
}

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = PROJECT_ROOT / "results" / "depth_anchor"
OUT_ROOT.mkdir(parents=True, exist_ok=True)


def gt_z_at_timestamps(seq: str, ts: np.ndarray) -> np.ndarray:
    gt = load_groundtruth_tum(seq)
    from scipy.interpolate import interp1d
    f = interp1d(gt[:, 0], gt[:, 3], kind="linear",
                 bounds_error=False, fill_value=np.nan)
    return f(ts)


def match_to_gt(fused_tum, gt_tum, max_dt=0.05):
    gt_ts = gt_tum[:, 0]
    pp, gp = [], []
    for i, t in enumerate(fused_tum[:, 0]):
        idx = int(np.argmin(np.abs(gt_ts - t)))
        if abs(gt_ts[idx] - t) < max_dt:
            pp.append(fused_tum[i, 1:4])
            gp.append(gt_tum[idx, 1:4])
    return np.array(pp), np.array(gp)


def plot_trajectory(seq, vo_name, yaw_corr, fused_tum, raw_pos, gt_pos, out_png,
                     baseline_ate, fused_ate):
    from src.evaluation.metrics import umeyama_alignment
    s_b, R_b, t_b, raw_aligned = umeyama_alignment(raw_pos, gt_pos)
    fused_pos = fused_tum[:, 1:4]
    pp, gp = match_to_gt(fused_tum, np.column_stack([fused_tum[:, 0], gt_pos]))
    s_f, R_f, t_f, fused_aligned = umeyama_alignment(fused_pos[:len(gt_pos)], gt_pos)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    axes[0].plot(gt_pos[:, 0], gt_pos[:, 1], "b-", lw=1.5, label="GT")
    axes[0].plot(raw_aligned[:, 0], raw_aligned[:, 1], "r--", lw=1, label=f"{vo_name} raw")
    axes[0].plot(fused_aligned[:, 0], fused_aligned[:, 1], "g-", lw=1, label="Fused")
    axes[0].set(title="Top-down (XY)", xlabel="X (m)", ylabel="Y (m)")
    axes[0].legend(fontsize=8); axes[0].set_aspect("equal"); axes[0].grid(True, alpha=0.3)

    axes[1].plot(gt_pos[:, 0], gt_pos[:, 2], "b-", lw=1.5, label="GT")
    axes[1].plot(raw_aligned[:, 0], raw_aligned[:, 2], "r--", lw=1, label=f"{vo_name} raw")
    axes[1].plot(fused_aligned[:, 0], fused_aligned[:, 2], "g-", lw=1, label="Fused")
    axes[1].set(title="Side (XZ)", xlabel="X (m)", ylabel="Z (m)")
    axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.3)

    t_rel = fused_tum[:len(gt_pos), 0] - fused_tum[0, 0]
    axes[2].plot(t_rel, gt_pos[:, 2], "b-", lw=1.5, label="GT Z")
    axes[2].plot(t_rel, raw_aligned[:, 2], "r--", lw=1, label=f"{vo_name} Z")
    axes[2].plot(t_rel, fused_aligned[:, 2], "g-", lw=1, label="Fused Z")
    axes[2].set(title="Z over time", xlabel="t (s)", ylabel="Z (m)")
    axes[2].legend(fontsize=8); axes[2].grid(True, alpha=0.3)

    yaw_tag = "+yaw" if yaw_corr else ""
    fig.suptitle(f"{vo_name}{yaw_tag} on {seq} -- depth-anchored fusion\n"
                 f"ATE Sim3: {baseline_ate:.3f}m -> {fused_ate:.3f}m  "
                 f"(delta = {baseline_ate-fused_ate:+.3f}m)", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close()


def run_one(vo_name: str, seq: str, yaw_corr: bool, exp_id: str, mode: str = "legacy", vo_frame: str = "cv") -> dict:
    vo_path = VO_RESULT_PATHS[vo_name].format(seq=seq)
    vo = load_vo_trajectory(vo_path, seq)
    imu = load_imu_csv(ntnu_seq_dir(seq) / "imu_alphasense.csv")
    init = init_from_imu(imu, window_s=2.0)

    if mode == "corrected":
        # gravity-aligned frame from the IMU, nominal barometer gain, NO reference data
        res = fuse_depth_anchor(vo, ntnu_seq_dir(seq) / "barometer.csv",
                                 imu=imu, init=init, gt_z_at_vo=None,
                                 yaw_correct=yaw_corr, yaw_window_frames=200,
                                 gravity_align=True, vo_frame=vo_frame)
    else:
        # LEGACY (exp_120-125): GT Z for slope calibration (per exp_004a protocol); wrong axis for cv-frame VO
        gt_z = gt_z_at_timestamps(seq, vo.timestamps)
        res = fuse_depth_anchor(vo, ntnu_seq_dir(seq) / "barometer.csv",
                                 imu=imu, init=init, gt_z_at_vo=gt_z,
                                 yaw_correct=yaw_corr, yaw_window_frames=200)
    fused = res.fused_tum

    gt = load_groundtruth_tum(seq)
    pp, gp = match_to_gt(fused, gt)
    if len(pp) == 0:
        raise RuntimeError(f"No GT matches for {seq}")
    raw_pp, raw_gp = match_to_gt(
        np.column_stack([vo.timestamps, vo.poses[:, 0:3], vo.poses[:, 3:7]]),
        gt,
    )
    ate_baseline = compute_ate(raw_pp, raw_gp, align="sim3")
    ate_fused_sim3 = compute_ate(pp, gp, align="sim3")
    ate_fused_se3 = compute_ate(pp, gp, align="se3")

    out_dir = OUT_ROOT / exp_id
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(out_dir / f"{seq}_fused.tum", fused,
               fmt=["%.9f"] + ["%.6f"] * 7)
    plot_trajectory(seq, vo_name, yaw_corr, fused, raw_pp, raw_gp,
                    out_dir / f"{seq}_trajectory.png",
                    ate_baseline["rmse"], ate_fused_sim3["rmse"])

    return {
        "exp_id": exp_id, "seq": seq, "vo": vo_name, "yaw_correct": yaw_corr, "mode": mode, "vo_frame": vo_frame,
        "baro_slope": res.baro_slope,
        "n_frames": int(len(pp)),
        "ate_baseline_sim3": float(ate_baseline["rmse"]),
        "scale_baseline": float(ate_baseline.get("scale", float("nan"))),
        "ate_fused_sim3": float(ate_fused_sim3["rmse"]),
        "ate_fused_se3": float(ate_fused_se3["rmse"]),
        "scale_fused": float(ate_fused_sim3.get("scale", float("nan"))),
        "delta_ate_sim3": float(ate_baseline["rmse"] - ate_fused_sim3["rmse"]),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--all", action="store_true")
    p.add_argument("--exp-id", choices=list(EXP_CONFIGS.keys()))
    p.add_argument("--seq", choices=["mclab_1", "mclab_2", "all"], default="all")
    args = p.parse_args()

    seqs = ["mclab_1", "mclab_2"] if args.seq == "all" else [args.seq]
    exp_ids = list(EXP_CONFIGS.keys()) if args.all else [args.exp_id]
    if args.exp_id is None and not args.all:
        p.error("Provide --exp-id or --all")

    all_metrics = []
    for exp_id in exp_ids:
        cfg = EXP_CONFIGS[exp_id]
        vo_name, yaw_corr = cfg[0], cfg[1]
        mode = cfg[2] if len(cfg) > 2 else "legacy"
        vo_frame = cfg[3] if len(cfg) > 3 else "cv"
        try:
            (Path(VO_RESULT_PATHS[vo_name].format(seq="mclab_1"))).exists()
        except Exception:
            pass
        for seq in seqs:
            try:
                r = run_one(vo_name, seq, yaw_corr, exp_id, mode=mode, vo_frame=vo_frame)
                all_metrics.append(r)
                print(f"[{exp_id}] {vo_name:9s} {seq}  yaw={yaw_corr}  "
                      f"baseline={r['ate_baseline_sim3']:.3f}m  "
                      f"fused_Sim3={r['ate_fused_sim3']:.3f}m  "
                      f"fused_SE3={r['ate_fused_se3']:.3f}m  "
                      f"delta={r['delta_ate_sim3']:+.3f}m")
            except FileNotFoundError as e:
                print(f"[{exp_id}] {vo_name} {seq}: SKIP ({e})")
            except Exception as e:
                print(f"[{exp_id}] {vo_name} {seq}: ERROR {e}")

    summary_path = OUT_ROOT / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nSummary written: {summary_path}")


if __name__ == "__main__":
    main()
