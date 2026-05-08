"""Generate the 4 figures used by paper_assets/stage5_imu_fusion.md.

Outputs PNGs into paper_assets/figures/stage5/.
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.fusion.io import load_vo_trajectory, load_imu_csv, load_groundtruth_tum
from src.fusion.imu_init import init_from_imu
from src.fusion.imu_scale import estimate_scale
from src.utils.paths import ntnu_seq_dir

OUT = Path(__file__).resolve().parents[1] / "paper_assets" / "figures" / "stage5"
OUT.mkdir(parents=True, exist_ok=True)


def fig_gravity_vector():
    imu = load_imu_csv(ntnu_seq_dir("mclab_1") / "imu_alphasense.csv")
    init = init_from_imu(imu, window_s=2.0)
    g = init.g_world
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    bars = ax.bar(["X", "Y", "Z"], g, color=["#cccccc", "#1f77b4", "#ff7f0e"])
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_ylabel(r"$g_\text{world}$ component (m/s$^2$)")
    ax.set_title(r"Gravity vector in world frame (camera at $t{=}0$)"
                 "\nfrom Kalibr $T_{cam,imu}$ + stationary-window mean accel")
    for b, v in zip(bars, g):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.3 if v >= 0 else -0.6),
                f"{v:.2f}", ha="center", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "gravity_world_frame.png", dpi=130)
    plt.close(fig)
    print(f"saved {OUT/'gravity_world_frame.png'}")


def fig_riekf_drift():
    # Hard-coded from session measurements (post-gravity-fix)
    Ns = np.array([100, 200, 400, 800, 1600])
    se3 = np.array([0.0155, 0.0846, 0.1705, 1.0365, 4.6957])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(Ns, se3, "o-", color="#d62728", lw=2, ms=7, label="RI-EKF SE(3) ATE")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.axhline(0.005, color="k", ls="--", lw=1, label="Raw VO baseline (Sim3, ref)")
    ax.set_xlabel("VO frames integrated $N$")
    ax.set_ylabel("SE(3) ATE RMSE (m)")
    ax.set_title("RI-EKF drift accelerates monotonically with sequence length\n"
                 "(TartanVO + Alphasense, mclab\\_1)")
    ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "riekf_drift_vs_length.png", dpi=130)
    plt.close(fig)
    print(f"saved {OUT/'riekf_drift_vs_length.png'}")


def fig_imu_scale_histogram():
    vo = load_vo_trajectory("results/tartanvo_mclab_undistorted/mclab_1/pred_poses.txt", "mclab_1")
    imu = load_imu_csv(ntnu_seq_dir("mclab_1") / "imu_alphasense.csv")
    init = init_from_imu(imu, window_s=2.0)
    res = estimate_scale(vo, imu, init, window_frames=20, stride=5,
                          huber_outlier_frac=0.0)  # show full distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(res.scales_per_window, bins=80, color="#2ca02c",
            edgecolor="black", alpha=0.75)
    ax.axvline(np.median(res.scales_per_window), color="red", ls="--", lw=2,
               label=f"median = {np.median(res.scales_per_window):.3f}")
    ax.axvline(1.0, color="black", ls=":", lw=1, label="ideal (s=1)")
    ax.set_xlim(0, 3.5)
    ax.set_xlabel(r"per-window scale ratio $\hat s_k = \|\Delta p_\text{IMU}\| / \|\Delta p_\text{VO}\|$")
    ax.set_ylabel("# windows")
    ax.set_title(r"Direct IMU scale estimator: heavy lower tail from $v\!=\!0$ assumption"
                 "\n(TartanVO+Alphasense, mclab\\_1, 1\\,s windows)")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "imu_scale_histogram.png", dpi=130)
    plt.close(fig)
    print(f"saved {OUT/'imu_scale_histogram.png'}")


def fig_motion_profile():
    gt = load_groundtruth_tum("mclab_1")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(gt[:, 1], gt[:, 2], lw=1, color="#1f77b4")
    axes[0].set(xlabel="X (m)", ylabel="Y (m)", title="MCLab\\_1 top-down trajectory (GT)")
    axes[0].set_aspect("equal"); axes[0].grid(True, alpha=0.3)

    t_rel = gt[:, 0] - gt[0, 0]
    axes[1].plot(t_rel, gt[:, 3], lw=1, color="#d62728")
    axes[1].set(xlabel="t (s)", ylabel="Z (m)",
                title="MCLab\\_1 depth profile -- depth-keeping motion\n"
                      r"$\Delta z \ll \Delta(x,y)$  (planar, violates Martinelli observability)")
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "motion_profile_mclab1.png", dpi=130)
    plt.close(fig)
    print(f"saved {OUT/'motion_profile_mclab1.png'}")


def fig_depth_anchor_results():
    """Bar chart: baseline vs fused Sim3 ATE for the 6 configs."""
    import json
    summary = json.load(open(Path(__file__).resolve().parents[1] / "results" / "depth_anchor" / "summary.json"))
    rows = []
    for r in summary:
        label = f"{r['vo']}\n{r['seq']}"
        rows.append((label, r['yaw_correct'], r['ate_baseline_sim3'], r['ate_fused_sim3']))

    # Z-only group
    z_rows = [r for r in rows if not r[1]]
    yaw_rows = [r for r in rows if r[1]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)

    for ax, group, title in [(axes[0], z_rows, "Z-only fusion (exp\\_120/122/124)"),
                              (axes[1], yaw_rows, "Z + yaw-correct (exp\\_121/123/125)")]:
        labels = [r[0] for r in group]
        base = [r[2] for r in group]
        fused = [r[3] for r in group]
        x = np.arange(len(labels))
        w = 0.35
        ax.bar(x - w/2, base, w, label="raw VO", color="#aec7e8")
        ax.bar(x + w/2, fused, w, label="fused", color="#2ca02c")
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("Sim(3) ATE RMSE (m)")
        ax.set_title(title); ax.grid(axis="y", alpha=0.3); ax.legend()
    fig.suptitle("Depth-anchored fusion: helps TartanVO (poor scale), hurts DPVO/DROID (good scale)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "depth_anchor_results.png", dpi=130)
    plt.close(fig)
    print(f"saved {OUT/'depth_anchor_results.png'}")


if __name__ == "__main__":
    fig_gravity_vector()
    fig_riekf_drift()
    fig_imu_scale_histogram()
    fig_motion_profile()
    fig_depth_anchor_results()
