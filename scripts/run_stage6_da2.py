"""Stage 6 driver: Depth Anything V2 as scale anchor for monocular VO (exp_140+).

Requires DA-V2 depth CSVs to be pre-computed by run_da2_inference.py.

Usage:
    # exp_140: TartanVO + global DA-V2 scale, mclab_1 only
    python scripts/run_stage6_da2.py --exp-id exp_140

    # Full sweep
    python scripts/run_stage6_da2.py --all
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

from src.fusion.io import load_vo_trajectory, load_groundtruth_tum
from src.fusion.depth_foundation import load_da2_depths, estimate_scale_da2, apply_scale_da2
from src.evaluation.metrics import compute_ate, umeyama_alignment
from src.utils.paths import ntnu_seq_dir

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DA2_DEPTHS_ROOT = PROJECT_ROOT / "results" / "depth_da2"
OUT_ROOT = PROJECT_ROOT / "results" / "stage6_da2"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

VO_RESULT_PATHS = {
    "tartanvo": "results/tartanvo_mclab_undistorted/{seq}/pred_poses.txt",
    "dpvo":     "results/dpvo_mclab/{seq}/pred_poses.txt",
    "droid":    "results/droid_slam_mclab/{seq}/pred_poses.txt",
}

# exp_140: TartanVO mclab_1 — global DA-V2 scale (Phase 1 smoke test)
# exp_141: TartanVO mclab_2
# exp_142: TartanVO both seqs, per-window scale
# exp_143: DROID-SLAM both seqs
# exp_144: DPVO both seqs
EXP_CONFIGS = {
    "exp_140": {"vo": "tartanvo", "seqs": ["mclab_1"], "mode": "global"},
    "exp_141": {"vo": "tartanvo", "seqs": ["mclab_2"], "mode": "global"},
    "exp_142": {"vo": "tartanvo", "seqs": ["mclab_1", "mclab_2"], "mode": "perwindow"},
    "exp_143": {"vo": "droid",    "seqs": ["mclab_1", "mclab_2"], "mode": "global"},
    "exp_144": {"vo": "dpvo",     "seqs": ["mclab_1", "mclab_2"], "mode": "global"},
}


def match_to_gt(tum_Nx8, gt_tum, max_dt=0.05):
    gt_ts = gt_tum[:, 0]
    pp, gp = [], []
    for i in range(len(tum_Nx8)):
        t = tum_Nx8[i, 0]
        idx = int(np.argmin(np.abs(gt_ts - t)))
        if np.abs(gt_ts[idx] - t) < max_dt:
            pp.append(tum_Nx8[i, 1:4])
            gp.append(gt_tum[idx, 1:4])
    return np.array(pp), np.array(gp)


def plot_result(seq, vo_name, raw_vo, scaled_tum, gt_tum,
                ate_raw_sim3, ate_scaled_sim3, ate_scaled_se3, scale_da2, out_png):
    gt = gt_tum[:, 1:4]
    raw_pos = raw_vo.poses[:, :3]
    scaled_pos = scaled_tum[:, 1:4]

    n = min(len(raw_pos), len(gt))
    _, _, _, raw_aligned = umeyama_alignment(raw_pos[:n], gt[:n])
    _, _, _, scaled_aligned = umeyama_alignment(scaled_pos[:n], gt[:n])

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(gt[:n, 0], gt[:n, 1], "b-", lw=1.5, label="GT")
    axes[0].plot(raw_aligned[:, 0], raw_aligned[:, 1], "r--", lw=1, alpha=0.7,
                 label=f"{vo_name} raw (Sim3 ATE={ate_raw_sim3:.3f}m)")
    axes[0].plot(scaled_aligned[:, 0], scaled_aligned[:, 1], "g-", lw=1,
                 label=f"DA2-scaled (Sim3={ate_scaled_sim3:.3f}m)")
    axes[0].set(title="Top-down XY (Sim3 aligned)", xlabel="X (m)", ylabel="Y (m)")
    axes[0].legend(fontsize=8); axes[0].set_aspect("equal"); axes[0].grid(True, alpha=0.3)

    # SE3 aligned (metric scale preserved)
    from src.evaluation.metrics import umeyama_alignment_se3
    _, _, _, scaled_se3 = umeyama_alignment_se3(scaled_pos[:n], gt[:n])
    axes[1].plot(gt[:n, 0], gt[:n, 1], "b-", lw=1.5, label="GT")
    axes[1].plot(scaled_se3[:, 0], scaled_se3[:, 1], "g-", lw=1,
                 label=f"DA2-scaled (SE3={ate_scaled_se3:.3f}m)")
    axes[1].set(title="Top-down XY (SE3 aligned = metric)", xlabel="X (m)", ylabel="Y (m)")
    axes[1].legend(fontsize=8); axes[1].set_aspect("equal"); axes[1].grid(True, alpha=0.3)

    t_rel = raw_vo.timestamps[:n] - raw_vo.timestamps[0]
    axes[2].plot(t_rel, gt[:n, 2], "b-", lw=1.5, label="GT Z")
    axes[2].plot(t_rel, raw_aligned[:, 2], "r--", lw=1, alpha=0.7, label=f"{vo_name} raw Z")
    axes[2].plot(t_rel, scaled_se3[:, 2], "g-", lw=1, label="DA2-scaled Z (SE3)")
    axes[2].set(title="Z over time", xlabel="t (s)", ylabel="Z (m)")
    axes[2].legend(fontsize=8); axes[2].grid(True, alpha=0.3)

    fig.suptitle(
        f"{vo_name} + DA-V2 scale anchor — {seq}\n"
        f"DA-V2 scale={scale_da2:.4f}  |  "
        f"Sim3 ATE: {ate_raw_sim3:.3f}→{ate_scaled_sim3:.3f}m  |  "
        f"SE3 ATE: {ate_scaled_se3:.3f}m",
        fontsize=12,
    )
    plt.tight_layout()
    plt.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close()


def run_one(exp_id: str, vo_name: str, seq: str, mode: str) -> dict:
    vo_path = PROJECT_ROOT / VO_RESULT_PATHS[vo_name].format(seq=seq)
    if not vo_path.is_file():
        raise FileNotFoundError(f"VO predictions not found: {vo_path}")

    depths_csv = DA2_DEPTHS_ROOT / f"{seq}_depths.csv"
    if not depths_csv.is_file():
        raise FileNotFoundError(
            f"DA-V2 depths not found: {depths_csv}\n"
            f"Run: python scripts/run_da2_inference.py --seq {seq}"
        )

    vo = load_vo_trajectory(str(vo_path), seq)
    da2 = load_da2_depths(depths_csv)
    gt_tum = load_groundtruth_tum(seq)

    if mode == "global":
        scale_result = estimate_scale_da2(vo, da2)
        scale_da2 = scale_result.scale_global
        scaled_tum = apply_scale_da2(vo, scale_da2)
        print(f"  [{seq}] DA-V2 scale_global={scale_da2:.4f}  "
              f"(median={scale_result.scale_median:.4f}, "
              f"n={scale_result.n_frames} frames, "
              f"depth range {scale_result.depth_min:.2f}–{scale_result.depth_max:.2f}m)")
    elif mode == "perwindow":
        from src.fusion.depth_foundation import apply_scale_da2_perwindow
        scaled_tum = apply_scale_da2_perwindow(vo, da2)
        scale_da2 = float("nan")
        print(f"  [{seq}] per-window DA-V2 scale")
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # evaluate raw VO baseline (Sim3)
    raw_tum = np.column_stack([vo.timestamps, vo.poses])
    raw_pp, raw_gp = match_to_gt(raw_tum, gt_tum)
    ate_raw_sim3 = compute_ate(raw_pp, raw_gp, align=True, scale_align=True)

    # evaluate scaled VO
    pp, gp = match_to_gt(scaled_tum, gt_tum)
    ate_scaled_sim3 = compute_ate(pp, gp, align=True, scale_align=True)
    ate_scaled_se3 = compute_ate(pp, gp, align=True, scale_align=False)

    print(f"  [{seq}] ATE raw Sim3={ate_raw_sim3['rmse']:.3f}m  "
          f"scale_sim3={ate_raw_sim3['scale']:.3f}")
    print(f"  [{seq}] ATE scaled Sim3={ate_scaled_sim3['rmse']:.3f}m  "
          f"SE3={ate_scaled_se3['rmse']:.3f}m  "
          f"scale_sim3={ate_scaled_sim3['scale']:.4f}")

    out_dir = OUT_ROOT / exp_id
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(out_dir / f"{seq}_scaled.tum", scaled_tum,
               fmt=["%.9f"] + ["%.6f"] * 7)

    plot_result(
        seq, vo_name, vo, scaled_tum, gt_tum,
        ate_raw_sim3["rmse"], ate_scaled_sim3["rmse"], ate_scaled_se3["rmse"],
        scale_da2,
        out_dir / f"{seq}_trajectory.png",
    )

    return {
        "exp_id": exp_id,
        "vo": vo_name,
        "seq": seq,
        "mode": mode,
        "scale_da2": scale_da2,
        "n_frames": int(len(pp)),
        "ate_raw_sim3": float(ate_raw_sim3["rmse"]),
        "scale_raw_sim3": float(ate_raw_sim3["scale"]),
        "ate_scaled_sim3": float(ate_scaled_sim3["rmse"]),
        "ate_scaled_se3": float(ate_scaled_se3["rmse"]),
        "scale_scaled_sim3": float(ate_scaled_sim3["scale"]),
        "delta_sim3": float(ate_raw_sim3["rmse"] - ate_scaled_sim3["rmse"]),
    }


def append_to_experiment_log(metrics: list[dict]):
    log_path = PROJECT_ROOT / "results" / "experiment_log.json"
    with open(log_path) as f:
        log = json.load(f)

    for m in metrics:
        exp_id = m["exp_id"]
        # remove any prior entry with same id to avoid duplicates
        log = [e for e in log if e.get("exp_id") != exp_id]
        log.append({
            "exp_id": exp_id,
            "date": __import__("datetime").date.today().isoformat(),
            "stage": "Stage 6 — Foundation Depth Scale Anchor",
            "model": f"DA-V2 Metric (Indoor-Large) + {m['vo']}",
            "dataset": "NTNU MCLab",
            "seq": m["seq"],
            "mode": m["mode"],
            "scale_da2": m["scale_da2"],
            "metrics": {
                "ate_raw_sim3_m": m["ate_raw_sim3"],
                "ate_scaled_sim3_m": m["ate_scaled_sim3"],
                "ate_scaled_se3_m": m["ate_scaled_se3"],
                "delta_sim3_m": m["delta_sim3"],
                "scale_raw_sim3": m["scale_raw_sim3"],
                "scale_scaled_sim3": m["scale_scaled_sim3"],
            },
            "key_finding": (
                f"DA-V2 global scale={m['scale_da2']:.4f}; "
                f"Sim3 ATE {m['ate_raw_sim3']:.3f}→{m['ate_scaled_sim3']:.3f}m "
                f"({'+' if m['delta_sim3']>0 else ''}{m['delta_sim3']:.3f}m); "
                f"SE3 ATE={m['ate_scaled_se3']:.3f}m"
            ),
        })

    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"\nExperiment log updated: {log_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp-id", choices=list(EXP_CONFIGS.keys()))
    p.add_argument("--all", action="store_true")
    args = p.parse_args()

    if not args.all and args.exp_id is None:
        p.error("Provide --exp-id or --all")

    exp_ids = list(EXP_CONFIGS.keys()) if args.all else [args.exp_id]

    all_metrics = []
    for exp_id in exp_ids:
        cfg = EXP_CONFIGS[exp_id]
        vo_name = cfg["vo"]
        mode = cfg["mode"]
        print(f"\n=== {exp_id}: {vo_name} mode={mode} ===")
        for seq in cfg["seqs"]:
            try:
                r = run_one(exp_id, vo_name, seq, mode)
                all_metrics.append(r)
            except FileNotFoundError as e:
                print(f"  SKIP {seq}: {e}")
            except Exception as e:
                import traceback
                print(f"  ERROR {seq}: {e}")
                traceback.print_exc()

    if all_metrics:
        append_to_experiment_log(all_metrics)

        print("\n=== Summary ===")
        print(f"{'exp_id':<10} {'vo':<10} {'seq':<10} {'scale_da2':>10} "
              f"{'raw_Sim3':>9} {'scl_Sim3':>9} {'scl_SE3':>8} {'delta':>8}")
        for r in all_metrics:
            print(f"{r['exp_id']:<10} {r['vo']:<10} {r['seq']:<10} "
                  f"{r['scale_da2']:>10.4f} "
                  f"{r['ate_raw_sim3']:>9.3f} "
                  f"{r['ate_scaled_sim3']:>9.3f} "
                  f"{r['ate_scaled_se3']:>8.3f} "
                  f"{r['delta_sim3']:>+8.3f}m")


if __name__ == "__main__":
    main()
