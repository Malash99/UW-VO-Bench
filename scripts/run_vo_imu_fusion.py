"""Post-hoc VO+IMU fusion driver.

Fuses frozen VO output (TartanVO / DPVO / DROID-SLAM) with IMU data to recover
metric scale and reduce drift — without modifying or retraining the VO front-end.

Two engines:
  riekf  — forward error-state Right-Invariant EKF (online/causal output)
  rts    — RI-EKF forward pass + RTS backward smoother (offline/batch MAP output)

Both engines share the same IMU pre-integration and initialization code.

Usage examples:
  python scripts/run_vo_imu_fusion.py --vo tartanvo --imu alphasense --engine riekf  --seq mclab_1 --exp-id exp_100
  python scripts/run_vo_imu_fusion.py --vo tartanvo --imu alphasense --engine rts    --seq mclab_1 --exp-id exp_110
  python scripts/run_vo_imu_fusion.py --vo dpvo     --imu pixhawk   --engine riekf  --seq mclab_2 --exp-id exp_103
  python scripts/run_vo_imu_fusion.py --all                                          # run all 12 configs
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.fusion.io import load_vo_trajectory, load_imu_csv, load_groundtruth_tum
from src.fusion.imu_init import init_from_imu
from src.fusion.riekf import run_riekf, states_to_tum, FilterConfig
from src.fusion.rts_smoother import smooth
from src.evaluation.metrics import compute_ate
from src.utils.paths import ntnu_seq_dir
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ─────────────────────────────────────────────────────────────
# Config table: (vo_name) → pred_poses path template (use {seq})
# ─────────────────────────────────────────────────────────────

VO_RESULT_PATHS = {
    "tartanvo":   "results/tartanvo_mclab_undistorted/{seq}/pred_poses.txt",
    "dpvo":       "results/dpvo_mclab/{seq}/pred_poses.txt",
    "droid":      "results/droid_slam_mclab/{seq}/pred_poses.txt",
}

IMU_CSV_NAMES = {
    "alphasense": "imu_alphasense.csv",
    "pixhawk":    "imu_pixhawk.csv",
}

# Alphasense noise from Kalibr calibration
ALPHASENSE_NOISE = FilterConfig(
    accel_noise_density=0.0186,
    gyro_noise_density=5.87e-4,
    accel_random_walk=4.33e-3,
    gyro_random_walk=2.866e-3,
)

# Pixhawk noise: estimated from first-5s variance on mclab_1 data
# (gyro_nd ~10× Alphasense; accel_nd ~5× — typical low-cost MEMS)
PIXHAWK_NOISE = FilterConfig(
    accel_noise_density=0.09,
    gyro_noise_density=6e-3,
    accel_random_walk=2e-2,
    gyro_random_walk=1e-2,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Exp ID → (vo, imu, engine)
EXP_CONFIGS = {
    "exp_100": ("tartanvo", "alphasense", "riekf"),
    "exp_101": ("tartanvo", "pixhawk",    "riekf"),
    "exp_102": ("dpvo",     "alphasense", "riekf"),
    "exp_103": ("dpvo",     "pixhawk",    "riekf"),
    "exp_104": ("droid",    "alphasense", "riekf"),
    "exp_105": ("droid",    "pixhawk",    "riekf"),
    "exp_110": ("tartanvo", "alphasense", "rts"),
    "exp_111": ("tartanvo", "pixhawk",    "rts"),
    "exp_112": ("dpvo",     "alphasense", "rts"),
    "exp_113": ("dpvo",     "pixhawk",    "rts"),
    "exp_114": ("droid",    "alphasense", "rts"),
    "exp_115": ("droid",    "pixhawk",    "rts"),
}

SEQUENCES = ["mclab_1", "mclab_2"]


def get_gt_for_seq(seq: str) -> np.ndarray:
    """Load GT from either the extracted groundtruth.tum or the baseline .tum."""
    gt_path = ntnu_seq_dir(seq) / "groundtruth.tum"
    if gt_path.is_file():
        return np.loadtxt(gt_path)
    # Fallback: HuggingFace baseline
    baseline = ntnu_seq_dir(seq).parent / "subset-mclab" / seq / f"{seq}_baseline.tum"
    if baseline.is_file():
        return np.loadtxt(baseline)
    raise FileNotFoundError(f"No ground truth found for {seq}. Looked at {gt_path} and {baseline}")


def match_fused_to_gt(fused_tum: np.ndarray, gt_tum: np.ndarray,
                      max_dt: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Nearest-neighbor timestamp match between fused trajectory and GT.

    Returns (pred_positions, gt_positions) with matched rows, (N,3) each.
    """
    gt_ts = gt_tum[:, 0]
    fused_ts = fused_tum[:, 0]
    pred_pos = []
    gt_pos = []
    for i, t in enumerate(fused_ts):
        idx = int(np.argmin(np.abs(gt_ts - t)))
        if abs(gt_ts[idx] - t) < max_dt:
            pred_pos.append(fused_tum[i, 1:4])
            gt_pos.append(gt_tum[idx, 1:4])
    if len(pred_pos) < 10:
        raise ValueError(f"Only {len(pred_pos)} matched frames — check timestamp alignment.")
    return np.array(pred_pos), np.array(gt_pos)


def save_trajectory_plot(pred: np.ndarray, gt: np.ndarray,
                         title: str, save_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(gt[:, 0], gt[:, 1], "b-", label="GT", lw=1.5)
    axes[0].plot(pred[:, 0], pred[:, 1], "r-", label="Fused", lw=1.5)
    axes[0].plot(gt[0, 0], gt[0, 1], "go", ms=8, label="Start")
    axes[0].set_title("Top-down (XY)")
    axes[0].set_xlabel("X (m)"); axes[0].set_ylabel("Y (m)")
    axes[0].legend(); axes[0].set_aspect("equal"); axes[0].grid(True, alpha=0.3)

    axes[1].plot(gt[:, 0], gt[:, 2], "b-", label="GT", lw=1.5)
    axes[1].plot(pred[:, 0], pred[:, 2], "r-", label="Fused", lw=1.5)
    axes[1].set_title("Side (XZ)")
    axes[1].set_xlabel("X (m)"); axes[1].set_ylabel("Z (m)")
    axes[1].legend(); axes[1].set_aspect("equal"); axes[1].grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def run_one(vo_name: str, imu_name: str, engine: str, seq: str, exp_id: str,
            verbose: bool = True) -> dict:
    """Run a single VO+IMU fusion config and return a metrics dict."""
    root = PROJECT_ROOT
    pred_path = root / VO_RESULT_PATHS[vo_name].format(seq=seq)
    imu_csv = ntnu_seq_dir(seq) / IMU_CSV_NAMES[imu_name]

    if not pred_path.is_file():
        raise FileNotFoundError(f"VO poses not found: {pred_path}")
    if not imu_csv.is_file():
        raise FileNotFoundError(f"IMU CSV not found: {imu_csv}")

    if verbose:
        print(f"\n[{exp_id}] {vo_name} + {imu_name} [{engine}] on {seq}")
        print(f"  VO:  {pred_path}")
        print(f"  IMU: {imu_csv}")

    # Load inputs
    vo = load_vo_trajectory(pred_path, seq)
    imu = load_imu_csv(imu_csv)
    gt_tum = get_gt_for_seq(seq)
    cfg = ALPHASENSE_NOISE if imu_name == "alphasense" else PIXHAWK_NOISE

    # Initialize gravity + biases
    t0 = float(vo.timestamps[0])
    t_end = float(vo.timestamps[-1])
    mask = (imu.timestamps >= t0 - 5.0) & (imu.timestamps <= t_end)
    from src.fusion.io import ImuStream
    imu_window = ImuStream(imu.timestamps[mask], imu.accel[mask], imu.gyro[mask])
    # Try progressively wider windows — gives the bias estimator a better chance on MCLab
    init = None
    for wlen in [2.0, 3.0, 1.5, 1.0]:
        init = init_from_imu(imu_window, window_s=wlen)
        if init.stationary_window is not None:
            break
    if verbose:
        sw = init.stationary_window
        print(f"  Init: stationary={'found @'+str(sw[0]) if sw else 'NOT FOUND (fallback)'}  "
              f"gyro_bias={init.gyro_bias.round(4)}")

    # Run forward EKF
    t_start = time.time()
    steps = run_riekf(vo, imu, init, cfg=cfg, verbose=verbose)

    if engine == "rts":
        steps = smooth(steps)

    elapsed = time.time() - t_start

    # Extract fused trajectory
    fused_tum = states_to_tum(steps)   # (N, 8) [t, tx,ty,tz, qx,qy,qz,qw]

    # Compute scale of fused trajectory vs GT (before alignment)
    # Use the ratio of trajectory arc lengths as a proxy
    fused_pos = fused_tum[:, 1:4]
    fused_len = float(np.linalg.norm(np.diff(fused_pos, axis=0), axis=1).sum())

    # Match to GT by timestamp
    pred_pos, gt_pos = match_fused_to_gt(fused_tum, gt_tum)

    # ATE — Sim(3) (headline, matches all other experiments)
    sim3 = compute_ate(pred_pos, gt_pos, align=True, scale_align=True)

    # ATE — SE(3) (key metric for scale recovery: doesn't absorb scale error)
    se3 = compute_ate(pred_pos, gt_pos, align=True, scale_align=False)

    scale = float(sim3["scale"])
    n_frames = len(pred_pos)
    if verbose:
        print(f"  Frames matched to GT: {n_frames}")
        print(f"  ATE Sim(3): {sim3['rmse']:.4f} m   scale={scale:.4f}")
        print(f"  ATE SE(3):  {se3['rmse']:.4f} m   (metric-scale key metric)")
        print(f"  Runtime: {elapsed:.1f} s")

    # Save fused trajectory
    out_dir = root / "results" / "fusion" / exp_id / seq
    out_dir.mkdir(parents=True, exist_ok=True)
    tum_path = out_dir / "fused_poses.tum"
    np.savetxt(tum_path, fused_tum,
               fmt="%.15e", delimiter=" ",
               header="t tx ty tz qx qy qz qw", comments="")

    # Save trajectory plot
    _, _, _, aligned_pred = (
        __import__("src.evaluation.metrics", fromlist=["umeyama_alignment"])
        .umeyama_alignment(pred_pos, gt_pos) if sim3.get("scale", 1) != 1.0
        else (1.0, None, None, pred_pos)
    )
    from src.evaluation.metrics import umeyama_alignment
    _, R_al, t_al, aligned_pred = umeyama_alignment(pred_pos, gt_pos)
    save_trajectory_plot(
        aligned_pred, gt_pos,
        title=f"{exp_id} {vo_name}+{imu_name} [{engine}] {seq}",
        save_path=out_dir / "trajectory.png",
    )

    metrics = {
        "exp_id": exp_id,
        "seq": seq,
        "vo": vo_name,
        "imu": imu_name,
        "engine": engine,
        "n_frames": n_frames,
        "ate_sim3_rmse": round(sim3["rmse"], 4),
        "ate_sim3_scale": round(scale, 4),
        "ate_se3_rmse": round(se3["rmse"], 4),
        "fused_traj_len_m": round(fused_len, 2),
        "runtime_s": round(elapsed, 1),
    }

    # Save per-run metrics JSON
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


def append_to_experiment_log(all_metrics: list[dict]) -> None:
    """Append 12 experiment entries (one per config, covering both seqs) to
    results/experiment_log.json. Each entry follows the existing JSON structure.
    """
    log_path = PROJECT_ROOT / "results" / "experiment_log.json"
    if not log_path.is_file():
        print(f"[WARN] experiment_log.json not found at {log_path}, skipping append.")
        return

    with open(log_path) as f:
        log = json.load(f)

    # Group by exp_id
    from collections import defaultdict
    by_exp: dict[str, list] = defaultdict(list)
    for m in all_metrics:
        by_exp[m["exp_id"]].append(m)

    existing_ids = {e.get("id") for e in log}
    today = datetime.now().strftime("%Y-%m-%d")

    for exp_id, mlist in sorted(by_exp.items()):
        if exp_id in existing_ids:
            print(f"[SKIP] {exp_id} already in experiment_log.json")
            continue
        vo = mlist[0]["vo"]
        imu = mlist[0]["imu"]
        engine = mlist[0]["engine"]
        seqs = ", ".join(m["seq"] for m in mlist)
        ate_vals = [m["ate_sim3_rmse"] for m in mlist]
        se3_vals = [m["ate_se3_rmse"] for m in mlist]
        mean_ate = round(sum(ate_vals) / len(ate_vals), 4)
        mean_se3 = round(sum(se3_vals) / len(se3_vals), 4)
        scale_vals = [m["ate_sim3_scale"] for m in mlist]

        per_seq = {m["seq"]: {"ate_sim3": m["ate_sim3_rmse"],
                               "ate_se3": m["ate_se3_rmse"],
                               "scale": m["ate_sim3_scale"]} for m in mlist}
        entry = {
            "id": exp_id,
            "date": today,
            "stage": "5",
            "model": f"VO+IMU-Fusion ({engine.upper()})",
            "vo_backbone": vo,
            "imu_source": imu,
            "engine": engine,
            "dataset": "NTNU-MCLab",
            "sequences": seqs,
            "summary_metrics": {
                "mean_ate_sim3_rmse": mean_ate,
                "mean_ate_se3_rmse": mean_se3,
                "mean_scale": round(sum(scale_vals) / len(scale_vals), 4),
                "per_seq": per_seq,
            },
            "key_findings": (
                f"Post-hoc {engine.upper()} fusion of {vo} with {imu} IMU. "
                f"Mean ATE Sim(3)={mean_ate:.4f}m, SE(3)={mean_se3:.4f}m. "
                f"Scale after fusion: {[round(v,3) for v in scale_vals]}."
            ),
            "reproduce_command": (
                f"python scripts/run_vo_imu_fusion.py --vo {vo} --imu {imu} "
                f"--engine {engine} --all-seqs --exp-id {exp_id}"
            ),
        }
        log.append(entry)
        print(f"  Added {exp_id} to experiment_log.json")

    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"[OK] experiment_log.json updated ({len(log)} total entries).")


def parse_args():
    p = argparse.ArgumentParser(description="Post-hoc VO+IMU fusion runner")
    p.add_argument("--vo",     choices=["tartanvo", "dpvo", "droid"])
    p.add_argument("--imu",    choices=["alphasense", "pixhawk"])
    p.add_argument("--engine", choices=["riekf", "rts"])
    p.add_argument("--seq",    choices=["mclab_1", "mclab_2"])
    p.add_argument("--exp-id", default=None, help="Override experiment ID")
    p.add_argument("--all",    action="store_true",
                   help="Run all 12 configs on both sequences")
    p.add_argument("--all-seqs", action="store_true",
                   help="Run both sequences for given --vo/--imu/--engine")
    p.add_argument("--verbose", action="store_true", default=True)
    return p.parse_args()


def main():
    args = parse_args()
    all_metrics = []

    if args.all:
        for exp_id, (vo, imu, engine) in EXP_CONFIGS.items():
            for seq in SEQUENCES:
                try:
                    m = run_one(vo, imu, engine, seq, exp_id, verbose=args.verbose)
                    all_metrics.append(m)
                except Exception as e:
                    print(f"[ERROR] {exp_id}/{seq}: {e}")
    elif args.all_seqs:
        if not (args.vo and args.imu and args.engine):
            print("--all-seqs requires --vo, --imu, --engine")
            sys.exit(1)
        # find matching exp_id
        for exp_id, (vo, imu, engine) in EXP_CONFIGS.items():
            if vo == args.vo and imu == args.imu and engine == args.engine:
                break
        else:
            exp_id = args.exp_id or f"exp_custom_{args.vo}_{args.imu}_{args.engine}"
        for seq in SEQUENCES:
            m = run_one(args.vo, args.imu, args.engine, seq, exp_id, verbose=args.verbose)
            all_metrics.append(m)
    else:
        if not (args.vo and args.imu and args.engine and args.seq):
            print("Provide --vo, --imu, --engine, --seq  OR  use --all / --all-seqs")
            sys.exit(1)
        exp_id = args.exp_id
        if exp_id is None:
            for eid, (vo, imu, eng) in EXP_CONFIGS.items():
                if vo == args.vo and imu == args.imu and eng == args.engine:
                    exp_id = eid; break
            else:
                exp_id = f"exp_custom_{args.vo}_{args.imu}_{args.engine}"
        m = run_one(args.vo, args.imu, args.engine, args.seq, exp_id, verbose=args.verbose)
        all_metrics.append(m)

    if all_metrics:
        print("\n--- Summary ---")
        print(f"{'Exp':10} {'Seq':8} {'VO':10} {'IMU':12} {'Engine':6} "
              f"{'ATE Sim3':10} {'ATE SE3':10} {'Scale':8}")
        for m in all_metrics:
            print(f"{m['exp_id']:10} {m['seq']:8} {m['vo']:10} {m['imu']:12} "
                  f"{m['engine']:6} {m['ate_sim3_rmse']:10.4f} "
                  f"{m['ate_se3_rmse']:10.4f} {m['ate_sim3_scale']:8.4f}")
        append_to_experiment_log(all_metrics)


if __name__ == "__main__":
    main()
