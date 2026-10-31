"""
Run ORB-SLAM3 mono-inertial on NTNU MCLab via the uwvo/orbslam3:v1.0 Docker image.

Pipeline:
  1. Stage MCLab data into EuRoC layout       (scripts/stage_mclab_for_orbslam3.py)
  2. docker run uwvo/orbslam3:v1.0 mono_inertial_euroc <vocab> <yaml> <seq> <ts>
  3. Parse the trajectory file produced inside the container
  4. Match predicted timestamps to GT, compute Sim(3) AND SE(3) ATE + RPE
  5. Write metrics + trajectory plot under results/orbslam3_mclab[_<enh>]/<seq>/

Usage:
    python scripts/run_orbslam3_mclab.py --seq mclab_1
    python scripts/run_orbslam3_mclab.py --seq mclab_1 --max-frames 500   # smoke
    python scripts/run_orbslam3_mclab.py --all
    python scripts/run_orbslam3_mclab.py --seq mclab_1 --images-subdir images_semiuir

Notes:
  - ORB-SLAM3 mono-inertial outputs ARE expected to be in metric scale (IMU
    provides scale via gravity). We report both Sim(3) ATE (scale absorbed,
    matrix-comparable to mono-VO results) and SE(3) ATE (true metric error).
  - The Docker image must be built first via `external/ORB_SLAM3/Dockerfile`.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.evaluation.metrics import compute_ate, compute_rpe, umeyama_alignment_se3
from src.utils.paths import ntnu_data_root
from src.utils.trajectory import quat_to_pose_matrix

# ── Constants ─────────────────────────────────────────────────────────────────
DOCKER_IMAGE = "uwvo/orbslam3:v1.0"
ORB_SLAM3_ROOT_IN_IMAGE = "/opt/ORB_SLAM3"
VOCAB_IN_IMAGE = f"{ORB_SLAM3_ROOT_IN_IMAGE}/Vocabulary/ORBvoc.txt"
MONO_INERTIAL_BIN = f"{ORB_SLAM3_ROOT_IN_IMAGE}/Examples/Monocular-Inertial/mono_inertial_euroc"
SETTINGS_HOST = ROOT / "configs" / "orbslam3" / "MCLab_mono_inertial.yaml"
SETTINGS_HAUD = ROOT / "configs" / "orbslam3" / "HAUD_mono_inertial.yaml"   # HAUD (ZED2, pinhole+radtan, 404 Hz IMU)


SETTINGS_OVERRIDE = None   # set by --settings: yaml name in configs/orbslam3 (diagnostics / HAUD noise variants)


def settings_for(seq: str) -> Path:
    if SETTINGS_OVERRIDE:
        return ROOT / "configs" / "orbslam3" / SETTINGS_OVERRIDE
    return SETTINGS_HAUD if seq.startswith("haud_") else SETTINGS_HOST
RESULTS_ROOT = ROOT / "results"

# Stage script lives in scripts/; reuse its function rather than re-implementing
sys.path.insert(0, str(ROOT / "scripts"))
from stage_mclab_for_orbslam3 import stage_sequence  # noqa: E402


# ── Loaders ───────────────────────────────────────────────────────────────────
def load_groundtruth(seq_dir: Path):
    stamps, poses = [], []
    with open(seq_dir / "groundtruth.tum") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            v = list(map(float, line.split()))
            stamps.append(v[0])
            poses.append(v[1:8])  # x y z qx qy qz qw
    return np.array(stamps), np.array(poses)


def parse_orbslam_trajectory(path: Path):
    """ORB-SLAM3 SaveTrajectoryEuRoC format: ts x y z qx qy qz qw (whitespace).

    NOTE: SaveTrajectoryEuRoC writes timestamps in *nanoseconds* (e.g.
    1.725639495e+18) even though internally ORB-SLAM3 carries them as seconds
    after LoadImages divides by 1e9. We convert back to seconds here so the
    column lines up with the GT TUM file (which is in seconds).
    """
    if not path.exists():
        return None
    arr = np.loadtxt(path)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[1] != 8:
        raise ValueError(f"unexpected trajectory shape: {arr.shape}, expected (N, 8)")
    arr[:, 0] /= 1e9  # ns -> s
    return arr  # cols: ts(s), x, y, z, qx, qy, qz, qw


def match_to_gt(pred_ts, gt_ts, gt_poses, max_dt=0.05):
    matched, valid = [], []
    for ts in pred_ts:
        idx = np.argmin(np.abs(gt_ts - ts))
        if abs(gt_ts[idx] - ts) <= max_dt:
            matched.append(gt_poses[idx])
            valid.append(True)
        else:
            matched.append(np.zeros(7))
            valid.append(False)
    return np.array(matched), np.array(valid, dtype=bool)


# ── Run ───────────────────────────────────────────────────────────────────────
def run_orbslam3(seq: str, images_subdir: str = "images", max_frames: int | None = None):
    enh_label = "raw" if images_subdir == "images" else images_subdir.removeprefix("images_")
    print(f"\n{'='*60}\nORB-SLAM3 mono-inertial: {seq}  (enh={enh_label})\n{'='*60}")
    sys.stdout.flush()

    # 1. Stage data (idempotent — hardlinks reuse existing files)
    stage_dir = stage_sequence(seq, images_subdir)
    ts_file = stage_dir / "timestamps.txt"
    if max_frames is not None:
        # write a truncated timestamps file for smoke tests (force LF, ORB-SLAM3
        # treats trailing \r as part of the filename and fails to find the PNG)
        full = ts_file.read_text().splitlines()
        ts_file_trunc = stage_dir / "timestamps_trunc.txt"
        with open(ts_file_trunc, "w", newline="") as f:
            f.write("\n".join(full[:max_frames]) + "\n")
        ts_file = ts_file_trunc

    # 2. Output dir on host (we'll bind-mount this for ORB-SLAM3 to write into)
    seq_run_label = f"orbslam3_{'haud' if seq.startswith('haud_') else 'mclab'}_{enh_label}"
    run_out = RESULTS_ROOT / seq_run_label / seq
    run_out.mkdir(parents=True, exist_ok=True)

    # 3. Docker run — mount staging dir + settings + output
    nix_root = "/data"     # path inside container that maps to staging on E:
    nix_settings = "/cfg/" + settings_for(seq).name
    nix_output = "/out"

    file_name_arg = "mclab"  # ORB-SLAM3 prepends f_/kf_ → f_mclab.txt, kf_mclab.txt
    # /usr/local/bin/with-xvfb is a tiny wrapper baked into the image: it
    # starts Xvfb on :99, sets DISPLAY, then execs the binary. Replaces the
    # stock xvfb-run which hangs in containers waiting for SIGUSR1.
    cmd = [
        "docker", "run", "--rm",
        "-v", f"{stage_dir.as_posix()}:{nix_root}:ro",
        "-v", f"{SETTINGS_HOST.parent.as_posix()}:/cfg:ro",
        "-v", f"{run_out.as_posix()}:{nix_output}",
        "-w", nix_output,
        DOCKER_IMAGE,
        "/usr/local/bin/with-xvfb",
        MONO_INERTIAL_BIN, VOCAB_IN_IMAGE, nix_settings,
        nix_root,                                  # path_to_sequence_folder
        f"{nix_root}/{ts_file.name}",              # path_to_times_file
        file_name_arg,
    ]
    print("docker cmd:", " ".join(cmd))
    sys.stdout.flush()

    log_path = run_out / "orbslam3.log"
    t0 = time.time()
    with open(log_path, "w") as logf:
        proc = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT)
    elapsed = time.time() - t0
    print(f"docker exit={proc.returncode}, elapsed {elapsed:.1f}s; log: {log_path}")

    # 4. Read predicted trajectory
    f_traj = run_out / f"f_{file_name_arg}.txt"
    if proc.returncode != 0 or not f_traj.exists():
        # ORB-SLAM3 sometimes writes default names — fall back
        for alt in (run_out / "CameraTrajectory.txt",):
            if alt.exists():
                f_traj = alt
                break
    if not f_traj.exists():
        print(f"FAIL: no trajectory at {f_traj}. Inspect {log_path}.")
        return None

    pred = parse_orbslam_trajectory(f_traj)
    if pred is None or pred.shape[0] < 10:
        print(f"FAIL: trajectory has only {0 if pred is None else pred.shape[0]} poses.")
        return None
    print(f"Predicted trajectory: {pred.shape[0]} poses, ts range "
          f"{pred[0,0]:.2f}..{pred[-1,0]:.2f}")

    # 5. Match to GT and evaluate
    gt_ts, gt_poses = load_groundtruth(ntnu_data_root() / seq)
    gt_matched, valid = match_to_gt(pred[:, 0], gt_ts, gt_poses)
    print(f"GT matches: {valid.sum()} / {len(pred)}")
    if valid.sum() < 10:
        print("FAIL: too few GT matches")
        return None

    pred_xyz = pred[valid, 1:4]
    pred_q   = pred[valid, 4:8]
    gt_xyz   = gt_matched[valid, :3]
    gt_q     = gt_matched[valid, 3:7]

    ate_sim3 = compute_ate(pred_xyz, gt_xyz, scale_align=True)
    ate_se3  = compute_ate(pred_xyz, gt_xyz, scale_align=False)
    pred_T = [quat_to_pose_matrix(*np.r_[p, q]) for p, q in zip(pred_xyz, pred_q)]
    gt_T   = [quat_to_pose_matrix(*np.r_[p, q]) for p, q in zip(gt_xyz,   gt_q)]
    rpe = compute_rpe(pred_T, gt_T)

    traj_len = float(np.sum(np.linalg.norm(np.diff(gt_xyz, axis=0), axis=1)))
    metrics = {
        "model": "ORB-SLAM3 mono-inertial",
        "sequence": seq,
        "enhancement": enh_label,
        "n_pred_poses": int(pred.shape[0]),
        "n_matched": int(valid.sum()),
        "traj_length_m": traj_len,
        "ate_sim3_rmse": float(ate_sim3["rmse"]),
        "ate_sim3_scale": float(ate_sim3.get("scale", 1.0)),
        "ate_se3_rmse":  float(ate_se3["rmse"]),
        "rpe_trans_rmse": float(rpe["trans_rmse"]),
        "rpe_rot_rmse_deg": float(rpe["rot_rmse"]),
        "wallclock_s": elapsed,
        "tracking_pct": 100.0 * valid.sum() / len(pred),
    }
    (run_out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # 6. Trajectory plot (top-down)
    aligned = ate_sim3["aligned_positions"]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(gt_xyz[:, 0], gt_xyz[:, 1], "k-", lw=1.0, label="GT")
    ax.plot(aligned[:, 0], aligned[:, 1], "r-", lw=1.0,
            label=f"ORB-SLAM3 (Sim3 ATE {ate_sim3['rmse']:.2f}m)")
    ax.set_aspect("equal"); ax.legend(); ax.grid(True, alpha=0.3)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.set_title(f"ORB-SLAM3 mono-inertial · {seq} · enh={enh_label}")
    fig.tight_layout()
    fig.savefig(run_out / "trajectory.png", dpi=120)
    plt.close(fig)

    # Pred-poses dump for reuse
    np.savetxt(run_out / "pred_poses.txt",
               np.c_[pred[valid, 0], pred_xyz, pred_q],
               header="ts x y z qx qy qz qw", comments="")

    print(f"\n--- Results: {seq} | enh={enh_label} ---")
    print(f"  ATE Sim3 RMSE: {metrics['ate_sim3_rmse']:.3f} m  "
          f"(scale {metrics['ate_sim3_scale']:.3f})")
    print(f"  ATE SE3 RMSE:  {metrics['ate_se3_rmse']:.3f} m  "
          f"(true metric)")
    print(f"  RPE trans:     {metrics['rpe_trans_rmse']:.4f} m/frame")
    print(f"  RPE rot:       {metrics['rpe_rot_rmse_deg']:.3f} deg/frame")
    print(f"  Tracking:      {metrics['tracking_pct']:.1f}%")
    print(f"  Wallclock:     {elapsed:.1f}s")
    print(f"  Saved to:      {run_out}")
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq", default="mclab_1", help="mclab_1 | mclab_2 | haud_NN | mocap_NN")
    p.add_argument("--all", action="store_true")
    p.add_argument("--results-root", default=None,
                   help="Override the results root (default <repo>/results). Used by scripts/run_repeats.py "
                        "to store repeated runs under results/repeats/run_<k>/ without touching the canonical cells.")
    p.add_argument("--settings", default=None, help="yaml in configs/orbslam3 to use instead of the dataset default")
    p.add_argument("--images-subdir", default="images",
                   help="images, images_funiegan, images_semiuir, images_ushape, etc.")
    p.add_argument("--max-frames", type=int, default=None,
                   help="Smoke test: cap the number of frames fed to ORB-SLAM3")
    args = p.parse_args()
    if args.settings:
        global SETTINGS_OVERRIDE
        SETTINGS_OVERRIDE = args.settings
    if args.results_root:
        global RESULTS_ROOT
        RESULTS_ROOT = Path(args.results_root).resolve()
        RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    if not SETTINGS_HOST.exists():
        sys.exit(f"missing settings: {SETTINGS_HOST}")

    seqs = ["mclab_1", "mclab_2"] if args.all else [args.seq]
    summary = []
    for s in seqs:
        m = run_orbslam3(s, args.images_subdir, args.max_frames)
        if m:
            summary.append(m)

    if summary:
        print("\n=== Summary ===")
        for m in summary:
            print(f"  {m['sequence']:8} enh={m['enhancement']:10} "
                  f"sim3 {m['ate_sim3_rmse']:.3f}m  se3 {m['ate_se3_rmse']:.3f}m")


if __name__ == "__main__":
    main()
