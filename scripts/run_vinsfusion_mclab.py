"""
Run VINS-Fusion mono-inertial on NTNU MCLab via the uwvo/vinsfusion:v1.0 image.

Pipeline:
  1. Run a docker container that:
       a. Starts roscore + the vins_node binary with our config
       b. Plays the MCLab .bag (raw mode) OR runs a custom PNG publisher (enhanced)
       c. Records the /vins_estimator/odometry topic to /out/vio.csv
  2. Parse the recorded odometry stream
  3. Match predicted timestamps to GT, compute Sim(3) AND SE(3) ATE + RPE
  4. Write metrics + trajectory plot under results/vinsfusion_mclab[_<enh>]/<seq>/

Usage:
    python scripts/run_vinsfusion_mclab.py --seq mclab_1               # raw, bag replay
    python scripts/run_vinsfusion_mclab.py --all
    python scripts/run_vinsfusion_mclab.py --seq mclab_1 --images-subdir images_clahe

Notes:
  - VINS-Fusion mono-inertial outputs are in metric scale (IMU-aligned). We
    report both Sim(3) and SE(3) ATE.
  - For "raw" mode, we mount the original .bag from E:/NTNTU DATASET/subset-mclab.
  - For enhancement modes, a python publisher reads PNG from images_<enh>/ and
    publishes with corresponding IMU samples.
"""

import argparse
import json
import os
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
from src.evaluation.metrics import compute_ate, compute_rpe
from src.utils.paths import ntnu_data_root
from src.utils.trajectory import quat_to_pose_matrix

DOCKER_IMAGE   = "uwvo/vinsfusion:v1.0"
SETTINGS_HOST  = ROOT / "configs" / "vinsfusion"
RESULTS_ROOT   = ROOT / "results"
BAG_ROOT       = Path("E:/NTNTU DATASET/subset-mclab")
SUBSET3_BAG_ROOT = Path("E:/NTNTU DATASET/subset3/mclab-2023-multicam/subset-3-mocap-gt")   # NTNU subset-3 mocap trajectories
HAUD_BAG_ROOT  = Path("E:/M A L A S H/Dataset/RawBagFiles/TestBag")      # HAUD raw bags (sequence_NN.bag)
TOPICS = {"mclab": ("/alphasense_driver_ros/cam0", "/alphasense_driver_ros/imu", "MCLab_mono_inertial.yaml"),
          "haud":  ("/zed2/zed_node/left_raw/image_raw_color", "/zed2/zed_node/imu/data", "HAUD_mono_inertial.yaml")}


def dataset_of(seq: str) -> str:
    return "haud" if seq.startswith("haud_") else "mclab"


def bag_for(seq: str, enh_label: str):
    """(bag_path, bag_name) for a sequence/stream. Enhanced HAUD bags live under <ntnu_data_root>/<seq>/."""
    if dataset_of(seq) == "haud":
        if enh_label == "raw":
            p = HAUD_BAG_ROOT / f"sequence_{seq[-2:]}.bag"
        else:
            p = Path("E:/NTNTU DATASET") / seq / f"{seq}_{enh_label}.bag"
        return p, p.name
    if seq.startswith("mocap_"):                      # NTNU subset-3: raw bag in the HF layout, enhanced bags next to the extraction
        if enh_label == "raw":
            p = SUBSET3_BAG_ROOT / f"traj_{seq[-2:]}" / f"traj_{seq[-2:]}.bag"
        else:
            p = Path("E:/NTNTU DATASET") / seq / f"{seq}_{enh_label}.bag"
        return p, p.name
    name = f"{seq}.bag" if enh_label == "raw" else f"{seq}_{enh_label}.bag"
    return BAG_ROOT / seq / name, name


def load_groundtruth(seq_dir: Path):
    stamps, poses = [], []
    with open(seq_dir / "groundtruth.tum") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            v = list(map(float, line.split()))
            stamps.append(v[0])
            poses.append(v[1:8])
    return np.array(stamps), np.array(poses)


def parse_vins_csv(path: Path):
    """VINS-Fusion vio.csv columns: ts(ns), x, y, z, qw, qx, qy, qz, vx, vy, vz.

    Source: vins_estimator/src/utility/visualization.cpp (Estimator::printStatistics).
    Timestamp is in nanoseconds (the C++ writes `dStamp * 1e9`); we convert to
    seconds to match GT (TUM seconds).
    """
    if not path.exists() or path.stat().st_size == 0:
        return None
    rows = []
    for line in path.read_text(errors="ignore").splitlines():
        line = line.strip().rstrip(",")
        if not line:
            continue
        parts = line.split(",")
        if len(parts) < 8:
            continue
        try:
            v = [float(x) for x in parts[:8]]
            rows.append(v)
        except ValueError:
            continue
    if not rows:
        return None
    arr = np.array(rows)
    arr[:, 0] /= 1e9  # ns -> s
    # Cols: ts, x, y, z, qw, qx, qy, qz  → reorder to ts, x, y, z, qx, qy, qz, qw
    return np.column_stack([
        arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3],
        arr[:, 5], arr[:, 6], arr[:, 7], arr[:, 4]
    ])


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


CONFIG_OVERRIDE = None   # set by --config: name of a yaml in configs/vinsfusion to use instead of the dataset default


def play_start_offset(bag_path: Path, cam_topic: str, imu_topic: str) -> float:
    """Seconds to skip at the start of the bag so that no image precedes the first IMU message (HAUD seq 04: the IMU
    stream starts 1.2 s after the camera; VINS-Fusion cannot bootstrap on such frames). 0.0 when the IMU starts first.
    Uses the bag index only (first message per topic), so it is cheap even on multi-GB bags."""
    from rosbags.highlevel import AnyReader
    with AnyReader([bag_path]) as reader:
        hdr, recv = {}, {}
        for topic in (cam_topic, imu_topic):
            conns = [c for c in reader.connections if c.topic == topic]
            for conn, t, raw in reader.messages(connections=conns):
                m = reader.deserialize(raw, conn.msgtype)
                hdr[topic] = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9   # VINS-Fusion orders by header stamp
                recv[topic] = t; break
        if cam_topic not in hdr or imu_topic not in hdr or hdr[imu_topic] <= hdr[cam_topic]:
            return 0.0
        # skip (in bag/receive time) up to the first camera message, plus the header-stamp lead of the camera over the IMU
        return (recv[cam_topic] - reader.start_time) / 1e9 + (hdr[imu_topic] - hdr[cam_topic]) + 0.05


def run_vinsfusion(seq: str, images_subdir: str = "images"):
    enh_label = "raw" if images_subdir == "images" else images_subdir.removeprefix("images_")
    print(f"\n{'='*60}\nVINS-Fusion mono-inertial: {seq}  (enh={enh_label})\n{'='*60}")
    sys.stdout.flush()

    seq_run_label = f"vinsfusion_{dataset_of(seq)}_{enh_label}"
    cam_topic, imu_topic, cfg_name = TOPICS[dataset_of(seq)]
    if CONFIG_OVERRIDE:
        cfg_name = CONFIG_OVERRIDE
    run_out = RESULTS_ROOT / seq_run_label / seq
    run_out.mkdir(parents=True, exist_ok=True)

    # Bag selection: raw → mclab_X.bag, enhancement → mclab_X_<enh>.bag (rewritten)
    bag_path, bag_name = bag_for(seq, enh_label)
    if not bag_path.exists():
        print(f"FAIL: missing bag {bag_path}")
        print(f"      For enhancement runs, first run: "
              f"python scripts/rewrite_bag_with_enhanced.py --seq {seq} --enh {enh_label}")
        return None

    start_off = play_start_offset(bag_path, cam_topic, imu_topic)
    play_opts = f"-s {start_off:.2f} " if start_off > 0 else ""
    if start_off > 0:
        print(f"  IMU stream starts after the camera: skipping the first {start_off:.2f} s of the bag (rosbag play -s)")

    cmd = [
        "docker", "run", "--rm",
        "-v", f"{bag_path.parent.as_posix()}:/data:ro",
        "-v", f"{SETTINGS_HOST.as_posix()}:/cfg:ro",
        "-v", f"{run_out.as_posix()}:/out",
        "-w", "/out",
        DOCKER_IMAGE,
        "bash", "-c",
        "source /opt/ros/noetic/setup.bash && "
        "source /root/catkin_ws/devel/setup.bash && "
        "roscore -p 11311 >/dev/null 2>&1 & sleep 2 && "
        f"rosrun vins vins_node /cfg/{cfg_name} > /out/vins.log 2>&1 & "
        "sleep 5 && "
        "rostopic echo -p /vins_estimator/odometry > /out/odom.csv 2>/dev/null & "
        f"sleep 1 && rosbag play -d 2 {play_opts}/data/{bag_name} --clock --topics "
        f"{cam_topic} {imu_topic} && "
        "sleep 5 && pkill -f vins_node; pkill -f rostopic; pkill -f roscore; "
        "echo done"
    ]

    print("docker cmd:", " ".join(cmd[:6]) + " ...")
    sys.stdout.flush()
    log_path = run_out / "docker.log"
    t0 = time.time()
    with open(log_path, "w") as logf:
        proc = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT)
    elapsed = time.time() - t0
    print(f"docker exit={proc.returncode}, elapsed {elapsed:.1f}s; log: {log_path}")

    # VINS-Fusion writes its own vio.csv via Estimator::printStatistics.
    vio_csv = run_out / "vio.csv"
    if proc.returncode != 0 or not vio_csv.exists() or vio_csv.stat().st_size == 0:
        print(f"FAIL: no odometry produced ({vio_csv}). Inspect {log_path}.")
        return None

    pred = parse_vins_csv(vio_csv)
    if pred is None or pred.shape[0] < 10:
        print(f"FAIL: trajectory has {0 if pred is None else pred.shape[0]} poses.")
        return None
    print(f"Predicted trajectory: {pred.shape[0]} poses, ts range "
          f"{pred[0,0]:.2f}..{pred[-1,0]:.2f}")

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
        "model": "VINS-Fusion mono-inertial",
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

    aligned = ate_sim3["aligned_positions"]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(gt_xyz[:, 0], gt_xyz[:, 1], "k-", lw=1.0, label="GT")
    ax.plot(aligned[:, 0], aligned[:, 1], "r-", lw=1.0,
            label=f"VINS-Fusion (Sim3 ATE {ate_sim3['rmse']:.2f}m)")
    ax.set_aspect("equal"); ax.legend(); ax.grid(True, alpha=0.3)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.set_title(f"VINS-Fusion mono-inertial · {seq} · enh={enh_label}")
    fig.tight_layout()
    fig.savefig(run_out / "trajectory.png", dpi=120)
    plt.close(fig)

    np.savetxt(run_out / "pred_poses.txt",
               np.c_[pred[valid, 0], pred_xyz, pred_q],
               header="ts x y z qx qy qz qw", comments="")

    print(f"\n--- Results: {seq} | enh={enh_label} ---")
    print(f"  ATE Sim3 RMSE: {metrics['ate_sim3_rmse']:.3f} m  "
          f"(scale {metrics['ate_sim3_scale']:.3f})")
    print(f"  ATE SE3 RMSE:  {metrics['ate_se3_rmse']:.3f} m")
    print(f"  RPE trans:     {metrics['rpe_trans_rmse']:.4f} m/frame")
    print(f"  RPE rot:       {metrics['rpe_rot_rmse_deg']:.3f} deg/frame")
    print(f"  Tracking:      {metrics['tracking_pct']:.1f}%")
    print(f"  Wallclock:     {elapsed:.1f}s")
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq", default="mclab_1", help="mclab_1 | mclab_2 | haud_NN | mocap_NN")
    p.add_argument("--all", action="store_true")
    p.add_argument("--results-root", default=None,
                   help="Override the results root (default <repo>/results). Used by scripts/run_repeats.py "
                        "to store repeated runs under results/repeats/run_<k>/ without touching the canonical cells.")
    p.add_argument("--config", default=None, help="yaml in configs/vinsfusion to use instead of the dataset default (diagnostics)")
    p.add_argument("--images-subdir", default="images",
                   help="images, images_clahe, images_semiuir, etc.")
    args = p.parse_args()
    if args.config:
        global CONFIG_OVERRIDE
        CONFIG_OVERRIDE = args.config
    if args.results_root:
        global RESULTS_ROOT
        RESULTS_ROOT = Path(args.results_root).resolve()
        RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    if not (SETTINGS_HOST / "MCLab_mono_inertial.yaml").exists():
        sys.exit(f"missing settings: {SETTINGS_HOST}/MCLab_mono_inertial.yaml")

    seqs = ["mclab_1", "mclab_2"] if args.all else [args.seq]
    summary = []
    for s in seqs:
        m = run_vinsfusion(s, args.images_subdir)
        if m:
            summary.append(m)

    if summary:
        print("\n=== Summary ===")
        for m in summary:
            print(f"  {m['sequence']:8} enh={m['enhancement']:10} "
                  f"sim3 {m['ate_sim3_rmse']:.3f}m  se3 {m['ate_se3_rmse']:.3f}m")


if __name__ == "__main__":
    main()
