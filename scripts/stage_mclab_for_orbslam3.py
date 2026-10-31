"""
Stage MCLab data into EuRoC layout for ORB-SLAM3's mono_inertial_euroc binary.

ORB-SLAM3's stock EuRoC example expects:
    <seq>/mav0/cam0/data/<timestamp_ns>.png
    <seq>/mav0/imu0/data.csv         # columns: ts_ns, wx, wy, wz, ax, ay, az
    <timestamps_file>                # one timestamp_ns per line (used as filename + time)

We materialize this view of MCLab via NTFS HARDLINKS — instant, ~no disk cost,
and points back at the real PNGs under E:\\NTNTU DATASET\\<seq>\\<images_subdir>\\.
The IMU CSV is rewritten in EuRoC column order; the original is left alone.

A separate staging dir is created per (sequence, enhancement variant) so the
matrix runs (raw / clahe / semiuir / ...) don't collide.

Usage:
    python scripts/stage_mclab_for_orbslam3.py --seq mclab_1
    python scripts/stage_mclab_for_orbslam3.py --seq mclab_1 --images-subdir images_semiuir
    python scripts/stage_mclab_for_orbslam3.py --all

Output goes under E:\\NTNTU DATASET\\<seq>\\orbslam3_staging\\<images_subdir>\\
"""

import argparse
import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.utils.paths import ntnu_data_root


def _filename_to_ns(fname: str) -> int:
    """e.g. '1725639472.534539.png' -> 1725639472534539000"""
    stem = fname[: -len(".png")]
    sec_part, micro_part = stem.split(".")
    return int(sec_part) * 1_000_000_000 + int(micro_part.ljust(6, "0")) * 1_000


def stage_sequence(seq: str, images_subdir: str = "images") -> Path:
    seq_dir = ntnu_data_root() / seq
    src_images = seq_dir / images_subdir
    src_imu = seq_dir / ("imu_zed2.csv" if seq.startswith("haud_") else "imu_alphasense.csv")
    src_ts = seq_dir / "timestamps.txt"

    if not src_images.is_dir():
        raise FileNotFoundError(f"images dir missing: {src_images}")
    if not src_imu.is_file():
        raise FileNotFoundError(f"IMU csv missing: {src_imu}")
    if not src_ts.is_file():
        raise FileNotFoundError(f"timestamps.txt missing: {src_ts}")

    stage_dir = seq_dir / "orbslam3_staging" / images_subdir
    cam_dir = stage_dir / "mav0" / "cam0" / "data"
    imu_dir = stage_dir / "mav0" / "imu0"
    cam_dir.mkdir(parents=True, exist_ok=True)
    imu_dir.mkdir(parents=True, exist_ok=True)

    # ── First valid IMU sample: images before it cannot be preintegrated and crash ORB-SLAM3 (HAUD seq 04: the IMU
    # stream starts 1.2 s after the camera). Rows with a zero/unset stamp (HAUD seqs 02, 07 carry one) are ignored.
    t_imu_first_ns = None
    with open(src_imu) as fin:
        for row in csv.DictReader(fin):
            t = float(row["timestamp"])
            if t > 1e6:
                t_imu_first_ns = int(round(t * 1_000_000_000)); break
    n_dropped_before_imu = 0

    # ── Hardlink images ── 00000.png-style or already-timestamped ───────────────
    timestamps_ns: list[int] = []
    n_linked = 0
    n_skipped = 0
    with open(src_ts) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            _, fname = parts[0], parts[1]
            ts_ns = _filename_to_ns(fname)
            if t_imu_first_ns is not None and ts_ns < t_imu_first_ns:
                n_dropped_before_imu += 1
                continue
            timestamps_ns.append(ts_ns)
            src_png = src_images / fname
            dst_png = cam_dir / f"{ts_ns}.png"
            if dst_png.exists():
                n_skipped += 1
                continue
            if not src_png.exists():
                # enhancement variants may use different naming; warn and skip
                continue
            os.link(src_png, dst_png)
            n_linked += 1

    # ── Timestamps file (one ns int per line, force LF) ─────────────────────────
    # ORB-SLAM3's LoadImages reads each line as a filename; CRLF leaves a \r
    # appended that breaks "<ts>.png" path construction. newline="" + explicit \n
    # guarantees LF on Windows.
    ts_file = stage_dir / "timestamps.txt"
    with open(ts_file, "w", newline="") as f:
        for ts in timestamps_ns:
            f.write(f"{ts}\n")

    # ── IMU CSV in EuRoC column order: ts_ns, wx, wy, wz, ax, ay, az ───────────
    imu_csv = imu_dir / "data.csv"
    n_imu = 0
    with open(src_imu) as fin, open(imu_csv, "w", newline="") as fout:
        reader = csv.DictReader(fin)
        writer = csv.writer(fout)
        writer.writerow(["#timestamp [ns]", "w_RS_S_x [rad s^-1]", "w_RS_S_y [rad s^-1]",
                         "w_RS_S_z [rad s^-1]", "a_RS_S_x [m s^-2]",
                         "a_RS_S_y [m s^-2]", "a_RS_S_z [m s^-2]"])
        for row in reader:
            t_sec = float(row["timestamp"])
            if t_sec <= 1e6:
                continue   # unset stamp
            ts_ns = int(round(t_sec * 1_000_000_000))
            writer.writerow([ts_ns, row["wx"], row["wy"], row["wz"],
                             row["ax"], row["ay"], row["az"]])
            n_imu += 1

    print(f"  staged {seq}/{images_subdir}: {n_linked} hardlinks, "
          f"{n_skipped} already present, {n_imu} IMU samples, "
          f"{n_dropped_before_imu} images before the first IMU sample dropped")
    print(f"    layout: {stage_dir}")
    print(f"    sequence path arg: {stage_dir}")
    print(f"    timestamps arg:    {ts_file}")
    return stage_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", default="mclab_1", help="mclab_1 | mclab_2 | dumbbell | haud_NN | mocap_NN")
    parser.add_argument("--images-subdir", default="images",
                        help="images, images_funiegan, images_semiuir, images_ushape, etc.")
    parser.add_argument("--all", action="store_true",
                        help="stage both sequences with the chosen --images-subdir")
    args = parser.parse_args()

    seqs = ["mclab_1", "mclab_2"] if args.all else [args.seq]
    for s in seqs:
        stage_sequence(s, args.images_subdir)


if __name__ == "__main__":
    main()
