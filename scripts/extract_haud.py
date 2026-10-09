"""
Extract one sequence of HAUD (High-Accuracy Underwater Dataset for Visual-Inertial Odometry; Song et al.,
IEEE Sensors 2021, doi:10.1109/SENSORS47087.2021.9639465; Shanghai Jiao Tong University) into the same
layout the benchmark uses for the NTNU sequences:

    <ntnu_data_root>/haud_<NN>/images/<stamp>.png     left camera, RAW (distorted), 672x376, colour (BGR)
    <ntnu_data_root>/haud_<NN>/timestamps.txt         "<stamp> <file>"
    <ntnu_data_root>/haud_<NN>/groundtruth.tum        Vicon motion capture (copied from the dataset's gt_trajectory)
    <ntnu_data_root>/haud_<NN>/imu_zed2.csv           timestamp,ax,ay,az,wx,wy,wz   (from the bag, m/s^2, rad/s)

Source layout (as distributed): <haud_root>/RawBagFiles/TestBag/sequence_NN.bag, RawDataFiles/gt_trajectory/...

Usage:  python scripts/extract_haud.py --seq 9
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.utils.paths import ntnu_data_root  # noqa: E402

HAUD_ROOT = Path("E:/M A L A S H/Dataset")
CAM_TOPIC = "/zed2/zed_node/left_raw/image_raw_color"
IMU_TOPIC = "/zed2/zed_node/imu/data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, required=True)
    a = ap.parse_args()
    from rosbags.highlevel import AnyReader

    name = f"sequence_{a.seq:02d}"
    out = ntnu_data_root() / f"haud_{a.seq:02d}"
    (out / "images").mkdir(parents=True, exist_ok=True)
    bag = HAUD_ROOT / "RawBagFiles" / "TestBag" / f"{name}.bag"
    n_img, imu_rows, ts_rows = 0, [], []
    with AnyReader([bag]) as r:
        conns = [c for c in r.connections if c.topic in (CAM_TOPIC, IMU_TOPIC)]
        for c, _, raw in r.messages(connections=conns):
            m = r.deserialize(raw, c.msgtype)
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            if c.topic == IMU_TOPIC:
                imu_rows.append((t, m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z,
                                 m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z))
                continue
            ch = {"bgra8": 4, "bgr8": 3, "rgb8": 3, "rgba8": 4, "mono8": 1}[m.encoding]
            img = np.frombuffer(m.data, dtype=np.uint8).reshape(m.height, m.step // (1 if ch == 1 else 1), -1) \
                if False else np.frombuffer(m.data, dtype=np.uint8).reshape(m.height, m.width, ch)
            if m.encoding == "bgra8":
                img = img[:, :, :3]
            elif m.encoding == "rgb8":
                img = img[:, :, ::-1]
            elif m.encoding == "rgba8":
                img = img[:, :, 2::-1]
            fn = f"{t:.6f}.png"
            cv2.imwrite(str(out / "images" / fn), np.ascontiguousarray(img))
            ts_rows.append((t, fn)); n_img += 1
            if n_img % 500 == 0:
                print(f"  {n_img} frames"); sys.stdout.flush()
    ts_rows.sort()
    with open(out / "timestamps.txt", "w") as f:
        for t, fn in ts_rows:
            f.write(f"{t:.6f} {fn}\n")
    imu = np.array(sorted(imu_rows))
    np.savetxt(out / "imu_zed2.csv", imu, delimiter=",", fmt="%.9f", header="timestamp,ax,ay,az,wx,wy,wz", comments="")
    shutil.copy2(HAUD_ROOT / "RawDataFiles" / "gt_trajectory" / f"{name}_gt.txt", out / "groundtruth.tum")
    gt = np.loadtxt(out / "groundtruth.tum")
    print(f"{name}: {n_img} frames ({ts_rows[-1][0] - ts_rows[0][0]:.1f} s), {len(imu)} IMU samples "
          f"({1 / np.median(np.diff(imu[:, 0])):.0f} Hz), {len(gt)} Vicon poses -> {out}")


if __name__ == "__main__":
    main()
