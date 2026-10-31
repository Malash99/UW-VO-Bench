"""
Extract IMU and barometer data from NTNU MCLab ROS bags.

Extracts to CSV alongside previously extracted images:
  imu_alphasense.csv   -- /alphasense_driver_ros/imu  (~200 Hz)
  imu_pixhawk.csv      -- /mavros/imu/data            (~20 Hz)
  barometer.csv        -- /mavros/imu/static_pressure (~50 Hz)
  rangefinder.csv      -- /mavros/rangefinder/rangefinder (~50 Hz)

CSV formats:
  IMU:        timestamp, ax, ay, az, wx, wy, wz, qx, qy, qz, qw
  Barometer:  timestamp, pressure_pa, variance
  Rangefinder: timestamp, range_m, min_range_m, max_range_m

Usage:
    python scripts/extract_ntnu_mclab_sensors.py
    python scripts/extract_ntnu_mclab_sensors.py --bag mclab_1
    python scripts/extract_ntnu_mclab_sensors.py --bag mclab_2 --no-pixhawk
"""

import argparse
import csv
import os
import sys
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils.paths import ntnu_data_root

MCLAB_ROOT = "E:/NTNTU DATASET/subset-mclab"
SUBSET3_ROOT = "E:/NTNTU DATASET/subset3/mclab-2023-multicam/subset-3-mocap-gt"
OUTPUT_ROOT = str(ntnu_data_root())

BAGS = {
    "mclab_1": {
        "bag": f"{MCLAB_ROOT}/mclab_1/mclab_1.bag",
        "output": f"{OUTPUT_ROOT}/mclab_1",
    },
    "mclab_2": {
        "bag": f"{MCLAB_ROOT}/mclab_2/mclab_2.bag",
        "output": f"{OUTPUT_ROOT}/mclab_2",
    },
    **{f"mocap_{i:02d}": {
        "bag": f"{SUBSET3_ROOT}/traj_{i:02d}/traj_{i:02d}.bag",
        "output": f"{OUTPUT_ROOT}/mocap_{i:02d}",
    } for i in range(1, 7)},
}

TOPICS = {
    "imu_alphasense": "/alphasense_driver_ros/imu",
    "imu_pixhawk":    "/mavros/imu/data",
    "barometer":      "/mavros/imu/static_pressure",
    "rangefinder":    "/mavros/rangefinder/rangefinder",
}


def extract_imu(reader, typestore, topic, output_path):
    from rosbags.rosbag1 import Reader

    conns = [c for c in reader.connections if c.topic == topic]
    if not conns:
        print(f"  WARNING: topic {topic} not found — skipping")
        return 0

    conn = conns[0]
    print(f"  {topic}: {conn.msgcount} messages -> {os.path.basename(output_path)}")

    rows = []
    for _, _, rawdata in tqdm(
        reader.messages(connections=[conn]),
        total=conn.msgcount,
        desc=f"  IMU {os.path.basename(output_path)}",
        leave=False,
    ):
        msg = typestore.deserialize_ros1(rawdata, conn.msgtype)
        ts = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        ax = msg.linear_acceleration.x
        ay = msg.linear_acceleration.y
        az = msg.linear_acceleration.z
        wx = msg.angular_velocity.x
        wy = msg.angular_velocity.y
        wz = msg.angular_velocity.z
        qx = msg.orientation.x
        qy = msg.orientation.y
        qz = msg.orientation.z
        qw = msg.orientation.w
        rows.append((ts, ax, ay, az, wx, wy, wz, qx, qy, qz, qw))

    rows.sort(key=lambda r: r[0])

    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "ax", "ay", "az", "wx", "wy", "wz",
                         "qx", "qy", "qz", "qw"])
        for row in rows:
            writer.writerow([f"{row[0]:.9f}"] + [f"{v:.9f}" for v in row[1:]])

    return len(rows)


def extract_barometer(reader, typestore, output_path):
    topic = TOPICS["barometer"]
    conns = [c for c in reader.connections if c.topic == topic]
    if not conns:
        print(f"  WARNING: topic {topic} not found — skipping")
        return 0

    conn = conns[0]
    print(f"  {topic}: {conn.msgcount} messages -> {os.path.basename(output_path)}")

    rows = []
    for _, _, rawdata in tqdm(
        reader.messages(connections=[conn]),
        total=conn.msgcount,
        desc="  Barometer",
        leave=False,
    ):
        msg = typestore.deserialize_ros1(rawdata, conn.msgtype)
        ts = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        rows.append((ts, msg.fluid_pressure, msg.variance))

    rows.sort(key=lambda r: r[0])

    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "pressure_pa", "variance"])
        for ts, p, v in rows:
            writer.writerow([f"{ts:.9f}", f"{p:.6f}", f"{v:.6f}"])

    return len(rows)


def extract_rangefinder(reader, typestore, output_path):
    topic = TOPICS["rangefinder"]
    conns = [c for c in reader.connections if c.topic == topic]
    if not conns:
        print(f"  WARNING: topic {topic} not found — skipping")
        return 0

    conn = conns[0]
    print(f"  {topic}: {conn.msgcount} messages -> {os.path.basename(output_path)}")

    rows = []
    for _, _, rawdata in tqdm(
        reader.messages(connections=[conn]),
        total=conn.msgcount,
        desc="  Rangefinder",
        leave=False,
    ):
        msg = typestore.deserialize_ros1(rawdata, conn.msgtype)
        ts = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        rows.append((ts, msg.range, msg.min_range, msg.max_range))

    rows.sort(key=lambda r: r[0])

    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "range_m", "min_range_m", "max_range_m"])
        for ts, r, mn, mx in rows:
            writer.writerow([f"{ts:.9f}", f"{r:.6f}", f"{mn:.6f}", f"{mx:.6f}"])

    return len(rows)


def extract_bag(bag_name: str, skip_pixhawk: bool = False):
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore

    typestore = get_typestore(Stores.ROS1_NOETIC)

    info = BAGS[bag_name]
    bag_path = info["bag"]
    output_dir = info["output"]

    if not os.path.exists(bag_path):
        print(f"ERROR: bag not found: {bag_path}")
        return

    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Extracting sensors: {bag_name}")
    print(f"Bag: {bag_path}")
    print(f"Output: {output_dir}")
    print(f"{'='*60}")

    reader = Reader(bag_path)
    reader.open()

    counts = {}

    # Alphasense IMU (~200 Hz)
    counts["imu_alphasense"] = extract_imu(
        reader, typestore,
        TOPICS["imu_alphasense"],
        os.path.join(output_dir, "imu_alphasense.csv"),
    )

    # Pixhawk IMU (~20 Hz) — optional
    if not skip_pixhawk:
        counts["imu_pixhawk"] = extract_imu(
            reader, typestore,
            TOPICS["imu_pixhawk"],
            os.path.join(output_dir, "imu_pixhawk.csv"),
        )

    # Barometer / pressure (~50 Hz)
    counts["barometer"] = extract_barometer(
        reader, typestore,
        os.path.join(output_dir, "barometer.csv"),
    )

    # Rangefinder / depth sensor (~50 Hz)
    counts["rangefinder"] = extract_rangefinder(
        reader, typestore,
        os.path.join(output_dir, "rangefinder.csv"),
    )

    reader.close()

    print(f"\nDone — {bag_name}:")
    for name, count in counts.items():
        print(f"  {name:20s}: {count:6d} rows")


def main():
    parser = argparse.ArgumentParser(
        description="Extract IMU + barometer from NTNU MCLab ROS bags"
    )
    parser.add_argument("--bag", choices=[*BAGS.keys(), "all"],
                        default="all", help="Which bag to extract (default: all)")
    parser.add_argument("--no-pixhawk", action="store_true",
                        help="Skip Pixhawk IMU extraction")
    args = parser.parse_args()

    bags = ["mclab_1", "mclab_2"] if args.bag == "all" else [args.bag]

    for bag_name in bags:
        extract_bag(bag_name, skip_pixhawk=args.no_pixhawk)

    print(f"\n{'='*60}")
    print("All sensor extractions complete!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
