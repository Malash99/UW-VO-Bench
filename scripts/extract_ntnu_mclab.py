"""
Extract NTNU MCLab underwater dataset images from ROS bags.

The MCLab dataset uses ROS bag files with camera images as sensor_msgs/Image.
This script extracts cam0 images to PNG files for VO benchmarking.

Usage:
    python scripts/extract_ntnu_mclab.py
    python scripts/extract_ntnu_mclab.py --bag mclab_1
    python scripts/extract_ntnu_mclab.py --bag mclab_2
"""

import argparse
import os
import sys
import shutil
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils.paths import ntnu_data_root

# Paths
MCLAB_ROOT = "E:/NTNTU DATASET/subset-mclab"
SUBSET3_ROOT = "E:/NTNTU DATASET/subset3/mclab-2023-multicam/subset-3-mocap-gt"
OUTPUT_ROOT = str(ntnu_data_root())

BAGS = {
    "mclab_1": {
        "bag": f"{MCLAB_ROOT}/mclab_1/mclab_1.bag",
        "gt": f"{MCLAB_ROOT}/mclab_1/mclab_1_baseline.tum",
        "output": f"{OUTPUT_ROOT}/mclab_1",
    },
    "mclab_2": {
        "bag": f"{MCLAB_ROOT}/mclab_2/mclab_2.bag",
        "gt": f"{MCLAB_ROOT}/mclab_2/mclab_2_baseline.tum",
        "output": f"{OUTPUT_ROOT}/mclab_2",
    },
    # NTNU subset-3 (motion-capture ground truth, same vehicle/sensors as mclab_1/2). Sequence name mocap_NN.
    **{f"mocap_{i:02d}": {
        "bag": f"{SUBSET3_ROOT}/traj_{i:02d}/traj_{i:02d}.bag",
        "gt": f"{SUBSET3_ROOT}/traj_{i:02d}/traj_{i:02d}_mocap.tum",
        "output": f"{OUTPUT_ROOT}/mocap_{i:02d}",
    } for i in range(1, 7)},
}

CAMERA_TOPIC = "/alphasense_driver_ros/cam0"


def extract_bag(bag_name: str):
    """Extract cam0 images from a single ROS bag."""
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore

    typestore = get_typestore(Stores.ROS1_NOETIC)

    info = BAGS[bag_name]
    bag_path = info["bag"]
    gt_path = info["gt"]
    output_dir = info["output"]

    img_dir = os.path.join(output_dir, "images")
    os.makedirs(img_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Extracting: {bag_name}")
    print(f"Bag: {bag_path}")
    print(f"Output: {output_dir}")
    print(f"{'='*60}")

    # Open bag and find cam0 connection
    reader = Reader(bag_path)
    reader.open()

    cam_conns = [c for c in reader.connections if c.topic == CAMERA_TOPIC]
    if not cam_conns:
        print(f"ERROR: Topic {CAMERA_TOPIC} not found in bag!")
        reader.close()
        return

    conn = cam_conns[0]
    print(f"Camera topic: {conn.topic}, msgtype: {conn.msgtype}, count: {conn.msgcount}")

    entries = []
    for _, timestamp_ns, rawdata in tqdm(
        reader.messages(connections=[conn]),
        total=conn.msgcount,
        desc="Extracting frames",
    ):
        msg = typestore.deserialize_ros1(rawdata, conn.msgtype)

        # Get timestamp from header
        ts = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

        # Convert to image
        h, w = msg.height, msg.width
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(h, w)

        # Save as PNG
        ts_str = f"{ts:.6f}"
        filename = f"{ts_str}.png"
        filepath = os.path.join(img_dir, filename)
        cv2.imwrite(filepath, img)

        entries.append((ts, filename))

    reader.close()

    # Sort by timestamp
    entries.sort(key=lambda x: x[0])

    # Save timestamps
    ts_file = os.path.join(output_dir, "timestamps.txt")
    with open(ts_file, "w") as f:
        for ts, fname in entries:
            f.write(f"{ts:.6f} {fname}\n")

    # Copy GT file
    gt_dst = os.path.join(output_dir, "groundtruth.tum")
    shutil.copy2(gt_path, gt_dst)

    # Summary
    print(f"\nExtraction complete!")
    print(f"Total frames: {len(entries)}")
    print(f"Time range: {entries[0][0]:.3f} - {entries[-1][0]:.3f}")
    print(f"Duration: {entries[-1][0] - entries[0][0]:.1f}s")
    print(f"Images: {img_dir}")
    print(f"Timestamps: {ts_file}")
    print(f"Ground truth: {gt_dst}")

    # Show sample image info
    sample = cv2.imread(os.path.join(img_dir, entries[0][1]))
    print(f"Image shape: {sample.shape}")

    return entries


def main():
    parser = argparse.ArgumentParser(description="Extract NTNU MCLab images from ROS bags")
    parser.add_argument("--bag", choices=[*BAGS.keys(), "all"], default="all",
                        help="Which bag to extract (default: all)")
    args = parser.parse_args()

    bags_to_extract = ["mclab_1", "mclab_2"] if args.bag == "all" else [args.bag]

    for bag_name in bags_to_extract:
        extract_bag(bag_name)

    print(f"\n{'='*60}")
    print("All extractions complete!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
