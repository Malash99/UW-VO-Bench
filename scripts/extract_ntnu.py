"""
Extract NTNU underwater dataset images from CSV (ROS bag export) to PNG files.

The NTNU dataset stores images as raw byte strings inside CSV files.
This script extracts them to individual PNG files for VO benchmarking.

Usage:
    python scripts/extract_ntnu.py
"""

import csv
import sys
import os
import ast
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm
import shutil

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils.paths import ntnu_data_root

csv.field_size_limit(sys.maxsize)

# Paths
NTNU_RAW = "D:/Operation Younas/0 Yonis Ops/younisOps/Dataset/Raw_Dataset/Dumbbell path"
OUTPUT_DIR = str(ntnu_data_root() / "dumbbell")


def extract_images_from_csv(csv_path: str, output_dir: str):
    """
    Extract images from a single CSV file.

    Returns list of (timestamp, filename) tuples.
    """
    entries = []

    with open(csv_path, "r") as f:
        reader = csv.reader(f)
        header = next(reader)

        # Find column indices
        time_idx = header.index("Time")
        height_idx = header.index("height")
        width_idx = header.index("width")
        data_idx = header.index("data")

        for row in tqdm(reader, desc=os.path.basename(os.path.dirname(csv_path))):
            timestamp = float(row[time_idx])
            h = int(row[height_idx])
            w = int(row[width_idx])

            # Parse the bytes literal string
            data_str = row[data_idx]
            raw_bytes = ast.literal_eval(data_str)
            img = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(h, w)

            # Save as PNG with timestamp as filename
            ts_str = f"{timestamp:.6f}"
            filename = f"{ts_str}.png"
            filepath = os.path.join(output_dir, filename)
            cv2.imwrite(filepath, img)

            entries.append((timestamp, filename))

    return entries


def main():
    # Create output directories
    img_dir = os.path.join(OUTPUT_DIR, "images")
    os.makedirs(img_dir, exist_ok=True)

    # Find all bag folders with camera CSVs
    raw_path = Path(NTNU_RAW)
    bag_folders = sorted(raw_path.glob("ariel_*/alphasense_driver_ros-cam0.csv"))

    print(f"Found {len(bag_folders)} bag CSVs to extract")

    all_entries = []
    for csv_path in bag_folders:
        print(f"\nExtracting: {csv_path.parent.name}")
        entries = extract_images_from_csv(str(csv_path), img_dir)
        all_entries.extend(entries)
        print(f"  -> {len(entries)} frames")

    # Sort by timestamp
    all_entries.sort(key=lambda x: x[0])

    # Save timestamps
    ts_file = os.path.join(OUTPUT_DIR, "timestamps.txt")
    with open(ts_file, "w") as f:
        for ts, fname in all_entries:
            f.write(f"{ts:.6f} {fname}\n")
    print(f"\nTimestamps saved: {ts_file}")

    # Copy GT file
    gt_src = os.path.join(NTNU_RAW, "qualisys_ariel_odom_traj_8_id6.tum")
    gt_dst = os.path.join(OUTPUT_DIR, "groundtruth.tum")
    shutil.copy2(gt_src, gt_dst)
    print(f"GT copied: {gt_dst}")

    # Summary
    print(f"\n{'='*50}")
    print(f"Extraction complete!")
    print(f"Total frames: {len(all_entries)}")
    print(f"Time range: {all_entries[0][0]:.3f} - {all_entries[-1][0]:.3f}")
    print(f"Duration: {all_entries[-1][0] - all_entries[0][0]:.1f}s")
    print(f"Images: {img_dir}")

    # Show a sample image info
    sample_img = cv2.imread(os.path.join(img_dir, all_entries[0][1]))
    print(f"Image shape: {sample_img.shape}")


if __name__ == "__main__":
    main()
