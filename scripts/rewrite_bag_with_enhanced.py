"""
Rewrite an MCLab .bag with cam0 image messages replaced by enhanced PNGs.

Why: VINS-Fusion subscribes to ROS topics, not files. To benchmark enhanced
images we need them inside a bag with all original timestamps preserved.
ORB-SLAM3, by contrast, reads PNG files directly so it doesn't need this.

Output: E:/NTNTU DATASET/subset-mclab/<seq>/<seq>_<enh>.bag

Algorithm:
  1. Open input bag with rosbags.AnyReader
  2. Open output bag with rosbags.Writer
  3. For every connection, copy connection metadata
  4. Stream messages: replace cam0 image data with enhanced PNG bytes,
     preserve every other topic byte-identical
  5. Each enhanced image must encode to the same `sensor_msgs/Image` shape
     (720x540 mono8) as the original. We confirmed input is mono8.

Usage:
    python scripts/rewrite_bag_with_enhanced.py --seq mclab_1 --enh clahe
    python scripts/rewrite_bag_with_enhanced.py --all --enh-all   # 12 outputs
"""

import argparse
import sys
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.utils.paths import ntnu_data_root

CAM_TOPIC = "/alphasense_driver_ros/cam0"
BAG_ROOT = Path("E:/NTNTU DATASET/subset-mclab")
SUBSET3_BAG_ROOT = Path("E:/NTNTU DATASET/subset3/mclab-2023-multicam/subset-3-mocap-gt")

ENH_SUBDIRS = {
    "clahe":         "images_clahe",
    "hedenoise":     "images_hedenoise",
    "clahesharpen":  "images_clahesharpen",
    "funiegan":      "images_funiegan",
    "ushape":        "images_ushape",
    "semiuir":       "images_semiuir",
    "resample":      "images_resample",   # resample-only control (materialize_resample_control.py)
}


def filename_for_stamp(seq_dir: Path, subdir: str, sec_nsec: tuple[int, int]) -> Path | None:
    """The extracted PNG filenames are <sec>.<microseconds>.png — search by sec."""
    sec, nsec = sec_nsec
    micro = nsec // 1000
    candidate = seq_dir / subdir / f"{sec}.{micro:06d}.png"
    if candidate.exists():
        return candidate
    # Fall back: glob by sec prefix (handles small microsecond rounding diffs)
    matches = sorted((seq_dir / subdir).glob(f"{sec}.{micro // 1000:03d}*.png"))
    return matches[0] if matches else None


def rewrite(seq: str, enh: str):
    from rosbags.highlevel import AnyReader
    from rosbags.rosbag1 import Writer
    import importlib

    if seq.startswith("haud_"):
        in_bag = Path("E:/M A L A S H/Dataset/RawBagFiles/TestBag") / f"sequence_{seq[-2:]}.bag"
        out_bag = ntnu_data_root() / seq / f"{seq}_{enh}.bag"
        cam_topic = "/zed2/zed_node/left_raw/image_raw_color"
    else:
        in_bag = BAG_ROOT / seq / f"{seq}.bag"
        out_bag = BAG_ROOT / seq / f"{seq}_{enh}.bag"
        if seq.startswith("mocap_"):          # NTNU subset-3 (HF layout); enhanced bag next to the extraction
            in_bag = SUBSET3_BAG_ROOT / f"traj_{seq[-2:]}" / f"traj_{seq[-2:]}.bag"
            out_bag = ntnu_data_root() / seq / f"{seq}_{enh}.bag"
        cam_topic = CAM_TOPIC
    if not in_bag.exists():
        print(f"FAIL: missing {in_bag}")
        return False
    if out_bag.exists():
        print(f"SKIP: {out_bag} already exists (delete to regenerate)")
        return True

    enh_subdir = ENH_SUBDIRS[enh]
    seq_data_dir = ntnu_data_root() / seq

    print(f"Rewriting {in_bag.name} -> {out_bag.name} (cam0 <- {enh_subdir})")

    from rosbags.typesys import Stores, get_typestore
    typestore = get_typestore(Stores.ROS1_NOETIC)
    with AnyReader([in_bag]) as reader, Writer(out_bag) as writer:
        conn_map = {}
        seen = {}   # (topic, msgtype, digest) -> writer connection; HAUD bags carry duplicate /tf_static connections
        for c in reader.connections:
            msgdef_str = c.msgdef.data if hasattr(c.msgdef, "data") else str(c.msgdef)
            key = (c.topic, c.msgtype, c.digest)
            if key not in seen:
                seen[key] = writer.add_connection(
                    c.topic, c.msgtype,
                    msgdef=msgdef_str, md5sum=c.digest,
                )
            conn_map[c.id] = seen[key]
        # Pre-resolve the connection ID for cam0
        cam0_conn_ids = {c.id for c in reader.connections if c.topic == cam_topic}

        replaced = 0
        copied = 0
        missing = 0

        for connection, t, rawdata in reader.messages():
            new_conn = conn_map[connection.id]

            if connection.id in cam0_conn_ids:
                # Decode the Image message to get its header.stamp, replace .data
                msg = reader.deserialize(rawdata, connection.msgtype)
                stamp_sec = msg.header.stamp.sec
                stamp_nsec = msg.header.stamp.nanosec if hasattr(msg.header.stamp, "nanosec") else msg.header.stamp.nsec
                # Find the matching enhanced PNG
                png_path = filename_for_stamp(seq_data_dir, enh_subdir, (stamp_sec, stamp_nsec))
                if png_path is None:
                    missing += 1
                    # write the original bytes to keep timing intact
                    writer.write(new_conn, t, rawdata)
                    continue
                img = cv2.imread(str(png_path), cv2.IMREAD_GRAYSCALE)   # enhanced streams are written as mono8
                if img is None:
                    missing += 1
                    writer.write(new_conn, t, rawdata)
                    continue
                if img.ndim == 3:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                if img.shape != (msg.height, msg.width):
                    img = cv2.resize(img, (msg.width, msg.height))
                # rosbags expects msg.data as a numpy uint8 array
                import numpy as np
                msg.data = np.frombuffer(img.tobytes(), dtype=np.uint8)
                msg.encoding = "mono8"
                msg.step = msg.width
                rewritten = typestore.serialize_ros1(msg, connection.msgtype)
                writer.write(new_conn, t, rewritten)
                replaced += 1
            else:
                writer.write(new_conn, t, rawdata)
                copied += 1

        print(f"  replaced {replaced} cam0 frames, copied {copied} other msgs, missing {missing} PNG matches")
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq", help="mclab_1 | mclab_2 | haud_NN | mocap_NN")
    p.add_argument("--all", action="store_true")
    p.add_argument("--enh", choices=list(ENH_SUBDIRS.keys()))
    p.add_argument("--enh-all", action="store_true")
    args = p.parse_args()

    seqs = ["mclab_1", "mclab_2"] if args.all else [args.seq]
    enhs = list(ENH_SUBDIRS.keys()) if args.enh_all else [args.enh]

    for seq in seqs:
        for enh in enhs:
            rewrite(seq, enh)


if __name__ == "__main__":
    main()
