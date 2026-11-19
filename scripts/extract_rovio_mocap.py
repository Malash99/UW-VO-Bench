"""
Extract the ONLINE ROVIO estimate recorded in the motion-capture bags of the NTNU dataset (topic /rovio/odometry,
"Online ROVIO estimate recorded during the run (not ground truth)" in the dataset README) to TUM files, so that it
can be scored against motion capture with the benchmark protocol (round-3 review: no measured error is attached to
the ReAqROVIO pseudo-ground-truth; the dataset ships no ReAqROVIO baseline for the motion-capture subset).

    python scripts/extract_rovio_mocap.py

Writes results/mocap/rovio_online/<mocap_01|mocap_02>/rovio_odometry.tum   (ts x y z qx qy qz qw, header stamps)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore

ROOT = Path(__file__).resolve().parent.parent
BAGS = {"mocap_01": Path("E:/NTNTU DATASET/subset3/mclab-2023-multicam/subset-3-mocap-gt/traj_01/traj_01.bag"),
        "mocap_02": Path("E:/NTNTU DATASET/subset3/mclab-2023-multicam/subset-3-mocap-gt/traj_02/traj_02.bag")}
TOPIC = "/rovio/odometry"


def main():
    ts_ = get_typestore(Stores.ROS1_NOETIC)
    for seq, bag in BAGS.items():
        out = ROOT / "results" / "mocap" / "rovio_online" / seq
        out.mkdir(parents=True, exist_ok=True)
        rows = []
        with Reader(bag) as r:
            conns = [c for c in r.connections if c.topic == TOPIC]
            if not conns:
                print(seq, "no", TOPIC); continue
            frame = child = None
            for c, t, raw in r.messages(connections=conns):
                m = ts_.deserialize_ros1(raw, c.msgtype)
                st = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
                p, q = m.pose.pose.position, m.pose.pose.orientation
                rows.append([st, p.x, p.y, p.z, q.x, q.y, q.z, q.w, t * 1e-9])
                frame, child = m.header.frame_id, m.child_frame_id
        a = np.array(rows)
        np.savetxt(out / "rovio_odometry.tum", a[:, :8], fmt="%.9f")
        (out / "info.txt").write_text(f"bag: {bag}\ntopic: {TOPIC}\nmessages: {len(a)}\nframe_id: {frame}\nchild_frame_id: {child}\n"
                                      f"header-stamp span: {a[0, 0]:.3f} .. {a[-1, 0]:.3f}\n"
                                      f"median (receive - header) [s]: {np.median(a[:, 8] - a[:, 0]):.4f}\n")
        print(seq, len(a), "poses", frame, child, "median latency", np.median(a[:, 8] - a[:, 0]))


if __name__ == "__main__":
    sys.exit(main())
