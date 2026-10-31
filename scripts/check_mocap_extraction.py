"""
Sanity gate for an extracted NTNU subset-3 motion-capture sequence (mocap_NN) before any VO/VIO cell is launched.

Checks <ntnu_data_root>/<seq>/: images/*.png count, timestamps.txt consistency, image rate, IMU stream size and rate,
groundtruth.tum presence and its temporal overlap with the image stream (association would otherwise silently yield
no matches and every cell would score NO_DATA after hours of compute).

Exit 0 = pass, 1 = fail (reasons printed). Usage: python scripts/check_mocap_extraction.py --seq mocap_01
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.utils.paths import ntnu_data_root  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--min-frames", type=int, default=1000)
    args = ap.parse_args()
    d = ntnu_data_root() / args.seq
    bad = []
    n_png = len(list((d / "images").glob("*.png"))) if (d / "images").exists() else 0
    if n_png < args.min_frames:
        bad.append(f"only {n_png} png frames in {d / 'images'}")
    ts = None
    if (d / "timestamps.txt").exists():
        ts = np.loadtxt(d / "timestamps.txt", usecols=0, ndmin=1)
        if len(ts) != n_png:
            bad.append(f"timestamps.txt has {len(ts)} rows vs {n_png} png")
        if len(ts) > 2:
            hz = 1.0 / float(np.median(np.diff(ts)))
            if not 15 < hz < 35:
                bad.append(f"image rate {hz:.1f} Hz (expected ~20)")
    else:
        bad.append("timestamps.txt missing")
    imu = d / "imu_alphasense.csv"
    if imu.exists():
        n_imu = sum(1 for _ in open(imu)) - 1
        if n_imu < 10000:
            bad.append(f"imu_alphasense.csv has only {n_imu} rows")
        elif ts is not None and len(ts) > 2:
            imu_hz = n_imu / float(ts[-1] - ts[0])
            if not 150 < imu_hz < 250:
                bad.append(f"IMU rate {imu_hz:.0f} Hz over the image span (expected ~200)")
    else:
        bad.append("imu_alphasense.csv missing")
    gt = d / "groundtruth.tum"
    if gt.exists():
        g = np.loadtxt(gt)
        if g.ndim != 2 or g.shape[1] != 8 or len(g) < 100:
            bad.append(f"groundtruth.tum malformed: shape {getattr(g, 'shape', None)}")
        elif ts is not None and len(ts) > 2:
            lo, hi = max(ts[0], g[0, 0]), min(ts[-1], g[-1, 0])
            frac = (hi - lo) / (ts[-1] - ts[0]) if hi > lo else 0.0
            if frac < 0.5:
                bad.append(f"GT/image time overlap only {100 * frac:.0f}% (GT {g[0, 0]:.1f}..{g[-1, 0]:.1f}, "
                           f"images {ts[0]:.1f}..{ts[-1]:.1f})")
            else:
                print(f"GT overlap {100 * frac:.0f}% of the image span, {len(g)} GT poses, "
                      f"{1.0 / float(np.median(np.diff(g[:, 0]))):.1f} Hz median")
    else:
        bad.append("groundtruth.tum missing")
    print(f"{args.seq}: {n_png} frames, imu {'ok' if imu.exists() else 'missing'}, gt {'ok' if gt.exists() else 'missing'}")
    if bad:
        print("FAIL:\n  " + "\n  ".join(bad)); sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
