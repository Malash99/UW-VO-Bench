"""
Resample-only CONTROL runs (exp_047 ORB-SLAM3, exp_057 VINS-Fusion): raw frames passed through the learned
networks' 256x256 down/up-sampling with no network (scripts/materialize_resample_control.py must have run).

Sequential, one Docker container at a time. Resumable (skips cells whose metrics.json exists).
Score afterwards with:  python scripts/rescore_benchmark.py --only exp_047 exp_057  (merges into the canonical CSV)

Usage:  python scripts/run_control.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BAG_ROOT = Path("E:/NTNTU DATASET/subset-mclab")
SEQS = ["mclab_1", "mclab_2"]


def sh(cmd):
    print("  $", " ".join(map(str, cmd))); sys.stdout.flush()
    return subprocess.run(cmd).returncode


def main():
    for seq in SEQS:
        if not (Path("E:/NTNTU DATASET") / seq / "images_resample").exists():
            print(f"missing images_resample for {seq}: run scripts/materialize_resample_control.py --all first"); return 1
    for seq in SEQS:                                                   # ORB-SLAM3
        if (ROOT / "results" / "orbslam3_mclab_resample" / seq / "metrics.json").exists():
            print(f"[orbslam3 {seq}] done, skip"); continue
        sh([sys.executable, "scripts/run_orbslam3_mclab.py", "--seq", seq, "--images-subdir", "images_resample"])
    for seq in SEQS:                                                   # VINS-Fusion
        if (ROOT / "results" / "vinsfusion_mclab_resample" / seq / "metrics.json").exists():
            print(f"[vinsfusion {seq}] done, skip"); continue
        bag = BAG_ROOT / seq / f"{seq}_resample.bag"
        if not bag.exists():
            if sh([sys.executable, "scripts/rewrite_bag_with_enhanced.py", "--seq", seq, "--enh", "resample"]) != 0:
                print("bag rewrite failed"); return 1
        sh([sys.executable, "scripts/run_vinsfusion_mclab.py", "--seq", seq, "--images-subdir", "images_resample"])
        if bag.exists():
            bag.unlink(); print(f"deleted {bag}")
    print("CONTROL DONE. Next: python scripts/rescore_benchmark.py --only exp_047 exp_057")
    return 0


if __name__ == "__main__":
    sys.exit(main())
