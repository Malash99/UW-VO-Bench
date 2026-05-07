"""
Sequentially run the VINS-Fusion enhancement matrix on MCLab.

For each (seq, enh) pair:
  1. If enhanced bag does not exist, rewrite from raw (.bag → ~15 GB cost).
  2. Run VINS-Fusion against the enhanced bag (~9-15 min).
  3. Delete the enhanced bag to free disk (15 GB recovered).

The purpose of running things sequentially (not in parallel with rewrite jobs)
is to avoid disk-IO contention on E:. Parallel runs degraded scale init
catastrophically (mclab_1+CLAHE+Sharpen failed with scale=0 on first attempt
when a rewrite job was running on the same drive).

Usage:
    python scripts/run_vinsfusion_enhancement_matrix.py --enhancements all
    python scripts/run_vinsfusion_enhancement_matrix.py --enhancements clahesharpen,semiuir
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BAG_ROOT = Path("E:/NTNTU DATASET/subset-mclab")

ENHANCEMENTS = ["clahe", "hedenoise", "clahesharpen", "funiegan", "ushape", "semiuir"]
SEQUENCES = ["mclab_1", "mclab_2"]


def run(cmd, **kw):
    print(f"  $ {' '.join(cmd)}")
    return subprocess.run(cmd, **kw)


def process(seq: str, enh: str, keep_bag: bool):
    bag = BAG_ROOT / seq / f"{seq}_{enh}.bag"
    metrics = ROOT / "results" / f"vinsfusion_mclab_{enh}" / seq / "metrics.json"
    if metrics.exists():
        print(f"[{seq}/{enh}] SKIP (metrics already exist)")
        return

    # 1. Rewrite bag if needed
    if not bag.exists():
        print(f"[{seq}/{enh}] rewrite bag")
        rc = run([sys.executable, "scripts/rewrite_bag_with_enhanced.py",
                  "--seq", seq, "--enh", enh])
        if rc.returncode != 0:
            print(f"[{seq}/{enh}] rewrite FAILED")
            return

    # 2. Run VINS-Fusion
    print(f"[{seq}/{enh}] run VINS-Fusion")
    rc = run([sys.executable, "scripts/run_vinsfusion_mclab.py",
              "--seq", seq, "--images-subdir", f"images_{enh}"])
    if rc.returncode != 0:
        print(f"[{seq}/{enh}] VINS-Fusion FAILED")

    # 3. Delete enhanced bag (free 15 GB)
    if not keep_bag and bag.exists():
        size_gb = bag.stat().st_size / 1e9
        bag.unlink()
        print(f"[{seq}/{enh}] deleted bag ({size_gb:.1f} GB freed)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--enhancements", default="all",
                   help="comma-separated subset of enhancements (or 'all')")
    p.add_argument("--seqs", default="all",
                   help="comma-separated subset of sequences (or 'all')")
    p.add_argument("--keep-bag", action="store_true",
                   help="don't delete enhanced bags after VINS run")
    args = p.parse_args()

    enhs = ENHANCEMENTS if args.enhancements == "all" \
        else args.enhancements.split(",")
    seqs = SEQUENCES if args.seqs == "all" else args.seqs.split(",")

    for enh in enhs:
        for seq in seqs:
            print(f"\n=== {seq} × {enh} ===")
            process(seq, enh, keep_bag=args.keep_bag)


if __name__ == "__main__":
    main()
