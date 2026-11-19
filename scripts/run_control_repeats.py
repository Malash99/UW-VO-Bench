"""
Repeated runs of the resample-only CONTROL cells (round-3 review: the four control cells were single runs).

Runs ORB-SLAM3 and VINS-Fusion mono-inertial N times on the resample-only stream (images_resample) of both
MCLab sequences, sequentially, and stores every run under

    results/control_repeats/run_<k>/<system>_mclab_resample/<seq>/

The single-run control cells in results/<system>_mclab_resample/ are NOT touched.
Score with:  python scripts/rescore_control_repeats.py

Usage:  python scripts/run_control_repeats.py --n 5
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BAG_ROOT = Path("E:/NTNTU DATASET/subset-mclab")
REP_ROOT = ROOT / "results" / "control_repeats"
LOG = REP_ROOT / "progress.jsonl"
SEQS = ["mclab_1", "mclab_2"]


def log(**kw):
    kw["time"] = datetime.now().isoformat(timespec="seconds")
    REP_ROOT.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as f:
        f.write(json.dumps(kw) + "\n")
    print(json.dumps(kw)); sys.stdout.flush()


def sh(cmd):
    print("  $", " ".join(map(str, cmd))); sys.stdout.flush()
    return subprocess.run(cmd).returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--systems", default="orbslam3,vinsfusion")
    ap.add_argument("--keep-bags", action="store_true")
    a = ap.parse_args()
    systems = a.systems.split(",")
    for seq in SEQS:
        if not (Path("E:/NTNTU DATASET") / seq / "images_resample").exists():
            log(event="ERROR", msg=f"missing images_resample for {seq}"); return 1
    if "vinsfusion" in systems:
        for seq in SEQS:
            bag = BAG_ROOT / seq / f"{seq}_resample.bag"
            if not bag.exists():
                log(event="rewrite_bag", seq=seq)
                if sh([sys.executable, "scripts/rewrite_bag_with_enhanced.py", "--seq", seq, "--enh", "resample"]) != 0 or not bag.exists():
                    log(event="ERROR", msg=f"could not build resample bag for {seq}"); return 1
    for k in range(a.start, a.n + 1):
        for system in systems:
            for seq in SEQS:
                out_root = REP_ROOT / f"run_{k}"
                done = out_root / f"{system}_mclab_resample" / seq / "metrics.json"
                label = dict(run=k, system=system, seq=seq)
                if done.exists():
                    log(event="skip_done", **label); continue
                script = "scripts/run_orbslam3_mclab.py" if system == "orbslam3" else "scripts/run_vinsfusion_mclab.py"
                log(event="start", **label)
                t0 = time.time()
                rc = sh([sys.executable, script, "--seq", seq, "--images-subdir", "images_resample",
                         "--results-root", str(out_root)])
                log(event="end", rc=rc, wall_s=round(time.time() - t0, 1), **label)
    if not a.keep_bags:
        for seq in SEQS:
            b = BAG_ROOT / seq / f"{seq}_resample.bag"
            if b.exists():
                b.unlink(); log(event="deleted_bag", path=str(b))
    log(event="ALLDONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
