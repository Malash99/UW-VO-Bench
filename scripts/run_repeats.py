"""
Repeated runs of the non-deterministic inertial systems (audit 2026-09-01 / Scinito review: single runs).

Runs ORB-SLAM3 mono-inertial and VINS-Fusion mono-inertial N times on the raw and CLAHE streams of both
MCLab sequences, sequentially (VINS-Fusion is sensitive to disk contention on E:), and stores every run under

    results/repeats/run_<k>/<system>_mclab_<enh>/<seq>/          (same layout as the canonical cells)

The canonical single-run cells in results/<system>_mclab_<enh>/ are NOT touched.
Score with:  python scripts/rescore_repeats.py

Usage:
    python scripts/run_repeats.py --n 5                       # 2 systems x 2 streams x 2 seqs x 5 = 40 runs
    python scripts/run_repeats.py --n 5 --systems vinsfusion  # one system only
    python scripts/run_repeats.py --n 5 --start 3             # resume from run_3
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
REP_ROOT = ROOT / "results" / "repeats"
LOG = REP_ROOT / "progress.jsonl"

SEQS = ["mclab_1", "mclab_2"]
ENH = ["raw", "clahe"]                       # images / images_clahe


def log(**kw):
    kw["time"] = datetime.now().isoformat(timespec="seconds")
    REP_ROOT.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as f:
        f.write(json.dumps(kw) + "\n")
    print(json.dumps(kw)); sys.stdout.flush()


def sh(cmd):
    print("  $", " ".join(map(str, cmd))); sys.stdout.flush()
    return subprocess.run(cmd).returncode


def ensure_bag(seq, enh):
    if enh == "raw":
        return True
    bag = BAG_ROOT / seq / f"{seq}_{enh}.bag"
    if bag.exists():
        return True
    log(event="rewrite_bag", seq=seq, enh=enh)
    rc = sh([sys.executable, "scripts/rewrite_bag_with_enhanced.py", "--seq", seq, "--enh", enh])
    return rc == 0 and bag.exists()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--systems", default="orbslam3,vinsfusion")
    ap.add_argument("--keep-bags", action="store_true", help="do not delete the rewritten CLAHE bags at the end")
    a = ap.parse_args()
    systems = a.systems.split(",")

    # VINS-Fusion needs the CLAHE bags; build them once up front (~15 GB each, deleted at the end)
    if "vinsfusion" in systems and "clahe" in ENH:
        for seq in SEQS:
            if not ensure_bag(seq, "clahe"):
                log(event="ERROR", msg=f"could not build CLAHE bag for {seq}"); return 1

    for k in range(a.start, a.n + 1):
        for system in systems:
            for enh in ENH:
                for seq in SEQS:
                    out_root = REP_ROOT / f"run_{k}"
                    done = out_root / f"{system}_mclab_{enh}" / seq / "metrics.json"
                    label = dict(run=k, system=system, enh=enh, seq=seq)
                    if done.exists():
                        log(event="skip_done", **label); continue
                    script = "scripts/run_orbslam3_mclab.py" if system == "orbslam3" else "scripts/run_vinsfusion_mclab.py"
                    subdir = "images" if enh == "raw" else f"images_{enh}"
                    log(event="start", **label)
                    t0 = time.time()
                    rc = sh([sys.executable, script, "--seq", seq, "--images-subdir", subdir,
                             "--results-root", str(out_root)])
                    log(event="end", rc=rc, wall_s=round(time.time() - t0, 1), **label)

    if not a.keep_bags:
        for seq in SEQS:
            b = BAG_ROOT / seq / f"{seq}_clahe.bag"
            if b.exists():
                b.unlink(); log(event="deleted_bag", path=str(b))
    log(event="ALLDONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
