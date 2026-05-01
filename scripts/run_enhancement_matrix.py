"""
Run a model x enhancement matrix on MCLab 1+2.

Usage:
    python scripts/run_enhancement_matrix.py --model droid
    python scripts/run_enhancement_matrix.py --model dpvo
    python scripts/run_enhancement_matrix.py --model both
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

METHODS = ["clahe", "he_denoise", "clahe_sharpen", "funiegan", "ushape", "semiuir"]

RUNNERS = {
    "droid": ROOT / "scripts" / "run_droid_mclab.py",
    "dpvo":  ROOT / "scripts" / "run_dpvo_mclab.py",
}


def run_one(model: str, method: str) -> bool:
    runner = RUNNERS[model]
    cmd = [sys.executable, str(runner), "--all", "--enhancement", method]
    print(f"\n{'#'*70}\n#  {model.upper()} × {method}\n{'#'*70}")
    print("  cmd:", " ".join(cmd))
    sys.stdout.flush()
    t0 = time.time()
    res = subprocess.run(cmd, cwd=str(ROOT))
    dt = time.time() - t0
    ok = res.returncode == 0
    print(f"  -> {'OK' if ok else 'FAIL'} in {dt/60:.1f} min")
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["droid", "dpvo", "both"], default="both")
    p.add_argument("--methods", nargs="+", default=METHODS,
                   help=f"subset of {METHODS}")
    args = p.parse_args()

    models = ["droid", "dpvo"] if args.model == "both" else [args.model]
    summary = []
    for model in models:
        for method in args.methods:
            ok = run_one(model, method)
            summary.append((model, method, ok))

    print("\n" + "=" * 70)
    print("MATRIX SUMMARY")
    print("=" * 70)
    for model, method, ok in summary:
        flag = "OK " if ok else "FAIL"
        print(f"  [{flag}] {model:>5}  {method}")


if __name__ == "__main__":
    main()
