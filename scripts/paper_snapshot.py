"""
Freeze a manuscript version: git tag `paper-v<version>` + copies of the PDF, .tex, numbers.tex and the
canonical CSV into paper_assets/jirs/versions/v<version>/, and a row in versions/CHANGELOG.md.

Usage:
    python scripts/paper_snapshot.py --version 1.1 --note "added qualitative figures"
Requires a clean working tree for the paper files (commit first) and a compiled uwvo_jirs.pdf.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JIRS = ROOT / "paper_assets" / "jirs"
VERS = JIRS / "versions"


def sh(*args):
    return subprocess.run(args, cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True, help="e.g. 1.1")
    ap.add_argument("--note", required=True, help="one-line change summary for the CHANGELOG")
    a = ap.parse_args()
    v = a.version
    tag = f"paper-v{v}"
    if sh("git", "status", "--porcelain", "--", "paper_assets/jirs", "results/canonical"):
        raise SystemExit("commit the paper/canonical changes first (working tree not clean)")
    pdf = JIRS / "uwvo_jirs.pdf"
    if not pdf.exists():
        raise SystemExit("compile uwvo_jirs.pdf first")
    dst = VERS / f"v{v}"
    dst.mkdir(parents=True, exist_ok=False)
    for src, name in ((pdf, f"uwvo_jirs_v{v}.pdf"), (JIRS / "uwvo_jirs.tex", f"uwvo_jirs_v{v}.tex"),
                      (JIRS / "numbers.tex", f"numbers_v{v}.tex"),
                      (ROOT / "results" / "canonical" / "benchmark_rescored.csv", f"benchmark_rescored_v{v}.csv")):
        shutil.copy2(src, dst / name)
    commit = sh("git", "rev-parse", "--short", "HEAD")
    sh("git", "tag", "-a", tag, "-m", f"JIRS manuscript v{v}: {a.note}")
    row = f"| v{v} | {date.today()} | `{tag}` / `{commit}` | {a.note} | internal draft |\n"
    ch = VERS / "CHANGELOG.md"
    ch.write_text(ch.read_text(encoding="utf-8").rstrip("\n") + "\n" + row, encoding="utf-8")
    print(f"frozen {dst.relative_to(ROOT)}  tag {tag} @ {commit}; CHANGELOG row appended (edit wording if needed)")


if __name__ == "__main__":
    main()
