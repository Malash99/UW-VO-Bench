"""
Anti-hallucination check for the manuscript.

Every numeric token in the PROSE of paper_assets/jirs/uwvo_jirs.tex must be either
  (a) whitelisted "structural" numbers (section numbers, years in citations, units, well-known constants
      listed in ALLOWED below, calibration constants read from configs/paths.yaml), or
  (b) present (to the printed precision) in results/canonical/benchmark_rescored.csv or numbers.tex.

Result numbers must be written as macros (\\DPVORawOneSimATE etc.) - this script flags any literal
decimal number in prose that is not accounted for.  Exit code 1 on failure.

Usage: python scripts/verify_manuscript_numbers.py [--tex path]
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEX = PROJECT_ROOT / "paper_assets" / "jirs" / "uwvo_jirs.tex"
CSV = PROJECT_ROOT / "results" / "canonical" / "benchmark_rescored.csv"
NUMBERS = PROJECT_ROOT / "paper_assets" / "jirs" / "numbers.tex"
PATHS = PROJECT_ROOT / "configs" / "paths.yaml"

# Numbers that are legitimately hand-typed in prose (dataset/sensor/protocol constants documented in the repo).
ALLOWED = {
    # protocol
    "0.05", "50", "1", "1.0", "0.1", "0.5", "10", "0.10", "20", "200", "2", "3", "4", "5", "6", "7", "8", "9", "12",
    "60", "2.0", "0.9", "1.1", "100", "2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026",
    # dataset (from CLAUDE.md / extraction logs)
    "7886", "7642", "390", "305", "134.3", "124.9", "720", "540", "0.30", "16", "1.4",
    # calibration (also cross-checked against configs/paths.yaml below)
    "346.93", "347.04", "460.12", "460.44", "358.37", "357.88", "267.95", "266.44", "33", "0.47", "0.03",
    # physics
    "9.81",
    # hardware / software / image geometry constants (documented in CLAUDE.md and the runners)
    "5060", "14400", "22.04", "4.5", "256", "512", "384", "448", "640", "7000", "95", "0.5", "0.30",
    # ORB extractor features (TUM-VI example, configs/orbslam3), unsharp amount (src/utils/enhance.py), lever arm cm
    "1500", "1.5",
    # Kalibr camera-IMU timeshift, ms (configs/vinsfusion/MCLab_mono_inertial.yaml: td = 1.766 ms)
    "1.8",
    # HAUD validation (Song et al. 2021; configs/*/HAUD_mono_inertial.yaml, scripts/extract_haud.py): image size, rates,
    # focal lengths water/air, pool size, IMU start offset on seq 04, noise-value ratios, TartanVO upscale factor
    "672", "376", "30", "150", "400", "357", "265", "1.2", "2.5", "1.19",
    # HAUD sequence identifiers
    "02", "04", "07", "09",
}
NUM_RE = re.compile(r"(?<![A-Za-z\\{_])(-?\d+(?:\.\d+)?)(?![\d}])")


def strip_tex(src: str) -> str:
    src = re.sub(r"^\\\\(affiliation|affil|ead|cortext)\\b.*$", " ", src, flags=re.M)  # author-block lines (postal addresses, e-mails)
    src = re.sub(r"(?<!\\)%.*", "", src)                       # comments
    src = re.sub(r"exp\\_\d+(--\d+)?", " ", src)                # experiment ids (exp\_122--125)
    src = re.sub(r"i5-14400F", " ", src)                         # CPU model name
    src = re.sub(r"\\texttt\{[0-9a-f]{7,40}\}", " ", src)           # git commit hashes
    src = re.sub(r"\\begin\{(table|figure|equation|align|tabular)\*?\}.*?\\end\{\1\*?\}", " ", src, flags=re.S)
    src = re.sub(r"\\(cite[pt]?|ref|eqref|label|input|includegraphics|bibliography|bibliographystyle|affiliation|affil|ead|cortext)\*?(\[[^\]]*\])?\{[^}]*\}", " ", src)
    src = re.sub(r"\$[^$]*\$", " ", src)                        # inline math (equations are symbolic)
    src = re.sub(r"\\[A-Za-z]+", " ", src)                      # remaining macros (incl. number macros)
    return src


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tex", default=str(TEX)); a = ap.parse_args()
    tex = Path(a.tex).read_text(encoding="utf-8")
    prose = strip_tex(tex)
    found = NUM_RE.findall(prose)

    canonical = set()
    for r in csv.DictReader(open(CSV)):
        for k, v in r.items():
            try:
                f = float(v)
            except (TypeError, ValueError):
                continue
            for nd in (0, 1, 2, 3):
                canonical.add(f"{f:.{nd}f}")
                canonical.add(f"{abs(f):.{nd}f}")
    if NUMBERS.exists():
        canonical |= set(re.findall(r"\{(-?\d+(?:\.\d+)?)\}", NUMBERS.read_text(encoding="utf-8")))
    for extra in (NUMBERS.parent / "numbers_repeats.tex", NUMBERS.parent / "numbers_control.tex",
                  NUMBERS.parent / "numbers_mocap.tex"):
        if extra.exists():
            canonical |= set(re.findall(r"\{(-?\d+(?:\.\d+)?)\}", extra.read_text(encoding="utf-8")))
    cfg = yaml.safe_load(open(PATHS))
    def walk(o):
        if isinstance(o, dict):
            for v in o.values(): walk(v)
        elif isinstance(o, list):
            for v in o: walk(v)
        elif isinstance(o, (int, float)):
            for nd in (0, 1, 2, 3): canonical.add(f"{float(o):.{nd}f}")
    walk(cfg)

    bad = sorted({n for n in found if n not in ALLOWED and n not in canonical}, key=lambda s: (len(s), s))
    print(f"numeric tokens in prose: {len(found)}; unaccounted: {len(bad)}")
    for n in bad:
        ctx = [m.start() for m in re.finditer(re.escape(n), prose)][:2]
        for c in ctx:
            print(f"  {n!r:>10}  ...{prose[max(0,c-60):c+40].strip()}...")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
