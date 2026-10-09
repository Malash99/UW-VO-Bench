"""
Materialize classical enhancements (CLAHE, HE+Denoise, CLAHE+Sharpen) as PNG
folders alongside the raw images. Required for ORB-SLAM3 (which reads from
disk via mono_inertial_euroc), unlike runtime-applied learning models.

Output layout (per sequence):
    E:/NTNTU DATASET/<seq>/images_clahe/*.png
    E:/NTNTU DATASET/<seq>/images_hedenoise/*.png
    E:/NTNTU DATASET/<seq>/images_clahesharpen/*.png

Usage: python scripts/materialize_classical_enhancements.py --all
"""
import argparse
import sys
from pathlib import Path
import cv2
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.utils.enhance import enhance_clahe, enhance_he_denoise, enhance_clahe_sharpen
from src.utils.paths import ntnu_data_root

ENHANCERS = {
    "clahe":         ("images_clahe",         enhance_clahe),
    "hedenoise":     ("images_hedenoise",     enhance_he_denoise),
    "clahesharpen":  ("images_clahesharpen",  enhance_clahe_sharpen),
}


def materialize(seq: str, method: str):
    seq_dir = ntnu_data_root() / seq
    src_dir = seq_dir / "images"
    out_subdir, fn = ENHANCERS[method]
    out_dir = seq_dir / out_subdir
    out_dir.mkdir(exist_ok=True)

    pngs = sorted(src_dir.glob("*.png"))
    existing = {p.name for p in out_dir.glob("*.png")}
    todo = [p for p in pngs if p.name not in existing]
    if not todo:
        print(f"  {seq}/{out_subdir}: already complete ({len(pngs)} images)")
        return

    print(f"  {seq}/{out_subdir}: {len(todo)} images to process")
    for p in tqdm(todo, desc=f"{seq}/{method}"):
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)    # all streams are treated as monochrome
        out = fn(img)
        cv2.imwrite(str(out_dir / p.name), out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", help="mclab_1 | mclab_2 | haud_NN")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--method", choices=list(ENHANCERS.keys()) + ["all"], default="all")
    args = ap.parse_args()

    seqs = ["mclab_1", "mclab_2"] if args.all else [args.seq]
    methods = list(ENHANCERS.keys()) if args.method == "all" else [args.method]

    for seq in seqs:
        for m in methods:
            materialize(seq, m)


if __name__ == "__main__":
    main()
