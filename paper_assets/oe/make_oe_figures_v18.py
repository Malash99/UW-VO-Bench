"""Redrawn Fig. 1 (image streams) and Fig. 2 (evaluation pipeline) after the Round-2 review (v1.8).

Design rules (review Part D 6.4): vector PDF, sans-serif >= 8 pt at the printed width (6.7 in), short labels,
colour-vision-safe tints (never colour alone: every box also carries a text label), detail in the caption.

    python paper_assets/oe/make_oe_figures_v18.py

Outputs in paper_assets/oe/figures/: image_streams_v18, pipeline_v18 (pdf + png).
Every image is a real dataset frame (MC-1 frame 3000) processed with the same code as the benchmark; the
Laplacian variances printed under the panels are computed from those images.
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from src.utils.enhance import ENHANCERS  # noqa: E402
from src.utils.paths import ntnu_data_root  # noqa: E402
from src.utils.undistort import build_undistort_maps, undistort_image  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "pdf.fonttype": 42})
BOX = "#E69F00"   # Okabe-Ito orange, used for the crop marker


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig); print("wrote", stem)


# ---------------------------------------------------------------- Fig. 1  image streams
def load_streams(seq="mclab_1", frame_idx=3000):
    root = ntnu_data_root() / seq
    cfg = yaml.safe_load(open(ROOT / "configs" / "paths.yaml"))["ntnu_mclab_intrinsics_underwater"]
    K = np.array([[cfg["fx"], 0, cfg["cx"]], [0, cfg["fy"], cfg["cy"]], [0, 0, 1]], dtype=np.float64)
    D = np.array(cfg["distortion_coeffs"], dtype=np.float64)
    _, m1, m2 = build_undistort_maps(K, D, (cfg["width"], cfg["height"]))
    files = sorted((root / "images").glob("*.png")); fname = files[frame_idx].name
    und = undistort_image(cv2.imread(str(files[frame_idx]), cv2.IMREAD_GRAYSCALE), m1, m2)
    panels = [("Raw", "native", und)]
    for key, lab in (("clahe", "CLAHE"), ("he_denoise", "HE+Denoise"), ("clahe_sharpen", "CLAHE+Sharpen")):
        panels.append((lab, "native", ENHANCERS[key](und)))
    for sub, lab in (("images_funiegan", "FUnIE-GAN"), ("images_ushape", "U-Shape"), ("images_semiuir", "Semi-UIR")):
        p = root / sub / fname
        if not p.exists():
            c = sorted((root / sub).glob("*.png")); p = c[frame_idx]
        im = cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB)
        panels.append((lab, "256", undistort_image(im, m1, m2)))
    return panels


def lap_var(im):
    g = im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def fig_streams():
    panels = load_streams()
    H, W = panels[0][2].shape[:2]
    x0, x1, y0, y1 = int(.40 * W), int(.66 * W), int(.60 * H), int(.84 * H)    # floor-texture crop
    fig = plt.figure(figsize=(6.7, 6.4))
    gs = fig.add_gridspec(4, 4, height_ratios=[1, 1, 1, 1], hspace=0.17, wspace=0.05,
                          left=0.0, right=1.0, top=0.97, bottom=0.0)
    slot = [(0, i) for i in range(4)] + [(2, i) for i in range(3)]
    for (lab, res, im), (r, c) in zip(panels, slot):
        ax = fig.add_subplot(gs[r, c]); ax.imshow(im, cmap="gray" if im.ndim == 2 else None, vmin=0, vmax=255)
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=BOX, lw=1.4)); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(False)
        ax.set_title(lab, fontsize=10, fontweight="bold", pad=3)
        ax.text(0.5, -0.03, f"Laplacian var. {lap_var(im):.0f}", transform=ax.transAxes, ha="center", va="top", fontsize=8)
        ax2 = fig.add_subplot(gs[r + 1, c]); ax2.imshow(im[y0:y1, x0:x1], cmap="gray" if im.ndim == 2 else None,
                                                       vmin=0, vmax=255, interpolation="bicubic")
        ax2.set_xticks([]); ax2.set_yticks([])
        for s in ax2.spines.values(): s.set_edgecolor(BOX); s.set_linewidth(1.6)
    # key in the eighth slot
    k = fig.add_subplot(gs[2:4, 3]); k.axis("off"); k.set_xlim(0, 1); k.set_ylim(0, 1)
    k.add_patch(Rectangle((0.02, 0.80), 0.16, 0.10, fill=False, ec=BOX, lw=1.6))
    k.text(0.24, 0.85, "region enlarged\nin the row below", va="center", fontsize=9.5)
    k.text(0.02, 0.60, "Top: native\nresolution (raw +\n3 classical)", va="center", fontsize=9.5)
    k.text(0.02, 0.36, "Bottom: networks at\n256×256, upsampled;\ngrey input fed as\n3 channels", va="center", fontsize=9.5)
    k.text(0.02, 0.08, "Laplacian var.:\nfull-frame sharpness\n(higher = finer detail)", va="center", fontsize=9.5)
    save(fig, "image_streams_v18")


# ---------------------------------------------------------------- Fig. 2  evaluation pipeline
C = {"data": "#EDEDED", "stream": "#FFFFFF", "learned": "#DCEBF8", "inert": "#EFE3F6", "gate": "#FFF1D6", "align": "#E3F2E8"}


def box(ax, x, y, w, h, head, lines, fc, num=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.06", fc=fc, ec="0.2", lw=1.0))
    ax.text(x + 0.16, y + h - 0.15, head, fontsize=9, fontweight="bold", va="top", ha="left")
    ax.text(x + 0.16, y + h - 0.48, "\n".join(lines), fontsize=8, va="top", ha="left", linespacing=1.3)
    if num is not None:
        ax.add_patch(Circle((x - 0.02, y + h + 0.0), 0.17, fc="0.15", ec="white", lw=1.2, zorder=5, clip_on=False))
        ax.text(x - 0.02, y + h + 0.0, str(num), color="white", fontsize=9, fontweight="bold", ha="center", va="center", zorder=6)


def arrow(ax, p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, lw=1.5, color="0.15", shrinkA=0, shrinkB=0))


def fig_pipeline():
    with open(ROOT / "results" / "canonical" / "mocap_rescored.csv", encoding="utf-8", errors="replace") as f:
        n_mocap = sum(r["seq"].startswith(("dumbbell", "haud_", "mocap_")) for r in csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(6.7, 5.9)); ax.set_xlim(-0.3, 10.0); ax.set_ylim(0, 8.9); ax.axis("off")
    w, h = 3.05, 2.6; xs = [0.1, 3.475, 6.85]; yt, ym = 5.95, 2.95
    box(ax, xs[0], yt, w, h, "Vehicle data", ["NTNU MC-Lab ROV", "cam0 20 Hz, 720×540", "IMU 200 Hz", "Underwater calibration"], C["data"], 1)
    box(ax, xs[1], yt, w, h, "Seven streams", ["Native resolution:", " raw, CLAHE, HE+Denoise,", " CLAHE+Sharpen", "256×256 networks:", " FUnIE-GAN, U-Shape,", " Semi-UIR"], C["stream"], 2)
    box(ax, xs[2], yt, w, h, "Five estimators", ["Learned VO (scale-free):", " TartanVO, DPVO,", " DROID-SLAM", "Mono-inertial (metric):", " ORB-SLAM3, VINS-Fusion"], C["learned"], 3)
    box(ax, xs[0], ym, w, h, "Reference", ["MC-1/2: ReAqROVIO pGT", "MoCap-1/2, Dumbbell:", " Qualisys", "HAUD: 150 Hz mocap"], C["data"])
    box(ax, xs[1], ym, w, h, "Alignment", ["Umeyama Sim(3): shape", "Umeyama SE(3): metric", "ŝ = reference / estimate"], C["align"], 5)
    box(ax, xs[2], ym, w, h, "Association, gates", ["Match ≤ 50 ms to ref.", "Time yield ≥ 0.5", "Collapse: ATE ≥ 0.9·spread", "or ŝ < 0.01 (divergence)", "Scale flag: ŝ ∉ [0.1, 10]"], C["gate"], 4)
    box(ax, xs[0], 0.6, 4.7, 1.75, "Scale-free VO reads", ["Sim(3) ATE (shape), ŝ, RPE 1 s;", "SE(3) ATE = cost of scale error"], C["learned"], 6)
    box(ax, 5.15, 0.6, 4.75, 1.75, "Monocular-inertial reads", ["SE(3) ATE (metric), ŝ ≈ 1;", "Sim(3) ATE (shape); pass rate"], C["inert"])
    arrow(ax, (xs[0] + w, yt + h / 2), (xs[1], yt + h / 2)); arrow(ax, (xs[1] + w, yt + h / 2), (xs[2], yt + h / 2))
    arrow(ax, (xs[2] + w / 2, yt), (xs[2] + w / 2, ym + h))
    arrow(ax, (xs[2], ym + h / 2), (xs[1] + w, ym + h / 2)); arrow(ax, (xs[0] + w, ym + h / 2), (xs[1], ym + h / 2))
    arrow(ax, (4.3, ym), (3.2, 2.35)); arrow(ax, (6.2, ym), (7.3, 2.35))
    ax.text(5.0, 0.15, f"70 grid cells  ·  4 resample controls  ·  40 repeated inertial runs  ·  {n_mocap} motion-capture cells",
            ha="center", va="center", fontsize=8.5, style="italic")
    save(fig, "pipeline_v18")


# ---------------------------------------------------------------- Fig. 9  motion-capture validation (legend outside the data)
def fig_mocap():
    import make_oe_figures_review as r
    mpf, fnum, read = r.mpf, r.fnum, r.read
    rows = [x for x in read("mocap_rescored.csv") if x["seq"].startswith(("dumbbell", "haud_", "mocap_"))]
    src = {"dumbbell": ("Dumbbell", "o"), "haud": ("HAUD", "s"), "mocap": ("MoCap-1/2", "^")}
    systems = ["TartanVO (scale-free)", "DPVO", "DROID-SLAM", r.ORB, r.VINS]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.2, 4.3), gridspec_kw={"width_ratios": [1.2, 1]})
    for x in rows:
        if x["status"] in ("FAIL_YIELD", "FAIL_SCALE", "FAIL_CRASH", "NO_DATA"):
            continue
        k = x["seq"].split("_")[0]
        ax.plot(fnum(x["ate_sim3_rmse"]), fnum(x["ate_se3_rmse"]), src[k][1], ms=7, color=mpf.COLORS[x["method"]], mec="black", mew=0.5, alpha=0.9)
    lim = (0.01, 200); ax.plot(lim, lim, ls="--", color="0.5", lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.01, 10); ax.set_ylim(lim)
    ax.set_xlabel("Sim(3) ATE [m] (shape)", fontsize=9.5); ax.set_ylabel("SE(3) ATE [m] (metric)", fontsize=9.5)
    ax.set_title("Cells passing the gates (scale-flagged included)", fontsize=10); ax.grid(lw=0.3, alpha=0.5); ax.tick_params(labelsize=9)
    for i, m in enumerate(systems):
        rr = [x for x in rows if x["method"] == m]; ok = [x for x in rr if x["status"] in ("OK", "SCALEOUT")]; nf = len(rr) - len(ok)
        xs = i + np.linspace(-0.25, 0.25, max(len(ok), 1))
        for xi, x in zip(xs, ok):
            ax2.plot(xi, fnum(x["scale"]), src[x["seq"].split("_")[0]][1], ms=6.5, color=mpf.COLORS[m], mec="black", mew=0.5)
        ax2.text(i, 60, f"{len(ok)}/{len(rr)}\npass", ha="center", va="center", fontsize=9, color=r.FAIL_COLOR if nf else "0.3")
    ax2.axhline(1.0, color="0.5", lw=0.8, ls="--"); ax2.set_yscale("log"); ax2.set_ylim(0.003, 150)
    ax2.set_xticks(range(5)); ax2.set_xticklabels(["TartanVO", "DPVO", "DROID-\nSLAM", "ORB-\nSLAM3", "VINS-\nFusion"], fontsize=9)
    ax2.set_xlim(-0.6, 4.6); ax2.set_ylabel("alignment scale $\\hat{s}$ (log)", fontsize=9.5); ax2.set_title("Scale factor", fontsize=10)
    ax2.grid(axis="y", lw=0.3, alpha=0.5); ax2.tick_params(axis="y", labelsize=9)
    from matplotlib.patches import Patch
    h_src = [plt.Line2D([], [], marker=mk, ls="", ms=7, color="0.8", mec="black", mew=0.5, label=lab) for lab, mk in src.values()]
    h_sys = [Patch(fc=mpf.COLORS[m], ec="black", lw=0.5, label=mpf.SHORT[m]) for m in systems]
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    l1 = fig.legend(handles=h_src, loc="lower center", bbox_to_anchor=(0.5, 0.065), ncol=3, frameon=False, fontsize=9, title="Marker = sequence source", title_fontsize=8.5, alignment="center")
    fig.legend(handles=h_sys, loc="lower center", bbox_to_anchor=(0.5, -0.01), ncol=5, frameon=False, fontsize=9, columnspacing=1.2, handlelength=1.3)
    save(fig, "mocap_validation_v18")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    fig_streams(); fig_pipeline(); fig_mocap()
