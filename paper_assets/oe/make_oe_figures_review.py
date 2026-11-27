"""Candidate figures proposed after the October 2026 review (NOT yet referenced by the manuscript).

Same colour and font conventions as scripts/make_paper_figures.py; every number comes from the canonical result
files (results/canonical/*.csv) or from the saved trajectories and references that produced them. Nothing is
simulated or digitised.

    python paper_assets/oe/make_oe_figures_review.py

Outputs (pdf + png) in paper_assets/oe/figures/:
    repeats_runs        every repeated run of the eight inertial cells as a point (answers review M9)
    mocap_validation    Sim(3) vs SE(3) error and scale on the seven motion-capture sequences (M10, M14)
    availability        emitted-pose timelines of the inertial cells against the reference-valid spans (M5, M12)
    pipeline            evaluation-pipeline schematic (M1, M4)
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import make_paper_figures as mpf  # noqa: E402  (COLORS, SHORT, SEQ_TEX)
import rescore_benchmark as rb  # noqa: E402  (_read_pred_B, GAP_MAX)
from src.utils.paths import ntnu_data_root  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
CAN = ROOT / "results" / "canonical"
ORB, VINS = "ORB-SLAM3 mono-inertial", "VINS-Fusion mono-inertial"
FAIL_COLOR = "#000000"
plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10, "axes.labelsize": 9.5, "legend.fontsize": 8.5,
                     "xtick.labelsize": 8.5, "ytick.labelsize": 8.5})


def read(name, **kw):
    with open(CAN / name, encoding=kw.pop("encoding", "utf-8"), errors="replace") as f:
        return list(csv.DictReader(f))


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight"); fig.savefig(OUT / f"{stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig); print("wrote", stem)


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


# ------------------------------------------------------------------ 1  repeated runs
def fig_repeats_runs():
    rows = read("repeats_rescored.csv")
    cells = [("raw", "mclab_1"), ("raw", "mclab_2"), ("CLAHE", "mclab_1"), ("CLAHE", "mclab_2")]
    labels = [f"{e}\n{mpf.SEQ_TEX[s]}" for e, s in cells]
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.6), sharex="col")
    for col, m in enumerate((ORB, VINS)):
        for ci, (e, s) in enumerate(cells):
            rr = [r for r in rows if r["method"] == m and r["enhancement"] == e and r["seq"] == s]
            x = ci + np.linspace(-0.18, 0.18, len(rr))
            for xi, r in zip(x, rr):
                ok = r["status"] == "OK"
                for ax, key in ((axes[0, col], "ate_sim3_rmse"), (axes[1, col], "scale")):
                    v = fnum(r[key])
                    if ok:
                        ax.plot(xi, v, "o", ms=4.5, color=mpf.COLORS[m], mec="black", mew=0.4)
                    else:
                        ax.plot(xi, {"ate_sim3_rmse": 9.0, "scale": 2.2}[key], "x", ms=6, color=FAIL_COLOR, mew=1.2)
            nf = sum(r["status"] != "OK" for r in rr)
            if nf:
                axes[0, col].text(ci, 5.2, f"{nf} of 5\nfailed", color=FAIL_COLOR, fontsize=8, ha="center", va="center")
        axes[0, col].set_title(mpf.SHORT[m])
        axes[0, col].set_yscale("log"); axes[0, col].set_ylim(0.15, 14)
        axes[0, col].set_yticks([0.2, 0.5, 1, 2, 5]); axes[0, col].set_yticklabels(["0.2", "0.5", "1", "2", "5"])
        axes[1, col].axhline(1.0, color="0.6", lw=0.6, ls="--"); axes[1, col].set_ylim(0.3, 2.4)
        axes[1, col].set_xticks(range(4)); axes[1, col].set_xticklabels(labels)
        for ax in axes[:, col]:
            ax.grid(axis="y", lw=0.3, alpha=0.5)
    axes[0, 0].set_ylabel("Sim(3) ATE [m] (log)"); axes[1, 0].set_ylabel("alignment scale $\\hat{s}$")
    h = [plt.Line2D([], [], marker="o", ls="", color="0.5", mec="black", mew=0.4, label="run passed both gates"),
         plt.Line2D([], [], marker="x", ls="", color=FAIL_COLOR, mew=1.2, label="run failed a gate (drawn at the top of the axis)")]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Five repeated runs per cell", fontsize=10); fig.tight_layout(rect=(0, 0.04, 1, 0.96)); save(fig, "repeats_runs")


# ------------------------------------------------------------------ 2  motion-capture validation
def fig_mocap_validation():
    rows = [r for r in read("mocap_rescored.csv") if r["seq"].startswith(("dumbbell", "haud_", "mocap_"))]
    src = {"dumbbell": ("Dumbbell", "o"), "haud": ("HAUD", "s"), "mocap": ("MoCap-1/2", "^")}
    systems = ["TartanVO (scale-free)", "DPVO", "DROID-SLAM", ORB, VINS]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.4), gridspec_kw={"width_ratios": [1.2, 1]})
    for r in rows:
        if r["status"] in ("FAIL_YIELD", "FAIL_SCALE", "FAIL_CRASH", "NO_DATA"):
            continue
        k = r["seq"].split("_")[0]
        ax.plot(fnum(r["ate_sim3_rmse"]), fnum(r["ate_se3_rmse"]), src[k][1], ms=5, color=mpf.COLORS[r["method"]],
                mec="black", mew=0.4, alpha=0.9)
    lim = (0.01, 200)
    ax.plot(lim, lim, ls="--", color="0.5", lw=0.7)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.01, 10); ax.set_ylim(lim)
    ax.set_xlabel("Sim(3) ATE [m]  (shape)"); ax.set_ylabel("SE(3) ATE [m]  (metric)")
    ax.set_title("Passing and scale-flagged cells, 7 motion-capture sequences")
    from matplotlib.patches import Patch
    handles = [plt.Line2D([], [], marker=mk, ls="", color="0.75", mec="black", mew=0.4, label=lab) for lab, mk in src.values()]
    handles += [Patch(color=mpf.COLORS[m], label=mpf.SHORT[m]) for m in systems]
    ax.legend(handles=handles, frameon=False, ncol=2, loc="upper left", fontsize=7.5)
    ax.grid(lw=0.3, alpha=0.5)
    # right: scale factor per system, failures counted
    for i, m in enumerate(systems):
        rr = [r for r in rows if r["method"] == m]
        ok = [r for r in rr if r["status"] in ("OK", "SCALEOUT")]
        nf = len(rr) - len(ok)
        xs = i + np.linspace(-0.22, 0.22, max(len(ok), 1))
        for xi, r in zip(xs, ok):
            k = r["seq"].split("_")[0]
            ax2.plot(xi, fnum(r["scale"]), src[k][1], ms=4.5, color=mpf.COLORS[m], mec="black", mew=0.4)
        ax2.text(i, 60, f"{len(ok)}/{len(rr)}\npass", ha="center", va="center", fontsize=8,
                 color=FAIL_COLOR if nf else "0.3")
    ax2.axhline(1.0, color="0.6", lw=0.6, ls="--"); ax2.set_yscale("log"); ax2.set_ylim(0.003, 150)
    ax2.set_xticks(range(5)); ax2.set_xticklabels(["TartanVO", "DPVO", "DROID-\nSLAM", "ORB-SLAM3\n(MI)", "VINS-\nFusion (MI)"], fontsize=8)
    ax2.set_xlim(-0.6, 4.6)
    ax2.set_ylabel("alignment scale $\\hat{s}$ (log)"); ax2.set_title("Scale factor against motion capture")
    ax2.grid(axis="y", lw=0.3, alpha=0.5)
    fig.tight_layout(); save(fig, "mocap_validation")


# ------------------------------------------------------------------ 3  availability timelines
def _spans(t, gap):
    """Contiguous spans [t0, t1] of a sorted timestamp array, broken where the gap exceeds `gap` seconds."""
    if len(t) == 0:
        return []
    cuts = np.where(np.diff(t) > gap)[0]
    starts = np.r_[0, cuts + 1]; ends = np.r_[cuts, len(t) - 1]
    return [(t[a], t[b]) for a, b in zip(starts, ends)]


def fig_availability():
    bench = read("benchmark_rescored.csv", encoding="cp1252")
    moc = read("mocap_rescored.csv")
    streams = ["raw", "CLAHE", "HE+Denoise", "CLAHE+Sharpen", "FUnIE-GAN", "U-Shape", "Semi-UIR", "Resample-only"]
    panels = [("mclab_1", "MC-1 (pseudo-ground-truth)", bench, streams), ("mclab_2", "MC-2 (pseudo-ground-truth)", bench, streams),
              ("mocap_01", "MoCap-1 (motion capture)", moc, ["raw", "CLAHE"]), ("mocap_02", "MoCap-2 (motion capture)", moc, ["raw", "CLAHE"])]
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 7.2), gridspec_kw={"height_ratios": [16, 4.6]})
    stat = {"FAIL_YIELD": "fail: yield", "FAIL_SCALE": "fail: collapse", "FAIL_CRASH": "crash", "NO_DATA": "no data", "SCALEOUT": "scale flag"}
    for ax, (seq, lab, rows, strs) in zip(axes.ravel(), panels):
        root = ntnu_data_root() / seq
        ts = np.loadtxt(root / "timestamps.txt", usecols=0)
        t0, dur = ts[0], ts[-1] - ts[0]
        gt_spans = _spans(np.sort(np.loadtxt(root / "groundtruth.tum", usecols=0)), 0.5)
        ylabels, y = [], 0
        for m in (VINS, ORB):
            for e in strs:
                r = next((r for r in rows if r["method"] == m and r["enhancement"] == e and r["seq"] == seq), None)
                name = f"{mpf.SHORT[m].split(' ')[0]} {e}"
                for a, b in gt_spans:  # reference-valid spans, grey band
                    ax.barh(y, (b - a), left=a - t0, height=0.8, color="0.88", lw=0)
                arr = rb._read_pred_B(ROOT / r["source_file"]) if (r is not None and r.get("source_file")) else None
                if arr is None:
                    name += "   [crash, no trajectory]"
                else:
                    passed = r["status"] in ("OK", "SCALEOUT")
                    col = mpf.COLORS[m] if passed else FAIL_COLOR
                    for a, b in _spans(np.sort(arr[:, 0]), rb.GAP_MAX):
                        ax.barh(y, max(b - a, 0.5), left=a - t0, height=0.55, color=col, lw=0)
                    if r["status"] != "OK":
                        name += f"   [{stat[r['status']]}]"
                ylabels.append(name); y += 1
        ax.set_yticks(range(len(ylabels))); ax.set_yticklabels(ylabels, fontsize=9.5)
        ax.invert_yaxis(); ax.set_xlim(0, dur); ax.set_xlabel("time since first frame [s]", fontsize=10)
        ax.set_title(lab, fontsize=11); ax.tick_params(axis="x", labelsize=9.5)
        ax.axhline(len(strs) - 0.5, color="0.5", lw=0.5)
    from matplotlib.patches import Patch
    h = [Patch(color="0.88", label="reference valid"), Patch(color=mpf.COLORS[VINS], label="poses emitted (VINS-Fusion), cell passed"),
         Patch(color=mpf.COLORS[ORB], label="poses emitted (ORB-SLAM3), cell passed"), Patch(color=FAIL_COLOR, label="poses emitted, cell failed a gate")]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1)); save(fig, "availability")


# ------------------------------------------------------------------ 4  evaluation pipeline schematic
def _box(ax, x, y, w, h, text, fc="white", fs=7, ec="0.25"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.25)


def _arrow(ax, p, q, **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=0.8, color="0.25", **kw))


def fig_pipeline():
    n_mocap = sum(r["seq"].startswith(("dumbbell", "haud_", "mocap_")) for r in read("mocap_rescored.csv"))
    fig, ax = plt.subplots(figsize=(10.2, 5.0)); ax.set_xlim(0, 12.2); ax.set_ylim(0, 5.6); ax.axis("off")
    c = {"learned": "#e8f1fb", "inertial": "#f4ecf8", "ref": "#eeeeee", "gate": "#fff4e0"}
    # column 1: inputs
    _box(ax, 0.2, 3.7, 2.5, 1.6, "NTNU MC-Lab vehicle\ncam0 20 Hz, 720×540, mono\nIMU 200 Hz\nunderwater Kalibr calibration", c["ref"], 7.1)
    _box(ax, 0.2, 1.6, 2.5, 1.7, "References\nMC-1/2: ReAqROVIO pGT, 50 Hz\nMoCap-1/2, Dumbbell: Qualisys\nHAUD: 150 Hz motion capture", c["ref"], 6.9)
    _arrow(ax, (1.45, 3.7), (1.45, 3.3))
    # column 2: streams + association/gates
    _box(ax, 3.2, 3.7, 2.9, 1.6, "7 image streams\nraw; CLAHE, HE+denoise,\nCLAHE+sharpen (native resolution);\nFUnIE-GAN, U-Shape, Semi-UIR\n(256×256, upsampled)", "white", 6.9)
    _arrow(ax, (2.7, 4.5), (3.2, 4.5))
    _box(ax, 3.2, 1.5, 2.9, 1.8, "Association and gates\nnearest reference $\\leq$ 50 ms\ntime yield $\\geq$ 0.5, gaps > 1 s uncovered\nshape: Sim(3) ATE < 0.9 $\\times$ spread, $\\hat{s} \\geq$ 0.01\nscale flag if $\\hat{s}$ outside [0.1, 10]", c["gate"], 6.2)
    _arrow(ax, (2.7, 2.4), (3.2, 2.4))
    # column 3: estimators + alignment
    _box(ax, 6.6, 4.45, 2.6, 0.95, "Learned monocular VO\nTartanVO, DPVO, DROID-SLAM\n(scale-free output)", c["learned"], 7.0)
    _box(ax, 6.6, 3.3, 2.6, 0.95, "Monocular-inertial\nORB-SLAM3, VINS-Fusion\n(camera + IMU, metric output)", c["inertial"], 7.0)
    _arrow(ax, (6.1, 4.6), (6.6, 4.9)); _arrow(ax, (6.1, 4.3), (6.6, 3.8))
    _arrow(ax, (7.9, 3.3), (7.9, 2.75)); _arrow(ax, (6.1, 2.4), (6.6, 2.4))
    _box(ax, 6.6, 1.85, 2.6, 0.9, "Umeyama alignment\nSim(3): ŝ, R, t     SE(3): ŝ = 1", "white", 7.0)
    _arrow(ax, (9.2, 2.3), (9.7, 2.3))
    # column 4: interpretation by modality
    _box(ax, 9.7, 3.5, 2.3, 1.55, "Scale-free VO\nprimary: Sim(3) ATE (shape)\nand scale-normalised RPE 1 s;\nŝ reported; SE(3) ATE\n= cost of the scale error", c["learned"], 6.7)
    _box(ax, 9.7, 1.5, 2.3, 1.55, "Monocular-inertial\nprimary: SE(3) ATE (metric),\nŝ near 1 = metric scale;\nSim(3) ATE for shape;\npass rate over repeats", c["inertial"], 6.7)
    _arrow(ax, (10.85, 3.05), (10.85, 3.5))
    # bottom: outputs
    _box(ax, 0.2, 0.15, 11.8, 0.95, "Per cell: status (ok / scale flag / fail: yield, shape, crash), Sim(3) ATE, SE(3) ATE, ŝ, time yield, reference coverage,\n"
         f"RPE 1 s (median, RMS), evaluated length and duration.  70 grid cells + 4 resample controls + 40 repeated inertial runs + {n_mocap} motion-capture cells.", "white", 6.2)
    _arrow(ax, (7.9, 1.85), (7.9, 1.1))
    save(fig, "pipeline")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    fig_repeats_runs(); fig_mocap_validation(); fig_availability(); fig_pipeline()
