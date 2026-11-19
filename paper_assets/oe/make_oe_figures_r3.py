"""Figures added after the round-3 review (November 2026).

Every value comes from the canonical result files (results/canonical/*.csv), from the stored trajectories that
produced them, or from the recorded IMU of the dataset. Nothing is simulated or digitised.

    python paper_assets/oe/make_oe_figures_r3.py

Outputs (pdf + png) in paper_assets/oe/figures/ and macros in paper_assets/oe/numbers_dynamics.tex:
    clahe_pairs        raw against CLAHE for VINS-Fusion on the four benchmark-vehicle sequences (Sim(3) and SE(3))
    scale_excitation   IMU excitation over time and alignment scale in a sliding window, both grid sequences
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import make_paper_figures as mpf  # noqa: E402  (COLORS, SHORT)
import rescore_benchmark as rb  # noqa: E402
from src.evaluation.metrics import umeyama_alignment  # noqa: E402
from src.utils.paths import ntnu_data_root  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
CAN = ROOT / "results" / "canonical"
ORB, VINS = "ORB-SLAM3 mono-inertial", "VINS-Fusion mono-inertial"
BS = chr(92)
plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10, "axes.labelsize": 9.5, "legend.fontsize": 8.5,
                     "xtick.labelsize": 8.5, "ytick.labelsize": 8.5})

WIN, STEP = 30.0, 5.0          # s, sliding window for the alignment scale
MIN_PATH = 3.0                 # m, minimum reference path inside a window
EXC_WIN = 10.0                 # s, window of the excitation statistics


def read(name):
    with open(CAN / name, encoding="utf-8", errors="replace") as f:
        return list(csv.DictReader(f))


def save(fig, stem):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", stem)


# ------------------------------------------------------------------------------------------------------------
def fig_clahe_pairs():
    g, m = read("benchmark_rescored.csv"), read("mocap_rescored.csv")
    seqs = [("mclab_1", "MC-1", g, "pgt"), ("mclab_2", "MC-2", g, "pgt"), ("mocap_01", "MoCap-1", m, "mocap"), ("mocap_02", "MoCap-2", m, "mocap")]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=True)
    cols = ["#1f4e79", "#2e86c1", "#b9770e", "#e59866"]
    for ax, key, title in ((axes[0], "ate_sim3_rmse", "Sim(3) ATE (shape)"), (axes[1], "ate_se3_rmse", "SE(3) ATE (metric)")):
        for (seq, lab, rows, kind), c in zip(seqs, cols):
            v = []
            for enh in ("raw", "CLAHE"):
                r = [x for x in rows if x["method"] == VINS and x["seq"] == seq and x["enhancement"] == enh]
                assert len(r) == 1 and r[0]["status"] == "OK", (seq, enh)
                v.append(float(r[0][key]))
            ax.plot([0, 1], v, "-", color=c, lw=1.4, marker="o" if kind == "pgt" else "s", ms=6, mec="black", mew=0.5,
                    mfc=c if kind == "pgt" else "white", label=f"{lab} ({'pseudo-ground-truth' if kind == 'pgt' else 'motion capture'})")
            ax.text(-0.06, v[0], f"{v[0]:.3f}", ha="right", va="center", fontsize=8, color=c)
            ax.text(1.06, v[1], f"{v[1]:.3f}", ha="left", va="center", fontsize=8, color=c)
        ax.set_xlim(-0.45, 1.45); ax.set_xticks([0, 1]); ax.set_xticklabels(["raw", "CLAHE"]); ax.set_title(title)
        ax.grid(axis="y", lw=0.3, color="0.85")
    axes[0].set_ylabel("ATE [m]"); axes[0].set_ylim(0.2, 1.1)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout()
    save(fig, "clahe_pairs")


# ------------------------------------------------------------------------------------------------------------
def load_imu(seq):
    a = np.loadtxt(ntnu_data_root() / seq / "imu_alphasense.csv", delimiter=",", skiprows=1, usecols=(0, 1, 2, 3, 4, 5, 6))
    return a[:, 0], a[:, 1:4], a[:, 4:7]


def excitation(seq, t0):
    """Per EXC_WIN window: variation of the specific force (root of the summed per-axis variances, after averaging
    to 20 Hz to suppress vibration) and root-mean-square angular rate."""
    t, acc, gyr = load_imu(seq)
    k = 10                                                    # 200 Hz -> 20 Hz
    n = (len(t) // k) * k
    t20 = t[:n].reshape(-1, k).mean(1); a20 = acc[:n].reshape(-1, k, 3).mean(1); g20 = gyr[:n].reshape(-1, k, 3).mean(1)
    cs, sa, sg = [], [], []
    c = t20[0] + EXC_WIN / 2
    while c + EXC_WIN / 2 <= t20[-1]:
        mk = (t20 >= c - EXC_WIN / 2) & (t20 < c + EXC_WIN / 2)
        cs.append(c - t0); sa.append(float(np.sqrt(a20[mk].var(0).sum())))
        sg.append(float(np.degrees(np.sqrt((g20[mk] ** 2).sum(1).mean()))))
        c += 2.0
    return np.array(cs), np.array(sa), np.array(sg)


def windowed_scale(arr, gt):
    """Sim(3) alignment scale (reference over estimate) in sliding windows of the matched poses."""
    j, ok = rb._associate(arr[:, 0], gt)
    ts, p, q = arr[ok, 0], arr[ok, 1:4], gt[j[ok], 1:4]
    out_t, out_s = [], []
    if len(ts) < 20:
        return np.array(out_t), np.array(out_s)
    c = ts[0] + WIN / 2
    while c + WIN / 2 <= ts[-1] + 1e-6:
        mk = (ts >= c - WIN / 2) & (ts < c + WIN / 2)
        if mk.sum() >= 100 and ts[mk][-1] - ts[mk][0] >= 0.8 * WIN:
            path = float(np.linalg.norm(np.diff(q[mk], axis=0), axis=1).sum())
            if path >= MIN_PATH:
                s = umeyama_alignment(p[mk], q[mk])[0]
                out_t.append(c); out_s.append(float(s))
        c += STEP
    return np.array(out_t), np.array(out_s)


def segments(ts, gap=rb.GAP_MAX):
    cut = np.where(np.diff(ts) > gap)[0]
    a = np.r_[0, cut + 1]; b = np.r_[cut, len(ts) - 1]
    return [(ts[i], ts[k]) for i, k in zip(a, b)]


def runs_of(system, seq):
    """(label, directory) of the raw-image grid run and of the five repeated runs."""
    d = {"orbslam3": "orbslam3_mclab_raw", "vinsfusion": "vinsfusion_mclab_raw"}[system]
    out = [("grid", ROOT / "results" / d / seq)]
    for k in range(1, 6):
        out.append((f"run {k}", ROOT / "results" / "repeats" / f"run_{k}" / d / seq))
    return out


def fig_scale_excitation():
    macros = ["% generated by make_oe_figures_r3.py from the stored trajectories and the recorded IMU"]
    fig, axes = plt.subplots(3, 2, figsize=(7.0, 5.6), sharex="col", gridspec_kw={"height_ratios": [1, 1, 1.5]})
    stats, labels = {}, {}
    for col, (seq, name, word) in enumerate((("mclab_1", "MC-1", "One"), ("mclab_2", "MC-2", "Two"))):
        gt = rb._load_gt(seq)
        img_ts = np.loadtxt(ntnu_data_root() / seq / "timestamps.txt", usecols=0)
        t0 = img_ts[0]
        ct, sa, sg = excitation(seq, t0)
        ax = axes[0, col]; ax.plot(ct, sa, color="0.25", lw=0.9); ax.set_title(name)
        ax2 = axes[1, col]; ax2.plot(ct, sg, color="0.25", lw=0.9)
        if col == 0:
            ax.set_ylabel("specific-force\nvariation [m/s$^2$]"); ax2.set_ylabel("angular rate,\nRMS [$^\\circ$/s]")
        axs = axes[2, col]
        # reference-valid span
        for a_ in (ax, ax2, axs):
            a_.axvspan(gt[0, 0] - t0, gt[-1, 0] - t0, color="0.94", lw=0, zorder=0)
        init_exc, all_first = [], []
        for system, method in (("vinsfusion", VINS), ("orbslam3", ORB)):
            c = mpf.COLORS[method]
            for label, d in runs_of(system, seq):
                arr = rb._read_pred_B(d) if d.exists() else None
                if arr is None or len(arr) < 20:
                    continue
                arr = arr[np.argsort(arr[:, 0])]
                first = arr[0, 0] - t0
                all_first.append((system, label, first))
                if system == "orbslam3":
                    for s_, e_ in segments(arr[:, 0]):
                        for a_ in (ax, ax2):
                            a_.axvline(s_ - t0, color=c, lw=0.7, alpha=0.75)
                        # excitation in the EXC_WIN window ending at the first pose of this map
                        mk = (ct >= s_ - t0 - EXC_WIN) & (ct <= s_ - t0)
                        if mk.any():
                            init_exc.append(float(sa[mk].mean()))
                wt, ws = windowed_scale(arr, gt)
                if len(wt):
                    # break the line at map resets / reference gaps
                    brk = np.where(np.diff(wt) > STEP * 1.5)[0]
                    for seg in np.split(np.arange(len(wt)), brk + 1):
                        axs.plot(wt[seg] - t0, ws[seg], "-", color=c, lw=1.6 if label == "grid" else 0.8,
                                 alpha=1.0 if label == "grid" else 0.6, marker="o" if len(seg) == 1 else None, ms=2.5)
                    stats.setdefault((system, word), []).append(ws); labels.setdefault((system, word), []).append(label)
        axs.axhline(1.0, color="0.4", lw=0.6, ls="--"); axs.set_yscale("log"); axs.set_ylim(0.25, 6)
        axs.set_yticks([0.25, 0.5, 1, 2, 4]); axs.set_yticklabels(["0.25", "0.5", "1", "2", "4"]); axs.minorticks_off()
        axs.set_xlabel("time since first image [s]")
        if col == 0:
            axs.set_ylabel(f"alignment scale $\\hat{{s}}$\n({WIN:.0f} s window)")
        axs.set_xlim(0, img_ts[-1] - t0)
        # macros: excitation over the whole sequence and before the ORB-SLAM3 map starts
        macros += [f"{BS}newcommand{{{BS}Exc{word}AccMed}}{{{np.median(sa):.2f}}}",
                   f"{BS}newcommand{{{BS}Exc{word}AccPNF}}{{{np.percentile(sa, 95):.2f}}}",
                   f"{BS}newcommand{{{BS}Exc{word}GyrMed}}{{{np.median(sg):.1f}}}"]
        if init_exc:
            macros += [f"{BS}newcommand{{{BS}Exc{word}OrbInitAccMed}}{{{np.median(init_exc):.2f}}}",
                       f"{BS}newcommand{{{BS}Exc{word}OrbInitN}}{{{len(init_exc)}}}",
                       f"{BS}newcommand{{{BS}Exc{word}OrbInitAbovePct}}{{{100 * np.mean(np.array(init_exc) > np.median(sa)):.0f}}}"]
        print(name, "ORB map starts:", len(init_exc), "median exc before start", np.median(init_exc) if init_exc else None,
              "sequence median", np.median(sa), "p95", np.percentile(sa, 95))
        print("   first poses:", [(s_, l_, round(f_, 1)) for s_, l_, f_ in all_first])
    for (system, word), lst in sorted(stats.items()):
        allw = np.concatenate(lst)
        tag = {"orbslam3": "ORBSLAM", "vinsfusion": "VINSFusion"}[system]
        macros += [f"{BS}newcommand{{{BS}Win{tag}{word}ScaleMin}}{{{allw.min():.2f}}}", f"{BS}newcommand{{{BS}Win{tag}{word}ScaleMax}}{{{allw.max():.2f}}}",
                   f"{BS}newcommand{{{BS}Win{tag}{word}ScaleMed}}{{{np.median(allw):.2f}}}", f"{BS}newcommand{{{BS}Win{tag}{word}NRuns}}{{{len(lst)}}}"]
        sane = [w for w in lst if w.min() > 0.1 and w.max() < 10]          # runs whose scale never diverged
        if sane:
            med = [float(np.median(w)) for w in sane]
            macros += [f"{BS}newcommand{{{BS}Win{tag}{word}SaneN}}{{{len(sane)}}}",
                       f"{BS}newcommand{{{BS}Win{tag}{word}SaneMin}}{{{min(w.min() for w in sane):.2f}}}",
                       f"{BS}newcommand{{{BS}Win{tag}{word}SaneMax}}{{{max(w.max() for w in sane):.2f}}}",
                       f"{BS}newcommand{{{BS}Win{tag}{word}RunMedMin}}{{{min(med):.2f}}}", f"{BS}newcommand{{{BS}Win{tag}{word}RunMedMax}}{{{max(med):.2f}}}",
                       f"{BS}newcommand{{{BS}Win{tag}{word}WithinRunMaxRatio}}{{{max(w.max() / w.min() for w in sane):.1f}}}"]
        gi = labels[(system, word)].index("grid") if "grid" in labels[(system, word)] else None
        if gi is not None:
            macros += [f"{BS}newcommand{{{BS}Win{tag}{word}GridFirst}}{{{lst[gi][0]:.2f}}}", f"{BS}newcommand{{{BS}Win{tag}{word}GridLast}}{{{lst[gi][-1]:.2f}}}"]
        print(system, word, "runs", len(lst), "windowed scale min/med/max", allw.min(), np.median(allw), allw.max())
    h = [plt.Line2D([], [], color=mpf.COLORS[VINS], lw=1.6, label="VINS-Fusion (six runs)"),
         plt.Line2D([], [], color=mpf.COLORS[ORB], lw=1.6, label="ORB-SLAM3 (runs that emitted poses)"),
         plt.Line2D([], [], color=mpf.COLORS[ORB], lw=0.7, label="ORB-SLAM3 map start (upper panels)"),
         plt.Rectangle((0, 0), 1, 1, color="0.94", label="reference valid")]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    save(fig, "scale_excitation")
    (HERE / "numbers_dynamics.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")


def fig_grid_outcomes():
    """Outcome and Sim(3) ATE of every grid cell; failed cells carry the reason (replaces the status table)."""
    import make_paper_tables as mpt
    rows = mpt.load()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    n = {"yield": 0, "shape": 0, "div.": 0, "crash": 0}
    for ax, seq in zip(axes, mpt.SEQS):
        M = np.full((len(mpt.METHOD_ORDER), len(mpt.ENH_ORDER)), np.nan)
        for i, m in enumerate(mpt.METHOD_ORDER):
            for j, e in enumerate(mpt.ENH_ORDER):
                r = mpt.cell(rows, m, e, seq)
                if r and r["status"] in mpt.PASS:
                    M[i, j] = r["ate_sim3_rmse"]
        im = ax.imshow(M, cmap="viridis_r", vmin=0.2, vmax=3.0, aspect="auto")
        for i, m in enumerate(mpt.METHOD_ORDER):
            for j, e in enumerate(mpt.ENH_ORDER):
                r = mpt.cell(rows, m, e, seq)
                st = r["status"]
                if st in mpt.PASS:
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                            fontsize=8, color="w" if M[i, j] > 1.2 else "k")
                    continue
                if st == "FAIL_YIELD":
                    lab = "yield"
                elif st == "FAIL_CRASH":
                    lab = "crash"
                else:
                    assert st == "FAIL_SCALE", st
                    lab = "div." if (r["scale"] is not None and abs(r["scale"]) < rb.COLLAPSE_S) else "shape"
                n[lab] += 1
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=True, fc="#f6dcd9", hatch="///", ec="#c0392b", lw=0.4))
                ax.text(j, i, {"yield": "Y", "shape": "S", "div.": "D", "crash": "C"}[lab], ha="center", va="center",
                        fontsize=10, color="#7b241c", fontweight="bold")
        ax.set_xticks(range(len(mpt.ENH_ORDER))); ax.set_xticklabels(mpt.ENH_ORDER, rotation=35, ha="right", fontsize=8.5)
        ax.set_yticks(range(len(mpt.METHOD_ORDER))); ax.set_yticklabels([mpt.METHOD_TEX[m] for m in mpt.METHOD_ORDER], fontsize=8.5)
        ax.set_title(mpt.SEQ_TEX[seq], fontsize=10)
    fig.colorbar(im, ax=axes, shrink=0.9, pad=0.02, label="ATE$_{Sim(3)}$ [m]")
    save(fig, "grid_outcomes")
    print("failure types", n)
    return n


if __name__ == "__main__":
    which = sys.argv[1:] or ["clahe", "dyn", "grid"]
    if "grid" in which:
        fig_grid_outcomes()
    if "clahe" in which:
        fig_clahe_pairs()
    if "dyn" in which:
        fig_scale_excitation()
