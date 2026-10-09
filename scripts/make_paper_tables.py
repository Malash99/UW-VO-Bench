"""
Generate every number-bearing artefact of the JIRS manuscript from the canonical CSV ONLY.

Inputs : results/canonical/benchmark_rescored.csv   (written by scripts/rescore_benchmark.py)
Outputs: paper_assets/jirs/tables/*.tex              (booktabs tables, \\input'ed by the manuscript)
         paper_assets/jirs/numbers.tex               (\\newcommand macros for every number used in prose)
         paper_assets/jirs/figures/*.pdf|png          (generated figures)

Rule: the manuscript never contains a hand-typed result number. Prose numbers come from numbers.tex;
tabular numbers from tables/. scripts/verify_manuscript_numbers.py enforces this.
"""
from __future__ import annotations

import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import sys
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
CSV = PROJECT_ROOT / "results" / "canonical" / "benchmark_rescored.csv"
OUT = PROJECT_ROOT / "paper_assets" / "jirs"
TABLES = OUT / "tables"
FIGS = OUT / "figures"
BS = chr(92)  # backslash

SEQS = ["mclab_1", "mclab_2"]
SEQ_TEX = {"mclab_1": "MC-1", "mclab_2": "MC-2"}
SEQ_TAG = {"mclab_1": "One", "mclab_2": "Two"}
ENH_ORDER = ["raw", "CLAHE", "HE+Denoise", "CLAHE+Sharpen", "FUnIE-GAN", "U-Shape", "Semi-UIR"]
LEARN_ENH = ["FUnIE-GAN", "U-Shape", "Semi-UIR"]
CLASSIC_ENH = ["CLAHE", "HE+Denoise", "CLAHE+Sharpen"]
METHOD_ORDER = ["TartanVO (scale-free)", "DPVO", "DROID-SLAM", "ORB-SLAM3 mono-inertial", "VINS-Fusion mono-inertial"]
METHOD_TEX = {"TartanVO (scale-free)": "TartanVO", "DPVO": "DPVO", "DROID-SLAM": "DROID-SLAM",
              "ORB-SLAM3 mono-inertial": "ORB-SLAM3 (MI)", "VINS-Fusion mono-inertial": "VINS-Fusion (MI)"}
FAIL_TEX = {"FAIL_YIELD": BS + "fail{yield}", "FAIL_SCALE": BS + "fail{scale}", "FAIL_CRASH": BS + "fail{crash}",
            "NO_DATA": BS + "pending{}", "NO_GT": BS + "pending{}", "ERROR": BS + "pending{}"}


def nc(name: str, value) -> str:
    """LaTeX \\newcommand line without backslash-escaping headaches."""
    return BS + "newcommand{" + BS + name + "}{" + str(value) + "}"


def tag_of(method: str) -> str:
    return re.sub(r"[^A-Za-z]", "", METHOD_TEX[method]).replace("MI", "")


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def load():
    rows = list(csv.DictReader(open(CSV)))
    for r in rows:
        for k in ("ate_sim3_rmse", "ate_se3_rmse", "scale", "rpe_trans_1s", "rpe_rot_1s", "rpe_trans_1s_median",
                  "rpe_rot_1s_median", "pose_yield", "time_yield", "gt_coverage", "pose_rate_hz", "eval_traj_len_m", "eval_duration_s",
                  "ate_sim3_rel_pct"):
            r[k] = _f(r.get(k))
    return rows


def cell(rows, method, enh, seq):
    for r in rows:
        if r["method"] == method and r["enhancement"] == enh and r["seq"] == seq:
            return r
    return None


PASS = ("OK", "SCALEOUT")


def fmt(r, key, nd=3, bold=False):
    if r is None:
        return BS + "pending{}"
    if r["status"] not in PASS:
        return FAIL_TEX.get(r["status"], BS + "pending{}")
    v = r[key]
    if v is None:
        return "--"
    s = f"{v:.{nd}f}"
    if r["status"] == "SCALEOUT" and key == "scale":
        s += "$^" + BS + "dagger$"
    return BS + "textbf{" + s + "}" if bold else s


# ---------------------------------------------------------------------------------------------
def table_raw(rows):
    """T2: raw (no enhancement) baselines."""
    L = [r"\begin{tabular}{@{}llrrrrrrr@{}}", r"\toprule",
         r"System & Seq. & ATE$_{\mathrm{Sim}(3)}$ [m] & ATE$_{\mathrm{SE}(3)}$ [m] & $\hat{s}$ & Yield & "
         r"RPE$_t^{1\,\mathrm{s}}$ [m] & RPE$_r^{1\,\mathrm{s}}$ [$^\circ$] & Rate [Hz] \\", r"\midrule"]
    for m in METHOD_ORDER:
        for seq in SEQS:
            r = cell(rows, m, "raw", seq)
            L.append(f"{METHOD_TEX[m]} & {SEQ_TEX[seq]} & {fmt(r,'ate_sim3_rmse')} & {fmt(r,'ate_se3_rmse')} & "
                     f"{fmt(r,'scale')} & {fmt(r,'time_yield',2)} & {fmt(r,'rpe_trans_1s')} & {fmt(r,'rpe_rot_1s',2)} & "
                     f"{fmt(r,'pose_rate_hz',1)} " + BS + BS)
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def table_enh(rows, method):
    """T3.x: enhancement matrix for one system."""
    L = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
         r"\multirow{2}{*}{Enhancement} & \multicolumn{3}{c}{" + SEQ_TEX["mclab_1"] + r"} & \multicolumn{3}{c}{" + SEQ_TEX["mclab_2"] + "} " + BS + BS,
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r" & ATE$_{\mathrm{Sim}(3)}$ & ATE$_{\mathrm{SE}(3)}$ & $\hat{s}$ & ATE$_{\mathrm{Sim}(3)}$ & ATE$_{\mathrm{SE}(3)}$ & $\hat{s}$ " + BS + BS,
         r"\midrule"]
    best = {}
    for seq in SEQS:
        ok = [cell(rows, method, e, seq) for e in ENH_ORDER]
        ok = [r for r in ok if r and r["status"] in PASS and r["ate_sim3_rmse"] is not None]
        best[seq] = min((r["ate_sim3_rmse"] for r in ok), default=None)
    for e in ENH_ORDER:
        parts = [e]
        for seq in SEQS:
            r = cell(rows, method, e, seq)
            b = r is not None and r["status"] in PASS and r["ate_sim3_rmse"] == best[seq]
            parts += [fmt(r, "ate_sim3_rmse", bold=b), fmt(r, "ate_se3_rmse"), fmt(r, "scale")]
        L.append(" & ".join(parts) + " " + BS + BS)
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def table_control(rows):
    """Resample-only control (exp_047/057) next to the raw and learned-restoration cells of the two inertial systems."""
    L = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
         r"System & Stream & Seq. & ATE$_{\mathrm{Sim}(3)}$ [m] & ATE$_{\mathrm{SE}(3)}$ [m] & $\hat{s}$ \\", r"\midrule"]
    for m in ("ORB-SLAM3 mono-inertial", "VINS-Fusion mono-inertial"):
        for e in ("raw", "Resample-only", "FUnIE-GAN", "U-Shape", "Semi-UIR"):
            for seq in SEQS:
                r = cell(rows, m, e, seq)
                L.append(f"{METHOD_TEX[m]} & {e} & {SEQ_TEX[seq]} & {fmt(r,'ate_sim3_rmse')} & {fmt(r,'ate_se3_rmse')} & {fmt(r,'scale')} " + BS + BS)
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def table_status(rows):
    """Gate outcome for every cell of the 5x7x2 grid."""
    sym = {"OK": BS + "ok", "SCALEOUT": BS + "so", "FAIL_YIELD": BS + "fy", "FAIL_SCALE": BS + "fs", "FAIL_CRASH": BS + "fc"}
    L = [r"\begin{tabular}{@{}l" + "c" * (2 * len(ENH_ORDER)) + "@{}}", r"\toprule",
         "System & " + " & ".join(BS + "multicolumn{2}{c}{" + e + "}" for e in ENH_ORDER) + " " + BS + BS,
         " & " + " & ".join(f"{SEQ_TEX['mclab_1']} & {SEQ_TEX['mclab_2']}" for _ in ENH_ORDER) + " " + BS + BS, r"\midrule"]
    for m in METHOD_ORDER:
        parts = [METHOD_TEX[m]]
        for e in ENH_ORDER:
            for seq in SEQS:
                r = cell(rows, m, e, seq)
                parts.append(sym.get(r["status"], BS + "pending{}") if r else BS + "pending{}")
        L.append(" & ".join(parts) + " " + BS + BS)
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


# ---------------------------------------------------------------------------------------------
def macros(rows):
    out = ["% AUTO-GENERATED by scripts/make_paper_tables.py from results/canonical/benchmark_rescored.csv",
           "% Do not edit by hand.",
           BS + "newcommand{" + BS + "fail}[1]{" + BS + "textsc{fail}" + BS + ",(#1)}",
           nc("pending", "--"), nc("ok", BS + "checkmark"), nc("fy", BS + "textsc{y}"),
           nc("fs", BS + "textsc{s}"), nc("fc", BS + "textsc{c}"), nc("so", BS + "checkmark$^" + BS + "dagger$")]
    for r in rows:
        if r["method"] not in METHOD_TEX:
            continue
        k = tag_of(r["method"]) + re.sub(r"[^A-Za-z]", "", r["enhancement"]).replace("raw", "Raw") + SEQ_TAG[r["seq"]]
        for field, suffix, nd in (("ate_sim3_rmse", "SimATE", 3), ("ate_se3_rmse", "SeATE", 3), ("scale", "Scale", 3),
                                  ("rpe_trans_1s", "RpeT", 3), ("rpe_rot_1s", "RpeR", 2), ("time_yield", "Yield", 2), ("pose_yield", "PoseYield", 2),
                                  ("pose_rate_hz", "Rate", 1), ("gt_coverage", "Cov", 2), ("ate_sim3_rel_pct", "RelATE", 1),
                                  ("rpe_trans_1s_median", "RpeTMed", 3), ("rpe_rot_1s_median", "RpeRMed", 2)):
            v = r[field]
            txt = f"{v:.{nd}f}" if (r["status"] in ("OK", "SCALEOUT", "FAIL_SCALE", "FAIL_YIELD") and v is not None) else FAIL_TEX.get(r["status"], "--")
            out.append(nc(k + suffix, txt))
        out.append(nc(k + "Status", r["status"]))
    grid = [r for r in rows if r["method"] in METHOD_TEX and r["enhancement"] in ENH_ORDER]
    n_ok = sum(r["status"] in PASS for r in grid)
    n_fail = sum(r["status"].startswith("FAIL") for r in grid)
    out += [nc("nGridCells", len(grid)), nc("nGridOK", n_ok), nc("nGridFail", n_fail),
            nc("nGridPending", len(grid) - n_ok - n_fail)]
    for m in METHOD_ORDER:
        rs = [cell(rows, m, "raw", s) for s in SEQS]
        rs = [r for r in rs if r and r["status"] in PASS]
        if rs:
            out.append(nc(tag_of(m) + "RawScaleErrMax", f"{max(abs(r['scale'] - 1) * 100 for r in rs):.0f}"))
        cells_ = [cell(rows, m, e, s) for e in ENH_ORDER for s in SEQS]
        n_ok_m = sum(1 for r in cells_ if r and r["status"] in PASS)
        n_fail_m = sum(1 for r in cells_ if r and r["status"].startswith("FAIL"))
        out += [nc("n" + tag_of(m) + "OK", n_ok_m), nc("n" + tag_of(m) + "Fail", n_fail_m),
                nc("n" + tag_of(m) + "Pending", len(cells_) - n_ok_m - n_fail_m)]
        for grp, enhs in (("Learn", LEARN_ENH), ("Classic", CLASSIC_ENH)):
            cc = [cell(rows, m, e, s) for e in enhs for s in SEQS]
            out.append(nc("n" + tag_of(m) + grp + "Fail", sum(1 for r in cc if r and r["status"].startswith("FAIL"))))
    # pitch/roll (tilt) rate of the pGT, to support the "yaw-dominated" statement
    r = cell(rows, "DPVO", "raw", "mclab_2")
    if r and r["gt_coverage"]:
        out.append(nc("CovTwoPct", f"{100 * r['gt_coverage']:.0f}"))
    return out


def motion_macros():
    """Motion statistics of the pGT on the 20 Hz image-matched samples (the same samples every cell is scored on).

    Timestamps are recovered by re-associating <ntnu_data_root>/<seq>/timestamps.txt to groundtruth.tum
    (nearest within 50 ms), so finite differences use the true dt and pairs straddling a reference gap
    (dt > 0.1 s) are excluded. Acceleration (audit 2026-09-01, M1): VECTOR acceleration = d/dt of the
    box-smoothed (1 s) velocity vector; includes the centripetal term; smoothing window stated in the caption.
    """
    from scipy.spatial.transform import Rotation as Rt
    from src.utils.paths import ntnu_data_root
    out = ["% --- pGT motion statistics (results/droid_slam_mclab/<seq>/gt_poses_matched.txt + re-associated timestamps, 20 Hz) ---"]
    for seq in SEQS:
        f = PROJECT_ROOT / "results" / "droid_slam_mclab" / seq / "gt_poses_matched.txt"
        tsf = ntnu_data_root() / seq / "timestamps.txt"; gtf = ntnu_data_root() / seq / "groundtruth.tum"
        if not (f.exists() and tsf.exists() and gtf.exists()):
            continue
        g = np.loadtxt(f, skiprows=1); p = g[:, :3]
        img_ts = np.loadtxt(tsf, usecols=0); gt = np.loadtxt(gtf); gts = gt[:, 0]
        idx = np.clip(np.searchsorted(gts, img_ts), 1, len(gts) - 1)
        j = np.where(np.abs(gts[idx - 1] - img_ts) <= np.abs(gts[idx] - img_ts), idx - 1, idx)
        ok = np.abs(gts[j] - img_ts) <= 0.05
        t = gts[j[ok]]
        assert len(t) == len(g), (seq, len(t), len(g))
        dt = np.diff(t); good = (dt > 1e-3) & (dt <= 0.1)        # exclude duplicated samples and reference gaps
        dts = np.where(good, dt, np.nan)
        v = np.diff(p, axis=0) / dts[:, None]
        z = p[:, 2]
        v1 = np.linalg.norm(p[20:] - p[:-20], axis=1) / (t[20:] - t[:-20])   # speed over a 1 s window
        yaw = np.unwrap(Rt.from_quat(g[:, 3:7]).as_euler("zyx")[:, 0])
        yawrate = (np.degrees(np.abs(np.diff(yaw))) / dts)[good]
        Rm = Rt.from_quat(g[:, 3:7]); bz = Rm.apply([0, 0, 1.0])            # body z in the pGT world frame
        tilt = np.degrees(np.arccos(np.clip(np.abs(bz[:, 2]), -1, 1)))     # angle between body z and world z
        tiltrate = (np.abs(np.diff(tilt)) / dts)[good]
        horiz = np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1).sum(); vert = np.abs(np.diff(z)).sum()
        vg = v[good]; k = 20                                                # velocity, gap pairs removed, 1 s box
        vs = np.array([np.convolve(vg[:, i], np.ones(k) / k, "same") for i in range(3)]).T
        a = np.diff(vs, axis=0) / dt[good][1:, None]
        acc = np.linalg.norm(a, axis=1)[k:-k]                              # drop the smoothing edges
        vals = {"Dur": (t[-1] - t[0], 0), "Len": (np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)), 1),
                "SpeedMean": (v1.mean(), 2), "SpeedMed": (np.median(v1), 2), "SpeedPNF": (np.percentile(v1, 95), 2),
                "ZRange": (z.max() - z.min(), 2), "VertFrac": (100 * vert / horiz, 1),
                "YawRateMed": (np.median(yawrate), 1), "YawRatePNF": (np.percentile(yawrate, 95), 1),
                "AccPNF": (np.percentile(acc, 95), 2), "AccMed": (np.median(acc), 2),
                "AccPNFPctG": (100 * np.percentile(acc, 95) / 9.81, 0), "NposeGT": (len(g), 0),
                "TiltRateMed": (np.median(tiltrate), 1), "TiltRatePNF": (np.percentile(tiltrate, 95), 1),
                "TiltRange": (np.percentile(tilt, 95) - np.percentile(tilt, 5), 1)}
        for k_, (v_, nd) in vals.items():
            out.append(nc("Mot" + SEQ_TAG[seq] + k_, f"{v_:.{nd}f}"))
    return out


def oracle_macros():
    """Cross-sequence oracle bound from results/oracle_bound.json (scripts/compute_oracle.py)."""
    out = ["% --- oracle (results/oracle_bound.json) ---"]
    ob = PROJECT_ROOT / "results" / "oracle_bound.json"
    if not ob.exists():
        return out
    d = json.load(open(ob))
    cs = d.get("cross_sequence", {})
    for k, v in cs.items():
        key = {"mclab_1_to_mclab_2": "OneToTwo", "mclab_2_to_mclab_1": "TwoToOne"}.get(k, re.sub(r"[^A-Za-z]", "", k))
        if isinstance(v, (int, float)):
            out.append(nc("Oracle" + key, f"{v:.3g}"))
        elif isinstance(v, dict):
            for k2, v2 in v.items():
                if isinstance(v2, (int, float)):
                    out.append(nc("Oracle" + key + re.sub(r"[^A-Za-z]", "", k2), f"{v2:.3g}"))
    # mean relative gain of the per-window oracle over the transferred best single system
    try:
        g = [1 - cs[k]["per_window_oracle_ate"] / cs[k]["best_single_ate"] for k in ("mclab_1_to_mclab_2", "mclab_2_to_mclab_1")]
        out.append(nc("OracleMeanGainPct", f"{100 * sum(g) / len(g):.0f}"))
    except (KeyError, TypeError, ZeroDivisionError):
        pass
    return out


def runtime_macros():
    """Runtime figures as logged in results/experiment_log.json (single runs)."""
    out = ["% --- runtime (results/experiment_log.json) ---"]
    log = json.load(open(PROJECT_ROOT / "results" / "experiment_log.json"))
    log = log if isinstance(log, list) else log["experiments"]
    by = {e["id"]: e.get("summary", {}) for e in log}
    def put(name, val, nd):
        if isinstance(val, (int, float)):
            out.append(nc(name, f"{val:.{nd}f}"))
    put("DROIDSLAMFpsOne", by.get("exp_010", {}).get("inference_fps_mclab1"), 0)
    put("DPVOFpsOne", by.get("exp_020", {}).get("inference_fps_mclab1"), 0)
    put("VINSFusionWallOne", by.get("exp_050", {}).get("wallclock_s_mclab1"), 0)
    put("ORBSLAMWallOne", by.get("exp_040", {}).get("wallclock_s_mclab1"), 0)
    put("ORBSLAMFUnIEGANOnePoses", by.get("exp_044", {}).get("n_pred_poses_mclab_1"), 0)
    put("ORBSLAMUShapeOnePoses", by.get("exp_045", {}).get("n_pred_poses_mclab_1"), 0)
    hw = {e["id"]: e.get("hardware", "") for e in log}
    for exp, name in (("exp_010", "DROIDSLAMGpuGB"), ("exp_020", "DPVOGpuGB")):
        m = re.search(r"~([\d.]+)GB used", hw.get(exp, "") or "")
        if m:
            out.append(nc(name, m.group(1)))
    return out


# ---------------------------------------------------------------------------------------------
def fig_sim3_vs_se3(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    markers = {"mclab_1": "o", "mclab_2": "s"}
    colors = {"TartanVO (scale-free)": "#6b6b6b", "DPVO": "#1f77b4", "DROID-SLAM": "#2ca02c",
              "ORB-SLAM3 mono-inertial": "#d62728", "VINS-Fusion mono-inertial": "#9467bd"}
    for r in rows:
        if r["method"] not in METHOD_TEX or r["status"] not in PASS:
            continue
        ax.scatter(r["ate_sim3_rmse"], r["ate_se3_rmse"], marker=markers[r["seq"]], s=28,
                   color=colors[r["method"]], alpha=0.85, edgecolor="k", linewidth=0.4)
    ax.plot([0.1, 100], [0.1, 100], "k--", lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.2, 10); ax.set_ylim(0.2, 300)
    ax.set_xlabel("ATE after Sim(3) alignment [m]"); ax.set_ylabel("ATE after SE(3) alignment [m]")
    h = [Line2D([], [], color=c, marker="o", ls="", label=METHOD_TEX[m]) for m, c in colors.items()]
    h += [Line2D([], [], color="k", marker="o", ls="", label="MC-1"), Line2D([], [], color="k", marker="s", ls="", label="MC-2"),
          Line2D([], [], color="k", ls="--", label="metric scale (equal)")]
    ax.legend(handles=h, fontsize=7, loc="upper left", frameon=False)
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGS / "sim3_vs_se3.pdf"); fig.savefig(FIGS / "sim3_vs_se3.png", dpi=200)
    plt.close(fig)


def fig_enh_matrix(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4), sharey=True)
    for ax, seq in zip(axes, SEQS):
        M = np.full((len(METHOD_ORDER), len(ENH_ORDER)), np.nan)
        for i, m in enumerate(METHOD_ORDER):
            for j, e in enumerate(ENH_ORDER):
                r = cell(rows, m, e, seq)
                if r and r["status"] in PASS:
                    M[i, j] = r["ate_sim3_rmse"]
        im = ax.imshow(M, cmap="viridis_r", vmin=0.2, vmax=3.0, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                r = cell(rows, METHOD_ORDER[i], ENH_ORDER[j], seq)
                if r is None or r["status"] in ("NO_DATA", "NO_GT", "ERROR"):
                    ax.text(j, i, "n/a", ha="center", va="center", fontsize=7, color="0.4")
                elif r["status"] not in PASS:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=True, color="0.9", hatch="///", ec="0.6"))
                    ax.text(j, i, "FAIL", ha="center", va="center", fontsize=7, color="k")
                else:
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                            color="w" if M[i, j] > 1.2 else "k")
        ax.set_xticks(range(len(ENH_ORDER))); ax.set_xticklabels(ENH_ORDER, rotation=35, ha="right", fontsize=7)
        ax.set_yticks(range(len(METHOD_ORDER))); ax.set_yticklabels([METHOD_TEX[m] for m in METHOD_ORDER], fontsize=8)
        ax.set_title(SEQ_TEX[seq], fontsize=9)
    fig.colorbar(im, ax=axes, shrink=0.85, label="ATE$_{Sim(3)}$ [m]")
    fig.savefig(FIGS / "enh_matrix.pdf", bbox_inches="tight"); fig.savefig(FIGS / "enh_matrix.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    rows = load()
    TABLES.mkdir(parents=True, exist_ok=True); FIGS.mkdir(parents=True, exist_ok=True)
    (TABLES / "t_raw.tex").write_text(table_raw(rows), encoding="utf-8")
    for m in METHOD_ORDER:
        (TABLES / f"t_enh_{re.sub(r'[^a-z]', '', METHOD_TEX[m].lower())}.tex").write_text(table_enh(rows, m), encoding="utf-8")
    (TABLES / "t_status.tex").write_text(table_status(rows), encoding="utf-8")
    (TABLES / "t_control.tex").write_text(table_control(rows), encoding="utf-8")
    (OUT / "numbers.tex").write_text("\n".join(macros(rows) + motion_macros() + oracle_macros() + runtime_macros()) + "\n", encoding="utf-8")
    fig_sim3_vs_se3(rows); fig_enh_matrix(rows)
    st = defaultdict(int)
    for r in rows:
        st[r["status"]] += 1
    print("tables/figures/macros written;", dict(st))


if __name__ == "__main__":
    main()
