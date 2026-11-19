"""Derived performance metrics for the Ocean Engineering manuscript.

Everything is computed from results/canonical/*.csv; nothing is typed by hand.

    python paper_assets/oe/make_oe_metrics.py

Writes (in paper_assets/oe/):
    numbers_metrics.tex          \\<Tag>Raw<One|Two><DriftSim|DriftSe|ScaleErr|ScaleFactor>, Wilson-interval macros,
                                 threshold-sensitivity macros
    tables/t_raw_merged.tex      the raw-image baselines with the derived metrics (replaces t_raw_oe + t_metrics_derived)
    tables/t_sensitivity.tex     pass counts of the 70 grid cells for other gate thresholds (supplement)

Metric definitions (numbered equations in Sect. 5 of the manuscript):
    nATE_X   = 100 * ATE_X / L              L = evaluated path length of the cell (eval_traj_len_m)
    eps_s    = 100 * |1/s_hat - 1|          s_hat = Sim(3) alignment scale (reference over estimate); 1/s_hat is the
                                            best-fit size of the estimate relative to the reference, so eps_s is the
                                            relative error in the size of the estimate and does not saturate
    Wilson   = Wilson score interval for k/n at 95 % (z = 1.96)
"""
import csv
import math
import sys
from pathlib import Path

BS = chr(92)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_paper_tables as mpt  # noqa: E402  (tag_of)

CAN = ROOT / "results" / "canonical"
SYS = [("TartanVO (scale-free)", "TartanVO"), ("DPVO", "DPVO"), ("DROID-SLAM", "DROID-SLAM"),
       ("ORB-SLAM3 mono-inertial", "ORB-SLAM3 (MI)"), ("VINS-Fusion mono-inertial", "VINS-Fusion (MI)")]
SEQ = [("mclab_1", "One", "MC-1"), ("mclab_2", "Two", "MC-2")]
GRID_ENH = 7


def rd(name):
    with open(CAN / name, encoding="utf-8", errors="replace") as f:
        return list(csv.DictReader(f))


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def cmd(name, val):
    return BS + "newcommand{" + BS + name + "}{" + val + "}"


def fnum(x):
    try:
        v = float(x)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


def main():
    rows = rd("benchmark_rescored.csv")
    out, tab = [], []
    for method, label in SYS:
        for seq, word, sq in SEQ:
            r = [x for x in rows if x["method"] == method and x["seq"] == seq and x["enhancement"] == "raw"]
            assert len(r) == 1, (method, seq, len(r))
            r = r[0]
            L, s = float(r["eval_traj_len_m"]), float(r["scale"])
            sim, se = float(r["ate_sim3_rmse"]), float(r["ate_se3_rmse"])
            d_sim, d_se = 100 * sim / L, 100 * se / L
            eps = 100 * abs(1 / s - 1)
            tag = mpt.tag_of(method)
            out += [cmd(f"{tag}Raw{word}DriftSim", f"{d_sim:.2f}"), cmd(f"{tag}Raw{word}DriftSe", f"{d_se:.2f}" if d_se < 10 else f"{d_se:.1f}"),
                    cmd(f"{tag}Raw{word}ScaleErr", f"{eps:.0f}"), cmd(f"{tag}Raw{word}SizeFactor", f"{1 / s:.1f}")]
            dag = f"$^{BS}dagger$" if r["status"] == "SCALEOUT" else ""
            fse = f"{d_se:.1f}" if d_se >= 10 else f"{d_se:.2f}"
            fatese = f"{se:.1f}" if se >= 10 else f"{se:.3f}"
            tab.append(" & ".join([
                label, sq, f"{sim:.3f}", fatese, f"{s:.3f}{dag}", f"{eps:.0f}", fse,
                f"{float(r['time_yield']):.2f}",
                f"{float(r['rpe_trans_1s']):.3f}{BS},/{BS},{float(r['rpe_trans_1s_median']):.3f}",
                f"{float(r['rpe_rot_1s']):.2f}{BS},/{BS},{float(r['rpe_rot_1s_median']):.2f}"]) + " " + BS + BS)
    m = BS + "mathrm"
    head = [BS + "begin{tabular}{@{}llrrrrrrrr@{}}", BS + "toprule",
            " & ".join(["System", "Seq.", "ATE$_{" + m + "{Sim}(3)}$ [m]", "ATE$_{" + m + "{SE}(3)}$ [m]", "$" + BS + "hat{s}$",
                        "$" + BS + "varepsilon_s$ [" + BS + "%]",
                        "nATE$_{" + m + "{SE}(3)}$ [" + BS + "%]", "Yield",
                        "RPE$_t^{1" + BS + "," + m + "{s}}$ [m]", "RPE$_r^{1" + BS + "," + m + "{s}}$ [$^" + BS + "circ$]"]) + " " + BS + BS,
            BS + "midrule"]
    (HERE / "tables").mkdir(exist_ok=True)
    (HERE / "tables" / "t_raw_merged.tex").write_text("\n".join(head + tab + [BS + "bottomrule", BS + "end{tabular}"]) + "\n", encoding="utf-8")

    # pass rates with Wilson intervals (macros only; the table was folded into the text)
    rs = rd("repeats_summary.csv")
    for r in rs:
        k, n = int(r["n_pass"]), int(r["n_runs"])
        lo, hi = wilson(k, n)
        tag = mpt.tag_of(r["method"]); st = {"raw": "Raw", "clahe": "CLAHE"}.get(r["enhancement"].lower(), r["enhancement"])
        word = "One" if r["seq"] == "mclab_1" else "Two"
        out += [cmd(f"Rep{tag}{st}{word}WilsonLo", f"{100 * lo:.0f}"), cmd(f"Rep{tag}{st}{word}WilsonHi", f"{100 * hi:.0f}")]

    # threshold sensitivity of the 70 grid cells: recomputed from the stored yield, spread ratio and scale of each cell.
    # Cells without a trajectory (crash / no data) fail under every threshold.
    grid = [x for x in rows if x["seq"] in ("mclab_1", "mclab_2") and x["exp_id"] not in ("exp_047", "exp_057")
            and any(x["method"] == mm for mm, _ in SYS)]
    assert len(grid) == len(SYS) * GRID_ENH * 2, len(grid)

    def passes(x, ythr, cthr):
        y, ratio, s = fnum(x.get("time_yield")), fnum(x.get("ate_sim3_over_spread")), fnum(x.get("scale"))
        if x["status"] in ("FAIL_CRASH", "NO_DATA", "ERROR") or y is None:
            return False
        if y < ythr:
            return False
        if ratio is None or s is None:
            return False
        return not (ratio >= cthr or abs(s) < 0.01)

    base = sum(passes(x, 0.5, 0.9) for x in grid)
    stored = sum(x["status"] in ("OK", "SCALEOUT") for x in grid)
    assert base == stored, (base, stored)
    ys, cs = [0.25, 0.5, 0.75], [0.7, 0.8, 0.9, 1.0]
    st = [BS + "begin{tabular}{@{}l" + "r" * len(cs) + "@{}}", BS + "toprule",
          "Yield threshold & " + " & ".join(f"shape {c:.1f}" for c in cs) + " " + BS + BS, BS + "midrule"]
    lo_n, hi_n = 10 ** 9, 0
    for y in ys:
        vals = [sum(passes(x, y, c) for x in grid) for c in cs]
        lo_n, hi_n = min(lo_n, *vals), max(hi_n, *vals)
        st.append(f"{y:.2f} & " + " & ".join((BS + "textbf{" + str(v) + "}") if (y == 0.5 and c == 0.9) else str(v) for v, c in zip(vals, cs)) + " " + BS + BS)
        print("sensitivity", y, vals)
    st += [BS + "bottomrule", BS + "end{tabular}"]
    (HERE / "tables" / "t_sensitivity.tex").write_text("\n".join(st) + "\n", encoding="utf-8")
    out += [cmd("SensPassMin", str(lo_n)), cmd("SensPassMax", str(hi_n))]

    (HERE / "numbers_metrics.tex").write_text("% generated by make_oe_metrics.py from results/canonical/*.csv\n" + "\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(tab))


if __name__ == "__main__":
    main()
