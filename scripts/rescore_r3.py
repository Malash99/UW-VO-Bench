"""
Round-3 additions, scored with EXACTLY the canonical protocol (rescore_benchmark._score / _score_cell):

  (a) the repeated runs of the resample-only control cells (scripts/run_control_repeats.py)
        -> results/canonical/control_repeats_rescored.csv, paper_assets/oe/tables/t_control_repeats.tex
  (b) the ONLINE ROVIO estimate recorded in the two motion-capture bags (scripts/extract_rovio_mocap.py),
      scored against motion capture
        -> results/canonical/rovio_mocap.csv

  macros of both -> paper_assets/oe/numbers_r3.tex

Usage:  python scripts/rescore_r3.py
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import rescore_benchmark as rb  # noqa: E402
import rescore_mocap as rm  # noqa: E402

OUT = ROOT / "results" / "canonical"
OE = ROOT / "paper_assets" / "oe"
BS = chr(92)
SYS = {"orbslam3": ("ORB-SLAM3 mono-inertial", "ORBSLAM", "ORB-SLAM3 (MI)"), "vinsfusion": ("VINS-Fusion mono-inertial", "VINSFusion", "VINS-Fusion (MI)")}
SEQ_TAG = {"mclab_1": ("One", "MC-1"), "mclab_2": ("Two", "MC-2")}
PASS = ("OK", "SCALEOUT")


def nc(name, val):
    return BS + "newcommand{" + BS + name + "}{" + str(val) + "}"


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def control_repeats(macros):
    rep = ROOT / "results" / "control_repeats"
    gts = {seq: rb._load_gt(seq) for seq in rb.SEQS}
    rows = []
    for run_dir in sorted(rep.glob("run_*"), key=lambda p: int(p.name.split("_")[1])):
        k = int(run_dir.name.split("_")[1])
        for sysk, (method, _, _) in SYS.items():
            for seq in rb.SEQS:
                d = run_dir / f"{sysk}_mclab_resample" / seq
                if not d.exists():
                    continue
                cell = dict(exp=f"ctl{k}", method=method, family="mono VIO (classical)", enh="resample", fmt="B",
                            dir=str(d.parent.relative_to(ROOT / "results")).replace("\\", "/"), platform="CPU-Docker")
                m = json.load(open(d / "metrics.json")) if (d / "metrics.json").exists() else {}
                log_entry = {"summary": {f"{seq}_status": m.get("status", "")}} if m else None
                r = rb._score_cell(cell, seq, gts[seq], log_entry)
                if r["status"] in ("NO_DATA", "ERROR") and ((d / "orbslam3.log").exists() or (d / "docker.log").exists()):
                    r["status"] = "FAIL_CRASH"; r["note"] = "container exited without writing a trajectory"
                r["run"] = k
                rows.append(r)
                print(f"run_{k} {sysk:10s} {seq} {r['status']:10s} Sim3 {r.get('ate_sim3_rmse', float('nan')):.3f} "
                      f"s {r.get('scale', float('nan')):.4g} yield {r.get('time_yield', 0):.2f}")
    if not rows:
        print("no control repeats yet"); return
    fields = ["run", "method", "enhancement", "seq", "status", "ate_sim3_rmse", "ate_se3_rmse", "scale", "time_yield",
              "ate_sim3_over_spread", "eval_traj_len_m", "n_emitted", "n_matched", "source_file", "note"]
    with open(OUT / "control_repeats_rescored.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    tab = [BS + "begin{tabular}{@{}llrlrr@{}}", BS + "toprule",
           "System & Seq. & Pass & Outcome of each run & ATE$_{" + BS + "mathrm{Sim}(3)}$ [m] of passing runs & $" + BS + "hat{s}$ of passing runs " + BS + BS, BS + "midrule"]
    code = {"OK": "pass", "SCALEOUT": "pass$^" + BS + "dagger$", "FAIL_YIELD": "Y", "FAIL_CRASH": "C"}
    tot_n = tot_pass = 0
    for sysk, (method, stag, tex) in SYS.items():
        for seq in rb.SEQS:
            cr = [r for r in rows if r["method"] == method and r["seq"] == seq]
            if not cr:
                continue
            ok = [r for r in cr if r["status"] in PASS]
            n, k = len(cr), len(ok)
            tot_n += n; tot_pass += k
            lo, hi = wilson(k, n)
            tag = "CtlRep" + stag + SEQ_TAG[seq][0]
            macros += [nc(tag + "N", n), nc(tag + "Pass", k), nc(tag + "WilsonLo", f"{100 * lo:.0f}"), nc(tag + "WilsonHi", f"{100 * hi:.0f}")]
            outs = []
            for r in cr:
                if r["status"] == "FAIL_SCALE":
                    outs.append("D" if abs(r.get("scale", 1.0)) < rb.COLLAPSE_S else "S")
                else:
                    outs.append(code.get(r["status"], r["status"]))
            if ok:
                sim = np.array([r["ate_sim3_rmse"] for r in ok]); sc = np.array([r["scale"] for r in ok])
                macros += [nc(tag + "SimMin", f"{sim.min():.3f}"), nc(tag + "SimMax", f"{sim.max():.3f}"), nc(tag + "SimMed", f"{np.median(sim):.3f}"),
                           nc(tag + "ScaleMin", f"{sc.min():.3f}"), nc(tag + "ScaleMax", f"{sc.max():.3f}")]
                fs = f"{sim.min():.3f}--{sim.max():.3f}" if f"{sim.min():.3f}" != f"{sim.max():.3f}" else f"{sim[0]:.3f}"
                fc = f"{sc.min():.3f}--{sc.max():.3f}" if f"{sc.min():.3f}" != f"{sc.max():.3f}" else f"{sc[0]:.3f}"
            else:
                fs = fc = "--"
            tab.append(f"{tex} & {SEQ_TAG[seq][1]} & {k}/{n} & {', '.join(outs)} & {fs} & {fc} " + BS + BS)
    tab += [BS + "bottomrule", BS + "end{tabular}"]
    (OE / "tables" / "t_control_repeats.tex").write_text("\n".join(tab) + "\n", encoding="utf-8")
    macros += [nc("CtlRepTotalN", tot_n), nc("CtlRepTotalPass", tot_pass), nc("CtlRepTotalFail", tot_n - tot_pass)]
    print("\n".join(tab))


def rovio_mocap(macros):
    rows = []
    for seq, word in (("mocap_01", "One"), ("mocap_02", "Two")):
        f = ROOT / "results" / "mocap" / "rovio_online" / seq / "rovio_odometry.tum"
        if not f.exists():
            print("missing", f); continue
        arr = np.loadtxt(f)
        arr = arr[np.argsort(arr[:, 0])]
        gt = rm._gt(seq)
        img_ts = rm._img_ts(seq); seq_dur = float(img_ts[-1] - img_ts[0])
        j, ok = rb._associate(arr[:, 0], gt)
        r = rb._score(arr[ok, 0], arr[ok, 1:8], gt[j[ok], 1:8], len(arr), len(img_ts), "header stamps", ts_emitted=arr[:, 0], seq_dur=seq_dur)
        r.update(seq=seq, method="ROVIO (online, recorded in the bag)", reference="motion capture", source_file=str(f.relative_to(ROOT)))
        rows.append(r)
        print(seq, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in
                    ("status", "ate_sim3_rmse", "ate_se3_rmse", "scale", "time_yield", "gt_coverage", "n_matched", "eval_traj_len_m", "ate_sim3_over_spread")})
        tag = "RovioMocap" + word
        s = r["scale"]
        macros += [nc(tag + "SimATE", f"{r['ate_sim3_rmse']:.3f}"), nc(tag + "SeATE", f"{r['ate_se3_rmse']:.3f}"), nc(tag + "Scale", f"{s:.3f}"),
                   nc(tag + "ScaleErr", f"{100 * abs(1 / s - 1):.0f}"), nc(tag + "Len", f"{r['eval_traj_len_m']:.1f}"),
                   nc(tag + "NormSim", f"{100 * r['ate_sim3_rmse'] / r['eval_traj_len_m']:.2f}"), nc(tag + "Yield", f"{r['time_yield']:.2f}"),
                   nc(tag + "NPoses", r["n_matched"])]
    if rows:
        keys = ["seq", "method", "reference", "status", "ate_sim3_rmse", "ate_se3_rmse", "scale", "time_yield", "gt_coverage", "n_emitted",
                "n_matched", "eval_traj_len_m", "eval_duration_s", "gt_spread_m", "ate_sim3_over_spread", "rpe_trans_1s", "source_file"]
        with open(OUT / "rovio_mocap.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader()
            for r in rows:
                w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def main():
    macros = ["% AUTO-GENERATED by scripts/rescore_r3.py -- do not edit"]
    control_repeats(macros)
    rovio_mocap(macros)
    (OE / "numbers_r3.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
