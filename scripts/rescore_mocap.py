"""
Score cells run on NTNU subset-3 sequences that have MOTION-CAPTURE ground truth, with EXACTLY the canonical
protocol of scripts/rescore_benchmark.py (same association tolerance, gates, Sim(3)/SE(3)/scale, fixed-dt RPE).

The reference here is <ntnu_data_root>/<seq>/groundtruth.tum = the Qualisys motion-capture trajectory released by
the dataset authors ("artifacts removed", piecewise-continuous), NOT a VIO output.

Registry: every directory results/mocap/<system>[_<dataset>]_<stream>/<seq>/ containing pred_poses.txt (+ gt_poses_matched.txt
for fmt A, written by the DROID/DPVO runners; or + timestamps.txt for fmt C, TartanVO; raw dumps for fmt B, ORB/VINS).
A run directory that holds only a log (estimator crashed before writing a trajectory) is FAIL_CRASH.
Diagnostic runs under results/mocap_diag/ are scored too (macros MocapDiag..., CSV mocap_diag_rescored.csv, never in tables).

Sequences: dumbbell (NTNU motion-capture subset, Qualisys), haud_NN (HAUD, Song et al. 2021, 150 Hz motion capture
resampled by the dataset authors to the 30 Hz image stamps) and mocap_NN (NTNU subset-3 "mocap-gt": the benchmark vehicle
and camera in the MC-Lab basin tracked by Qualisys motion capture, traj_NN_mocap.tum, mocap frame = body frame).

Output: results/canonical/mocap_rescored.csv , paper_assets/{jirs,oe}/numbers_mocap.tex ,
        paper_assets/{jirs,oe}/tables/t_mocap.tex (Dumbbell) , t_mocap_haud.tex (HAUD) , t_mocap_ntnu.tex (subset-3)
Usage:  python scripts/rescore_mocap.py
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
import rescore_benchmark as rb  # noqa: E402
from src.utils.paths import ntnu_data_root  # noqa: E402

MOCAP = PROJECT_ROOT / "results" / "mocap"
OUT = PROJECT_ROOT / "results" / "canonical"
BS = chr(92)
SYSTEMS = {"dpvo": "DPVO", "droid": "DROID-SLAM", "tartanvo": "TartanVO (scale-free)",
           "orbslam3": "ORB-SLAM3 mono-inertial", "vinsfusion": "VINS-Fusion mono-inertial"}
STREAMS = {"raw": "raw", "clahe": "CLAHE", "he_denoise": "HE+Denoise", "clahe_sharpen": "CLAHE+Sharpen",
           "funiegan": "FUnIE-GAN", "ushape": "U-Shape", "semiuir": "Semi-UIR"}
TAG = {"DPVO": "DPVO", "DROID-SLAM": "DROIDSLAM", "TartanVO (scale-free)": "TartanVO",
       "ORB-SLAM3 mono-inertial": "ORBSLAM", "VINS-Fusion mono-inertial": "VINSFusion"}


def _gt(seq):
    p = ntnu_data_root() / seq / "groundtruth.tum"
    return np.loadtxt(p) if p.exists() else None


def _img_ts(seq):
    return np.loadtxt(ntnu_data_root() / seq / "timestamps.txt", usecols=0)


def score_dir(d: Path, seq: str, gt):
    img_ts = _img_ts(seq); n_input = len(img_ts); seq_dur = float(img_ts[-1] - img_ts[0])
    pf = d / "pred_poses.txt"
    if not pf.exists():
        if any((d / n).exists() for n in ("orbslam3.log", "docker.log", "vins.log")):
            return dict(status="FAIL_CRASH", note="estimator exited without writing a trajectory (see log)")
        return None
    first = open(pf).readline()
    has_header = first.strip().startswith("tx")
    if (d / "gt_poses_matched.txt").exists():                        # fmt A (DROID / DPVO): matched subset, index-aligned
        pred = np.loadtxt(pf, skiprows=1 if has_header else 0)
        m = json.load(open(d / "metrics.json")) if (d / "metrics.json").exists() else {}
        n_emitted = int(m.get("n_frames", n_input))
        j, ok = rb._associate(img_ts[:n_emitted], gt)
        if ok.sum() != len(pred):
            return dict(status="ERROR", note=f"association mismatch: {ok.sum()} matched frames vs {len(pred)} stored poses")
        ts = img_ts[:n_emitted][ok]; gt7 = gt[j[ok], 1:8]
        return rb._score(ts, pred, gt7, n_emitted, n_input, "timestamps.txt", ts_emitted=img_ts[:n_emitted], seq_dur=seq_dur)
    if (d / "timestamps.txt").exists():                              # fmt C (TartanVO): one pose per fed frame
        pred = np.loadtxt(pf); ts = np.loadtxt(d / "timestamps.txt"); n = min(len(ts), len(pred)); ts, pred = ts[:n], pred[:n]
        j, ok = rb._associate(ts, gt)
        return rb._score(ts[ok], pred[ok], gt[j[ok], 1:8], n, n_input, "timestamps.txt", ts_emitted=ts, seq_dur=seq_dur)
    arr = rb._read_pred_B(d)                                         # fmt B (ORB-SLAM3 / VINS-Fusion raw dumps)
    if arr is None or len(arr) < 3:
        return dict(status="FAIL_CRASH", note="no trajectory written")
    j, ok = rb._associate(arr[:, 0], gt)
    return rb._score(arr[ok, 0], arr[ok, 1:8], gt[j[ok], 1:8], len(arr), n_input, "pred timestamps", ts_emitted=arr[:, 0], seq_dur=seq_dur)


MOCAP_DIAG = PROJECT_ROOT / "results" / "mocap_diag"
HAUD_SEQS = ["haud_02", "haud_04", "haud_07", "haud_09"]
NTNU_MOCAP_SEQS = [f"mocap_{i:02d}" for i in range(1, 7)]
_WORD = {"01": "One", "02": "Two", "03": "Three", "04": "Four", "05": "Five", "06": "Six", "07": "Seven", "09": "Nine"}
ORDER = ["TartanVO (scale-free)", "DPVO", "DROID-SLAM", "ORB-SLAM3 mono-inertial", "VINS-Fusion mono-inertial"]
SHORT = {"TartanVO (scale-free)": "TartanVO", "DPVO": "DPVO", "DROID-SLAM": "DROID-SLAM",
         "ORB-SLAM3 mono-inertial": "ORB-SLAM3 (MI)", "VINS-Fusion mono-inertial": "VINS-Fusion (MI)"}
FAIL_SHORT = {"FAIL_YIELD": "yield", "FAIL_SCALE": "scale", "FAIL_CRASH": "crash", "NO_DATA": "n/a", "ERROR": "err"}
DIAG_TAGS = ("haudnoise",)


def _parse_cell(name):
    """<sys>[_<dataset>]_<stream>[_<tag>] -> (method, stream, tag) or None."""
    parts = name.split("_")
    sysk = parts[0]
    rest = parts[2:] if len(parts) > 2 and parts[1] in ("mclab", "haud") else parts[1:]
    tag = ""
    if rest and rest[-1] in DIAG_TAGS:
        tag = rest[-1]; rest = rest[:-1]
    streamk = {"hedenoise": "he_denoise", "clahesharpen": "clahe_sharpen"}.get("_".join(rest), "_".join(rest))
    if sysk not in SYSTEMS or streamk not in STREAMS:
        return None
    return SYSTEMS[sysk], STREAMS[streamk], tag


def _scan(root, gts, extra_tag=""):
    rows = []
    for cell_dir in sorted(root.glob("*_*")):
        if not cell_dir.is_dir() or cell_dir.name == "logs":
            continue
        parsed = _parse_cell(cell_dir.name)
        if parsed is None:
            continue
        method, enh, tag = parsed
        tag = (extra_tag + tag) if extra_tag else tag
        for seq_dir in sorted(p for p in cell_dir.iterdir() if p.is_dir()):
            seq = seq_dir.name
            if seq not in gts:
                gts[seq] = _gt(seq)
            if gts[seq] is None:
                continue
            r = score_dir(seq_dir, seq, gts[seq]) or dict(status="NO_DATA")
            # Collapse gate: the absolute threshold s < 0.01 of the grid was set for 20 Hz vehicle data in metres;
            # a frame-to-frame network's arbitrary unit can legitimately give s ~ 0.005 at 30 Hz and 0.14 m/s.
            # On these sequences only the shape criterion (Sim(3) ATE >= 0.9 x reference spread) defines collapse.
            # mocap_NN (subset-3) is the grid vehicle at 20 Hz in metres: it keeps the grid gate unchanged.
            if not seq.startswith("mocap_") and r.get("status") == "FAIL_SCALE" and r.get("ate_sim3_over_spread", 1.0) < rb.COLLAPSE_REL:
                r["status"] = "SCALEOUT"; r["note"] = (r.get("note", "") + " s<0.01 but shape intact (collapse by spread only)").strip()
            r.update(method=method, enhancement=enh, seq=seq, reference="motion capture", tag=tag,
                     source_file=str(seq_dir.relative_to(PROJECT_ROOT)))
            rows.append(r)
            print(f"{r['method'][:22]:22s} {r['enhancement']:8s} {seq:9s} {tag:18s} {r['status']:10s} "
                  f"Sim3 {r.get('ate_sim3_rmse', float('nan')):.3f}  SE3 {r.get('ate_se3_rmse', float('nan')):.3f}  "
                  f"s {r.get('scale', float('nan')):.3f}  yield {r.get('time_yield', 0):.2f}  cov {r.get('gt_coverage', 0):.2f}  "
                  f"{r.get('note', '')}")
    return rows


def _seq_tag(seq):
    if seq == "dumbbell":
        return "Dumbbell"
    if seq.startswith("mocap_"):
        return "Ntnu" + _WORD[seq[-2:]]
    return "Haud" + _WORD[seq[-2:]]


def _macros_for(r, prefix):
    tag = prefix + TAG[r["method"]] + re.sub(r"[^A-Za-z]", "", r["enhancement"]).replace("raw", "Raw") + _seq_tag(r["seq"]) + \
          "".join(t.capitalize() for t in re.findall(r"[a-z]+", r.get("tag", "")))
    out = []
    for field, suf, nd in (("ate_sim3_rmse", "SimATE", 3), ("ate_se3_rmse", "SeATE", 3), ("scale", "Scale", 3),
                           ("time_yield", "Yield", 2), ("gt_coverage", "Cov", 2), ("rpe_trans_1s", "RpeT", 3),
                           ("eval_traj_len_m", "Len", 1), ("eval_duration_s", "Dur", 1)):
        v = r.get(field)
        out.append(f"{BS}newcommand{{{BS}{tag}{suf}}}{{{v:.{nd}f}}}" if isinstance(v, float) else f"{BS}newcommand{{{BS}{tag}{suf}}}{{--}}")
    out.append(f"{BS}newcommand{{{BS}{tag}Status}}{{{r['status']}}}")
    return out


def haud_motion_macros(seqs=HAUD_SEQS, prefix="HaudMot", label="HAUD", rate_hz=30):
    """Motion statistics of the motion-capture trajectories: path length, duration, speed over a
    1 s window, depth range, and the vertical path fraction computed on 1 s box-smoothed positions (the raw
    motion-capture jitter would otherwise inflate the summed |dz|). k = samples per second (HAUD 30 Hz; subset-3 from
    the median sample spacing of groundtruth.tum)."""
    out = [f"% --- {label} motion statistics (groundtruth.tum) ---"]
    tot_len = tot_dur = 0.0
    for seq in seqs:
        g = _gt(seq)
        if g is None:
            continue
        t = g[:, 0]; p = g[:, 1:4]
        k = rate_hz if rate_hz else max(2, int(round(1.0 / float(np.median(np.diff(t))))))
        L = float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))); dur = float(t[-1] - t[0])
        v1 = np.linalg.norm(p[k:] - p[:-k], axis=1) / (t[k:] - t[:-k])
        ps = np.array([np.convolve(p[:, i], np.ones(k) / k, "valid") for i in range(3)]).T
        horiz = np.linalg.norm(np.diff(ps[:, :2], axis=0), axis=1).sum(); vert = np.abs(np.diff(ps[:, 2])).sum()
        gaps = np.diff(t)[np.diff(t) > 0.1]                       # ground-truth drop-outs (piecewise-continuous references)
        vals = {"Len": (L, 1), "Dur": (dur, 0), "SpeedMed": (float(np.median(v1)), 2), "SpeedPNF": (float(np.percentile(v1, 95)), 2),
                "ZRange": (float(np.ptp(p[:, 2])), 2), "VertFrac": (100 * vert / horiz, 1),
                "XYExtent": (float(max(np.ptp(p[:, 0]), np.ptp(p[:, 1]))), 1), "Nframes": (len(t), 0),
                "GtPieces": (len(gaps) + 1, 0), "GtMaxGap": (float(gaps.max()) if len(gaps) else 0.0, 1),
                "GtCovPct": (100 * (1 - gaps.sum() / dur), 0)}
        for k_, (v_, nd) in vals.items():
            out.append(f"{BS}newcommand{{{BS}{prefix}{_seq_tag(seq)}{k_}}}{{{v_:.{nd}f}}}")
        tot_len += L; tot_dur += dur
    out.append(f"{BS}newcommand{{{BS}{prefix}TotalLen}}{{{tot_len:.1f}}}")
    out.append(f"{BS}newcommand{{{BS}{prefix}TotalDur}}{{{tot_dur:.0f}}}")
    return out


def _cam_body_lever_cm():
    """|t| of the camera->body (IMU) transform of the benchmark rig (Kalibr air extrinsic as used by ORB-SLAM3): the
    resolution of comparisons between camera-frame estimates and the body-frame motion capture of subset-3."""
    m = re.search(r"IMU\.T_b_c1:.*?data:\s*\[([^\]]*)\]",
                  (PROJECT_ROOT / "configs" / "orbslam3" / "MCLab_mono_inertial.yaml").read_text(encoding="utf-8"), re.S)
    T = np.array([float(x) for x in m.group(1).replace(chr(10), " ").split(",")]).reshape(4, 4)
    return 100 * float(np.linalg.norm(T[:3, 3]))


def table_dumbbell(rows):
    L = [r"BSbegin{tabular}{@{}llrrrrr@{}}", r"BStoprule",
         r"System & Stream & ATE$_{BSmathrm{Sim}(3)}$ [m] & ATE$_{BSmathrm{SE}(3)}$ [m] & $BShat{s}$ & Yield & RPE$_t^{1BS,BSmathrm{s}}$ [m] BSBS",
         r"BSmidrule"]
    L = [x.replace("BS", BS) for x in L]
    for r in sorted(rows, key=lambda r: (ORDER.index(r["method"]), r["enhancement"])):
        if r["status"] not in ("OK", "SCALEOUT"):
            L.append(f"{SHORT[r['method']]} & {r['enhancement']} & " + " & ".join([BS + "textsc{fail}"] * 5) + " " + BS + BS); continue
        dag = "$^" + BS + "dagger$" if r["status"] == "SCALEOUT" else ""
        L.append(f"{SHORT[r['method']]} & {r['enhancement']} & {r['ate_sim3_rmse']:.3f} & {r['ate_se3_rmse']:.3f} & "
                 f"{r['scale']:.3f}{dag} & {r['time_yield']:.2f} & {r['rpe_trans_1s']:.3f} " + BS + BS)
    L += [BS + "bottomrule", BS + "end{tabular}"]
    return "\n".join(L)


def _seq_label(seq):
    """Printed sequence name: HAUD keeps the dataset's numbering; subset-3 is MoCap-N so that it is never confused with MC-1/MC-2."""
    return ("MoCap-" + str(int(seq[-2:]))) if seq.startswith("mocap_") else ("Seq.~" + seq[-2:])


def table_haud(rows, seq_list=HAUD_SEQS):
    """Rows: system x stream; columns: per sequence Sim(3) ATE, SE(3) ATE, scale. Failures: one spanning cell."""
    seqs = [s for s in seq_list if any(r["seq"] == s for r in rows)]
    by = {(r["method"], r["enhancement"], r["seq"]): r for r in rows}
    cols = "@{}ll" + "".join("rrr" for _ in seqs) + "@{}"
    L = [BS + "begin{tabular}{" + cols + "}", BS + "toprule",
         "& & " + " & ".join(BS + "multicolumn{3}{c}{" + _seq_label(s) + "}" for s in seqs) + " " + BS + BS]
    L.append(" ".join(BS + "cmidrule(lr){" + str(3 + 3 * i) + "-" + str(5 + 3 * i) + "}" for i in range(len(seqs))))
    L.append("System & Stream & " + " & ".join("Sim(3) & SE(3) & $" + BS + "hat{s}$" for _ in seqs) + " " + BS + BS)
    L.append(BS + "midrule")
    for m in ORDER:
        for e in ("raw", "CLAHE"):
            cells = []
            for s in seqs:
                r = by.get((m, e, s))
                if r is None:
                    cells.append(BS + "multicolumn{3}{c}{--}")
                elif r["status"] in ("OK", "SCALEOUT"):
                    dag = "$^" + BS + "dagger$" if r["status"] == "SCALEOUT" else ""
                    cells.append(f"{r['ate_sim3_rmse']:.3f} & {r['ate_se3_rmse']:.3f} & {r['scale']:.3f}{dag}")
                else:
                    cells.append(BS + "multicolumn{3}{c}{" + BS + "textsc{fail: " + FAIL_SHORT.get(r["status"], "fail") + "}}")
            L.append(f"{SHORT[m]} & {e} & " + " & ".join(cells) + " " + BS + BS)
    L += [BS + "bottomrule", BS + "end{tabular}"]
    return "\n".join(L)


def main():
    gts = {}
    rows = _scan(MOCAP, gts)
    diag = []
    if MOCAP_DIAG.exists():
        diag += _scan(MOCAP_DIAG, gts)
        for sub in sorted(MOCAP_DIAG.glob("untrimmed_*")):          # untrimmed_haud_04/<cell>/<seq>
            diag += _scan(sub, gts, extra_tag="untrimmed ")
    if not rows:
        print("no mocap cells under", MOCAP); return
    OUT.mkdir(exist_ok=True)
    fields = ["method", "enhancement", "seq", "reference", "status", "ate_sim3_rmse", "ate_se3_rmse", "scale",
              "ate_sim3_median", "ate_se3_median", "rpe_trans_1s", "rpe_rot_1s", "rpe_trans_1s_median", "rpe_rot_1s_median",
              "cam_body_offset_deg", "time_yield", "pose_yield", "gt_coverage", "n_input_frames", "n_emitted", "n_matched",
              "pose_rate_hz", "eval_traj_len_m", "eval_duration_s", "gt_spread_m", "ate_sim3_over_spread", "source_file", "note"]
    with open(OUT / "mocap_rescored.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    with open(OUT / "mocap_diag_rescored.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["tag"] + fields, extrasaction="ignore"); w.writeheader()
        for r in diag:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    macros = ["% AUTO-GENERATED by scripts/rescore_mocap.py (reference = motion capture) -- do not edit"]
    for r in rows:
        macros += _macros_for(r, "Mocap")
    macros.append("% --- diagnostic runs (results/mocap_diag): never in tables ---")
    for r in diag:
        macros += _macros_for(r, "MocapDiag")
    macros += haud_motion_macros()
    if any(r["seq"].startswith("mocap_") for r in rows):
        macros += haud_motion_macros(NTNU_MOCAP_SEQS, "NtnuMot", "NTNU subset-3 motion capture", rate_hz=0)
        macros.append(f"{BS}newcommand{{{BS}NtnuCamBodyLeverCm}}{{{_cam_body_lever_cm():.0f}}}")
    for pre, sp in (("Haud", "haud_"), ("Ntnu", "mocap_")):
        if not any(r["seq"].startswith(sp) for r in rows):
            continue
        macros.append(f"% --- {pre} counts per system x stream: N cells, Pass (OK + SCALEOUT), OK ---")
        for m in ORDER:
            for e in ("raw", "CLAHE"):
                cells = [r for r in rows if r["method"] == m and r["enhancement"] == e and r["seq"].startswith(sp)]
                tagm = pre + TAG[m] + re.sub(r"[^A-Za-z]", "", e).replace("raw", "Raw")
                macros.append(f"{BS}newcommand{{{BS}{tagm}N}}{{{len(cells)}}}")
                macros.append(f"{BS}newcommand{{{BS}{tagm}Pass}}{{{sum(r['status'] in ('OK', 'SCALEOUT') for r in cells)}}}")
                macros.append(f"{BS}newcommand{{{BS}{tagm}OK}}{{{sum(r['status'] == 'OK' for r in cells)}}}")
            allc = [r for r in rows if r["method"] == m and r["seq"].startswith(sp)]
            macros.append(f"{BS}newcommand{{{BS}{pre}{TAG[m]}N}}{{{len(allc)}}}")
            macros.append(f"{BS}newcommand{{{BS}{pre}{TAG[m]}FailN}}{{{sum(r['status'] not in ('OK', 'SCALEOUT') for r in allc)}}}")
        macros.append(f"{BS}newcommand{{{BS}n{pre}Cells}}{{{sum(r['seq'].startswith(sp) for r in rows)}}}")
    for paper in ("jirs", "oe"):                       # the OE manuscript is hand-maintained but shares the macro/table files
        pdir = PROJECT_ROOT / "paper_assets" / paper
        if not pdir.exists():
            continue
        (pdir / "numbers_mocap.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")
        tdir = pdir / "tables"; tdir.mkdir(exist_ok=True)
        (tdir / "t_mocap.tex").write_text(table_dumbbell([r for r in rows if r["seq"] == "dumbbell"]), encoding="utf-8")
        (tdir / "t_mocap_haud.tex").write_text(table_haud([r for r in rows if r["seq"].startswith("haud_")]), encoding="utf-8")
        if any(r["seq"].startswith("mocap_") for r in rows):
            (tdir / "t_mocap_ntnu.tex").write_text(table_haud([r for r in rows if r["seq"].startswith("mocap_")], NTNU_MOCAP_SEQS), encoding="utf-8")
    print(f"\n{len(rows)} cells (+{len(diag)} diagnostic) -> {OUT / 'mocap_rescored.csv'}")


if __name__ == "__main__":
    main()
