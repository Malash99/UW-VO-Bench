"""
Generate paper-ready assets from experiment results.

Reads results/experiment_log.json and produces:
  - paper_assets/figures/{exp_id}_{seq}_trajectory.png  (copied from results/)
  - paper_assets/tables/results_summary.csv             (all experiments)
  - paper_assets/tables/results_summary.tex             (LaTeX tabular block)
  - README.md auto-generated section (between marker comments)

Idempotent: re-running is always safe. Only copies files if the source is
newer than the destination (or --force is given).

Usage:
    python scripts/generate_paper_assets.py
    python scripts/generate_paper_assets.py --force
"""

import argparse
import csv
import json
import os
import shutil
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_FILE = os.path.join(PROJECT_ROOT, "results", "experiment_log.json")
ASSETS_DIR = os.path.join(PROJECT_ROOT, "paper_assets")
FIGURES_DIR = os.path.join(ASSETS_DIR, "figures")
TABLES_DIR = os.path.join(ASSETS_DIR, "tables")
README_FILE = os.path.join(PROJECT_ROOT, "README.md")

AUTO_BEGIN = "<!-- AUTO-GENERATED-BEGIN -->"
AUTO_END = "<!-- AUTO-GENERATED-END -->"

# Which sequences to feature per experiment (keeps README manageable)
FEATURED_SEQUENCES = {
    "exp_001": ["P000", "P004", "P008"],   # short + long TartanAir
    "exp_002": ["dumbbell"],
    "exp_003": ["mclab_1", "mclab_2"],
    "exp_003b": ["mclab_1", "mclab_2"],
}


def _source_path(exp: dict, seq: str) -> str:
    """Resolve the trajectory PNG path for a given experiment + sequence."""
    results_dir = os.path.join(PROJECT_ROOT, exp["results_dir"])
    exp_id = exp["id"]

    if exp_id == "exp_001":
        return os.path.join(results_dir, f"ocean_{seq}_trajectory.png")
    elif exp_id == "exp_002":
        return os.path.join(results_dir, "trajectory.png")
    else:
        # MCLab-style: results_dir/seq/trajectory.png
        return os.path.join(results_dir, seq, "trajectory.png")


def _dest_name(exp_id: str, seq: str) -> str:
    return f"{exp_id}_{seq}_trajectory.png"


def copy_figures(experiments: list, force: bool):
    os.makedirs(FIGURES_DIR, exist_ok=True)
    copied = skipped = missing = 0

    for exp in experiments:
        exp_id = exp["id"]
        featured = FEATURED_SEQUENCES.get(exp_id, exp.get("sequences", []))

        for seq in featured:
            src = _source_path(exp, seq)
            if not os.path.exists(src):
                print(f"  MISSING: {src}")
                missing += 1
                continue

            dst = os.path.join(FIGURES_DIR, _dest_name(exp_id, seq))
            if not force and os.path.exists(dst):
                if os.path.getmtime(src) <= os.path.getmtime(dst):
                    skipped += 1
                    continue

            shutil.copy2(src, dst)
            print(f"  Copied: {_dest_name(exp_id, seq)}")
            copied += 1

    print(f"  Figures: {copied} copied, {skipped} up-to-date, {missing} missing")


def _flat_rows(experiments: list) -> list:
    """Flatten experiments into one row per sequence for tables."""
    rows = []
    for exp in experiments:
        exp_id = exp["id"]
        model = exp["model"]
        dataset = exp["dataset"]
        stage = exp.get("stage", "")
        summary = exp.get("summary", {})

        seqs = exp.get("sequences", [])
        if len(seqs) == 1:
            seq = seqs[0]
            rows.append({
                "exp_id": exp_id,
                "model": model,
                "dataset": dataset,
                "sequence": seq,
                "stage": stage,
                "frames": summary.get("total_frames", summary.get("num_frames", "")),
                "ate_rmse": summary.get("ate_rmse", summary.get("ate_rmse_mean", "")),
                "scale": summary.get("scale", summary.get("scale_mean", "")),
                "rpe_trans": summary.get("rpe_trans_mean", ""),
                "rpe_rot": summary.get("rpe_rot_mean", ""),
                "fps": summary.get("fps", summary.get("fps_mean", "")),
                "tracking": summary.get("tracking_rate", ""),
            })
        else:
            # One row per sequence
            for seq in seqs:
                ate_key = f"ate_rmse_{seq}" if f"ate_rmse_{seq}" in summary else "ate_rmse_mean"
                scale_key = f"scale_{seq}" if f"scale_{seq}" in summary else "scale_mean"
                rows.append({
                    "exp_id": exp_id,
                    "model": model,
                    "dataset": f"{dataset} ({seq})",
                    "sequence": seq,
                    "stage": stage,
                    "frames": summary.get("total_frames", ""),
                    "ate_rmse": summary.get(ate_key, summary.get("ate_rmse_mean", "")),
                    "scale": summary.get(scale_key, summary.get("scale_mean", "")),
                    "rpe_trans": summary.get("rpe_trans_mean", ""),
                    "rpe_rot": summary.get("rpe_rot_mean", ""),
                    "fps": summary.get("fps_mean", summary.get("fps", "")),
                    "tracking": summary.get("tracking_rate", ""),
                })
    return rows


def write_csv(rows: list):
    os.makedirs(TABLES_DIR, exist_ok=True)
    path = os.path.join(TABLES_DIR, "results_summary.csv")
    fields = ["exp_id", "model", "dataset", "sequence", "stage",
              "frames", "ate_rmse", "scale", "rpe_trans", "rpe_rot", "fps", "tracking"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  CSV: {os.path.relpath(path, PROJECT_ROOT)}")


def _fmt(val, decimals=3):
    if val == "" or val is None:
        return "—"
    try:
        return f"{float(val):.{decimals}f}"
    except (ValueError, TypeError):
        return str(val)


def write_latex(rows: list):
    os.makedirs(TABLES_DIR, exist_ok=True)
    path = os.path.join(TABLES_DIR, "results_summary.tex")
    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{UW-VO-Bench: TartanVO Benchmark Results (Stage 1)}",
        r"\label{tab:tartanvo_results}",
        r"\begin{tabular}{llrrrrrr}",
        r"\hline",
        r"Exp & Dataset & Frames & ATE RMSE (m) & Scale & RPE Trans & RPE Rot & FPS \\",
        r"\hline",
    ]
    for r in rows:
        dataset = r["dataset"].replace("_", r"\_")
        exp_id = r["exp_id"].replace("_", r"\_")
        lines.append(
            f"{exp_id} & {dataset} & {r['frames']} & "
            f"{_fmt(r['ate_rmse'])} & {_fmt(r['scale'])} & "
            f"{_fmt(r['rpe_trans'])} & {_fmt(r['rpe_rot'], 2)} & "
            f"{_fmt(r['fps'], 1)} \\\\"
        )
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  LaTeX: {os.path.relpath(path, PROJECT_ROOT)}")


def _markdown_table(rows: list) -> str:
    header = "| Exp | Model | Dataset | Frames | ATE RMSE (m) | Scale | RPE Trans (m/f) | RPE Rot (°/f) | FPS |"
    sep    = "|-----|-------|---------|--------|-------------|-------|-----------------|---------------|-----|"
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"| {r['exp_id']} | {r['model']} | {r['dataset']} | {r['frames']} | "
            f"{_fmt(r['ate_rmse'])} | {_fmt(r['scale'])} | "
            f"{_fmt(r['rpe_trans'])} | {_fmt(r['rpe_rot'], 2)} | "
            f"{_fmt(r['fps'], 1)} |"
        )
    return "\n".join(lines)


def _figure_section(experiments: list) -> str:
    exp_titles = {
        "exp_001": "TartanVO on TartanAir Ocean (in-domain — best results, scale≈1.0)",
        "exp_002": "TartanVO on NTNU Dumbbell (scale=0.033, catastrophic failure)",
        "exp_003": "TartanVO on NTNU MCLab — air intrinsics, no undistortion (wrong)",
        "exp_003b": "TartanVO on NTNU MCLab — underwater intrinsics + fisheye undistortion (corrected)",
    }

    blocks = []
    for exp in experiments:
        exp_id = exp["id"]
        title = exp_titles.get(exp_id, f"{exp['model']} on {exp['dataset']}")
        featured = FEATURED_SEQUENCES.get(exp_id, exp.get("sequences", []))
        img_lines = []
        for seq in featured:
            fig_name = _dest_name(exp_id, seq)
            fig_path = f"paper_assets/figures/{fig_name}"
            img_lines.append(f"![{seq}]({fig_path})")
        if img_lines:
            blocks.append(f"### {exp_id}: {title}\n\n" + "\n\n".join(img_lines))

    return "\n\n".join(blocks)


def update_readme(experiments: list, rows: list):
    if not os.path.exists(README_FILE):
        print("  README.md not found — skipping update")
        return

    with open(README_FILE, encoding="utf-8") as f:
        content = f.read()

    if AUTO_BEGIN not in content or AUTO_END not in content:
        print("  README.md missing auto-generated markers — skipping update")
        return

    table_md = _markdown_table(rows)
    figures_md = _figure_section(experiments)

    generated = (
        f"{AUTO_BEGIN}\n"
        f"## Results Summary\n\n"
        f"{table_md}\n\n"
        f"## Trajectory Figures\n\n"
        f"{figures_md}\n"
        f"{AUTO_END}"
    )

    before = content[:content.index(AUTO_BEGIN)]
    after = content[content.index(AUTO_END) + len(AUTO_END):]
    new_content = before + generated + after

    with open(README_FILE, "w", encoding="utf-8") as f:
        f.write(new_content)
    print(f"  README.md auto-generated section updated")


def main():
    parser = argparse.ArgumentParser(description="Generate paper assets from experiment results")
    parser.add_argument("--force", action="store_true", help="Re-copy figures even if up-to-date")
    args = parser.parse_args()

    if not os.path.exists(LOG_FILE):
        print(f"ERROR: {LOG_FILE} not found")
        sys.exit(1)

    with open(LOG_FILE, encoding="utf-8") as f:
        experiments = json.load(f)

    print(f"Loaded {len(experiments)} experiments from experiment_log.json")

    print("\n[1] Copying figures to paper_assets/figures/")
    copy_figures(experiments, force=args.force)

    rows = _flat_rows(experiments)

    print("\n[2] Writing tables")
    write_csv(rows)
    write_latex(rows)

    print("\n[3] Updating README.md")
    update_readme(experiments, rows)

    print(f"\nDone. Next: git add paper_assets/ README.md results/experiment_log.json && git commit && git push")


if __name__ == "__main__":
    main()
