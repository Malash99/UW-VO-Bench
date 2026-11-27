"""Re-render the six paper figures for the Ocean Engineering manuscript with print-legible text.

Calls the unchanged figure functions of scripts/make_paper_figures.py and scripts/make_paper_tables.py (same data,
same code path as the JIRS figures) but writes to paper_assets/oe/figures/ and enlarges every text element before
saving, so that labels stay readable at the journal's column width. The JIRS figures are not touched.

    python paper_assets/oe/make_oe_figures.py
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.text as mtext
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import make_paper_figures as mpf  # noqa: E402
import make_paper_tables as mpt  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
# font scale per figure: chosen so that the smallest text is about 6 pt or more at the printed width
SCALE = {"image_streams": 2.1, "trajectories_raw": 1.95, "trajectories_best": 1.3, "failure_asymmetry": 1.12,
         "sim3_vs_se3": 1.15, "enh_matrix": 1.3}
_savefig = Figure.savefig
_done = set()


def savefig(self, fname, *a, **k):
    stem = Path(fname).stem
    if id(self) not in _done:
        _done.add(id(self))
        for t in self.findobj(mtext.Text):
            t.set_fontsize(t.get_fontsize() * SCALE.get(stem, 1.0))
        if stem == "sim3_vs_se3":  # the default legend position covers data points
            self.axes[0].get_legend().set_loc("lower right")
        if stem.startswith(("trajectories", "failure")):  # fewer ticks, so the enlarged labels do not collide
            for ax in self.axes:
                ax.xaxis.set_major_locator(MaxNLocator(4)); ax.yaxis.set_major_locator(MaxNLocator(5))
        if stem == "trajectories_raw":  # short titles and a shared legend, so the enlarged text does not collide
            for ax in self.axes:
                lines = ax.get_title().split("\n")
                name = lines[0].replace(", raw", "").replace(" (MI)", "")
                sub = lines[1].replace("ATE$_{Sim3}$ ", "") if len(lines) > 1 else ""
                ax.set_title(f"{name}\n{sub}", fontsize=ax.title.get_fontsize())
                ax.yaxis.set_major_locator(MaxNLocator(3))
            leg = self.axes[0].get_legend()
            if leg is not None:
                handles, labels = self.axes[0].get_legend_handles_labels()
                fs = leg.get_texts()[0].get_fontsize(); leg.remove()
                labels = [lab.replace("pGT", "reference (pseudo-ground-truth)") for lab in labels]
                self.tight_layout(rect=(0, 0.07, 1, 1))
                self.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=fs)
        elif stem != "enh_matrix":
            self.tight_layout()
    return _savefig(self, fname, *a, **k)


def main():
    OUT.mkdir(exist_ok=True)
    Figure.savefig = savefig
    mpf.FIGS = OUT
    mpt.FIGS = OUT
    mpf.main()
    rows = mpt.load()
    mpt.fig_sim3_vs_se3(rows)
    mpt.fig_enh_matrix(rows)
    print("OE figures written to", OUT)


if __name__ == "__main__":
    main()
