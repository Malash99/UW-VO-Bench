"""Generate comparison bar charts for the advisor presentation."""
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

OUT = Path(r"D:\Operation Younas\4 dinoVo\UW-VO-Bench\paper_assets\figures\presentation")
OUT.mkdir(parents=True, exist_ok=True)

VARIANTS = ["Raw", "CLAHE", "HE+Denoise", "CLAHE+Sharpen", "FUnIE-GAN", "U-Shape", "Semi-UIR"]

VO = {
    "TartanVO":   {"m1": [2.855, 2.997, 2.808, 3.016, 3.877, 3.626, 3.001],
                   "m2": [1.590, 1.754, 1.609, 1.778, 4.196, 2.327, 1.443]},
    "DROID-SLAM": {"m1": [0.954, 0.742, 1.253, 0.820, 0.915, 1.893, 0.533],
                   "m2": [0.425, 0.424, 0.425, 0.424, 0.429, 0.430, 0.424]},
    "DPVO":       {"m1": [0.791, 0.933, 1.043, 0.982, 1.001, 0.864, 0.796],
                   "m2": [0.534, 0.494, 0.529, 0.530, 0.489, 0.397, 0.649]},
}

VIO = {
    "ORB-SLAM3":   {"m1": [2.235, 6.513, 5.747, 0.676, 0.006, 0.006, 0.833],
                    "m2": [0.273, 0.285, 5.446, 0.275, np.nan, np.nan, 5.455]},
    "VINS-Fusion": {"m1": [0.947, 0.679, 0.990, np.nan, 0.866, 6.360, 6.303],
                    "m2": [0.436, 0.335, 0.581, 0.251, 5.765, 1.146, 0.454]},
}

def plot(group_name, data, fname, ymax=None):
    x = np.arange(len(VARIANTS))
    models = list(data.keys())
    n = len(models)
    width = 0.8 / (n * 2)
    fig, ax = plt.subplots(figsize=(13, 5))
    colors = plt.cm.tab10.colors
    for i, m in enumerate(models):
        ax.bar(x + (2*i - n + 0.5) * width, data[m]["m1"], width, label=f"{m} mclab_1", color=colors[2*i])
        ax.bar(x + (2*i - n + 1.5) * width, data[m]["m2"], width, label=f"{m} mclab_2", color=colors[2*i+1])
    ax.set_xticks(x); ax.set_xticklabels(VARIANTS, rotation=15)
    ax.set_ylabel("ATE RMSE Sim(3) [m] — lower is better")
    ax.set_title(f"{group_name}: raw + 3 classical + 3 learning enhancements on NTNU MCLab")
    ax.legend(loc="upper left", fontsize=8, ncol=n)
    ax.grid(axis="y", alpha=0.3)
    if ymax: ax.set_ylim(0, ymax)
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=130)
    plt.close(fig)
    print("wrote", OUT / fname)

plot("Visual Odometry", VO, "vo_enhancement_comparison.png", ymax=4.5)
plot("Visual-Inertial Odometry", VIO, "vio_enhancement_comparison.png", ymax=7.5)

# Cross-method best-variant comparison
BEST = {
    "TartanVO (raw, UW-K)": (2.855, 1.590),
    "TartanVO + HE+Denoise":(2.808, 1.609),
    "DROID-SLAM (raw)":     (0.954, 0.425),
    "DROID-SLAM + Semi-UIR":(0.533, 0.424),
    "DPVO (raw)":           (0.791, 0.534),
    "DPVO + U-Shape":       (0.864, 0.397),
    "ORB-SLAM3 (raw)":      (2.235, 0.273),
    "ORB-SLAM3 + CLAHE+Sharp":(0.676, 0.275),
    "VINS-Fusion (raw)":    (0.947, 0.436),
    "VINS-Fusion + CLAHE":  (0.679, 0.335),
}
labels = list(BEST.keys())
m1 = [BEST[k][0] for k in labels]
m2 = [BEST[k][1] for k in labels]
x = np.arange(len(labels))
fig, ax = plt.subplots(figsize=(13, 5.5))
ax.bar(x - 0.2, m1, 0.4, label="mclab_1", color="#1f77b4")
ax.bar(x + 0.2, m2, 0.4, label="mclab_2", color="#ff7f0e")
ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha="right")
ax.set_ylabel("ATE RMSE Sim(3) [m]")
ax.set_title("Cross-method leaderboard: raw vs best enhancement (NTNU MCLab)")
ax.legend(); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(OUT / "leaderboard.png", dpi=130); plt.close(fig)
print("wrote", OUT / "leaderboard.png")

# FPS comparison (end-to-end including enhancement)
FPS = {
    "TartanVO":    [11.6, 14.8, 17.4, 12.8, 11.8, 8.3, 1.65],
    "DROID-SLAM":  [24.0, 21.0, 27.6, 23.0, 17.6, 9.5, 1.7],
    "DPVO":        [12.7, 10.7, 11.9, 10.9, 9.7,  6.6, 1.6],
    "ORB-SLAM3":   [9.0,  None, None, 8.5, None, None, None],
    "VINS-Fusion": [7.0,  7.0,  7.1,  7.1, 7.0,  7.0, 7.0],
}
x = np.arange(len(VARIANTS))
n = len(FPS)
w = 0.8 / n
fig, ax = plt.subplots(figsize=(13, 5))
for i, (m, vals) in enumerate(FPS.items()):
    vplot = [v if v is not None else 0 for v in vals]
    ax.bar(x + (i - n/2 + 0.5) * w, vplot, w, label=m)
ax.set_xticks(x); ax.set_xticklabels(VARIANTS, rotation=15)
ax.set_ylabel("End-to-end throughput (frames / s)")
ax.set_title("Runtime cost of each (model, enhancement) pair — RTX 5060 Ti, 720x540")
ax.axhline(20, color="red", ls="--", alpha=0.5, label="20 Hz capture rate")
ax.legend(ncol=3, fontsize=8); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(OUT / "fps_comparison.png", dpi=130); plt.close(fig)
print("wrote", OUT / "fps_comparison.png")
