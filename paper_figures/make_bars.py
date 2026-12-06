import argparse
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(description="Figs 1 and 2: UIB-window vs whole-region error for every loss.")
ap.add_argument("--results-dir", default="results/paper")
ap.add_argument("--output-dir", default="results/figures")
args = ap.parse_args()
os.makedirs(args.output_dir, exist_ok=True)
SRC = {m: os.path.join(args.results_dir, f"uib_region_{m}_raw.csv") for m in ("jsd", "emd")}
C_UIB, C_REG = "#D55E00", "#0072B2"
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 6.8, "ytick.labelsize": 7, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.direction": "in", "ytick.direction": "in", "xtick.top": False, "ytick.right": True})

for metric, label in [("jsd", "JSD"), ("emd", "EMD")]:
    d = pd.read_csv(SRC[metric]).set_index("Loss").sort_values("Low_UIB")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1), gridspec_kw={"wspace": 0.22})
    x = np.arange(len(d)); w = 0.38
    panels = [("Low", "(a) Low-frequency half", "UIB windows (intensity-weighted)"),
              ("High", "(b) High-frequency half", r"3.3 $\mu$m window")]
    for ax, (reg, title, uiblab) in zip(axes, panels):
        ax.bar(x - w / 2, d[f"{reg}_UIB"], w, yerr=d[f"{reg}_UIB_sem"], color=C_UIB, label=uiblab,
               error_kw={"elinewidth": 0.7, "capsize": 1.8, "capthick": 0.7})
        ax.bar(x + w / 2, d[f"{reg}_Region"], w, yerr=d[f"{reg}_Region_sem"], color=C_REG, label="Whole region",
               error_kw={"elinewidth": 0.7, "capsize": 1.8, "capthick": 0.7})
        ax.set_xticks(x)
        ax.set_xticklabels(list(d.index), rotation=50, ha="right",
                           rotation_mode="anchor")
        ax.set_xlim(-0.6, len(d) - 0.4)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
        ax.set_title(title, loc="left")
        ax.set_ylabel(f"{label} (lower is better)")
        ax.grid(axis="y", color="#e3e3e3", lw=0.5); ax.set_axisbelow(True)
        ax.legend(loc="upper left", frameon=False)
    fig.savefig(os.path.join(args.output_dir, f"uib_vs_region_{metric}_bars.pdf"), bbox_inches="tight")
    plt.close(fig)
