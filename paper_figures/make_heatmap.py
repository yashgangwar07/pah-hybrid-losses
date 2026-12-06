import argparse
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ap = argparse.ArgumentParser(description="Fig. 3: conditional F1 for every loss and band, with the random baseline.")
ap.add_argument("--results-dir", default="results/paper")
ap.add_argument("--output-dir", default="results/figures")
args = ap.parse_args()
os.makedirs(args.output_dir, exist_ok=True)
real = pd.read_csv(os.path.join(args.results_dir, "real_conditional_F1.csv"), dtype={"Band": str})
rand = pd.read_csv(os.path.join(args.results_dir, "random_conditional_F1.csv"), dtype={"Band": str})
bands = ["3.3", "6.2", "7.7", "8.6", "11.2", "12.7"]
order = ["JSD", "JSD_Smoothness", "JSD_PeakPreservation", "JSD_Cosine", "JSD_SAM", "Cosine_Smoothness",
         "EMD_SAM", "EMD_Cosine", "Sinkhorn_EMD", "EMD", "JSD_EMD", "EMD_PeakPreservation", "EMD_Smoothness"]
M = real.pivot(index="Loss", columns="Band", values="mean_F1").loc[order, bands]
M.loc["Random baseline"] = rand.groupby("Band").mean_F1.mean()[bands]

plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 8})
fig, ax = plt.subplots(figsize=(7.0, 3.9))
sns.heatmap(M, annot=True, fmt=".3f", cmap="viridis", vmin=0, vmax=1, linewidths=0.8, linecolor="white",
            cbar_kws={"label": "Conditional F1"}, annot_kws={"fontsize": 7.5}, ax=ax)
ax.set_xlabel("UIB band (µm)")
ax.set_ylabel("")
ax.tick_params(axis="y", rotation=0)
ax.axhline(5, color="white", lw=2.2)
ax.axhline(13, color="white", lw=2.2)
fig.savefig(os.path.join(args.output_dir, "combined_conditional_heatmap.pdf"), bbox_inches="tight")
