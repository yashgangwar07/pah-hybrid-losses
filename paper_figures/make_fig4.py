import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar, minimize

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "legend.fontsize": 7.5,
    "axes.edgecolor": "#444444", "xtick.color": "#444444", "ytick.color": "#444444",
    "axes.labelcolor": "#222222",
})
C_EMD, C_JSD, C_COS = "#0072B2", "#D55E00", "#009E73"
M, THR = 0.15, 0.25

def js(p, q):
    p = np.clip(p, 1e-12, 1); q = np.clip(q, 1e-12, 1); m = (p + q) / 2
    return 0.5 * (np.sum(p * np.log(p / m)) + np.sum(q * np.log(q / m)))

def cos_x(pi):
    n1 = np.hypot(1 - M, M)
    v = pi * np.array([1 - M, M]) / n1 + (1 - pi) * np.array([1.0, 0.0])
    return v[1] / v.sum()

def jsd_x(pi):
    y1, y0 = np.array([1 - M, M]), np.array([1.0, 0.0])
    f = lambda x: pi * js(y1, np.array([1 - x, x])) + (1 - pi) * js(y0, np.array([1 - x, x]))
    return minimize_scalar(f, bounds=(0, 1.5 * M), method="bounded", options={"xatol": 1e-11}).x

pis = np.linspace(0, 1, 801)
cos_r = np.array([cos_x(p) for p in pis]) / M
jsd_r = np.array([jsd_x(p) for p in pis]) / M
jsd_r[0], jsd_r[-1] = 0.0, 1.0

def first_cross(r):
    i = np.argmax(r >= THR)
    return pis[i - 1] + (THR - r[i - 1]) * (pis[i] - pis[i - 1]) / (r[i] - r[i - 1])

pc_cos, pc_jsd = first_cross(cos_r), first_cross(jsd_r)

fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"wspace": 0.28})

a.plot([0, 0.5, 0.5, 1], [0, 0, 1, 1], color=C_EMD, lw=1.6, label=r"EMD (W$_1$)")
a.plot(pis, jsd_r, color=C_JSD, lw=1.5, ls=(0, (5, 2.2)), label="JSD")
a.plot(pis, cos_r, color=C_COS, lw=2.0, ls="-.", label="Cosine")
a.axhline(THR, color="#888888", lw=0.9, ls=":")
a.text(0.975, THR - 0.03, r"detection threshold $0.25\,m$", ha="right", va="top", fontsize=7.2, color="#555555")
for x, c in [(pc_cos, C_COS), (pc_jsd, C_JSD), (0.5, C_EMD)]:
    a.plot(x, THR, "o", ms=4.2, color=c, mec="white", mew=0.8, zorder=5)
a.text(0.53, 0.93, r"EMD: step at $\pi=1/2$", fontsize=7.2)
a.annotate(r"Cosine: mass $\approx\pi m$", xy=(0.3, 0.405), xytext=(0.03, 0.56), fontsize=7.2,
           arrowprops=dict(arrowstyle="-", color="#777777", lw=0.9))
a.annotate("JSD: hedged,\nsub-proportional", xy=(0.80, float(np.interp(0.80, pis, jsd_r))), xytext=(0.69, 0.31), fontsize=7.2,
           arrowprops=dict(arrowstyle="-", color="#777777", lw=0.9))
a.set_xlim(0, 1); a.set_ylim(-0.03, 1.08)
a.set_xlabel(r"posterior probability $\pi$ that the weak band is present")
a.set_ylabel(r"optimal predicted band mass  $x^{*}/m$")
a.set_title("(a) Uncertain presence", loc="left", fontsize=8.5)
a.grid(axis="y", color="#e6e6e6", lw=0.8); a.set_axisbelow(True)
a.legend(loc="upper left", frameon=False, fontsize=7.5, handlelength=2.2)

q = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
g = lambda x: (1 + x) * np.log(1 + x) - x * np.log(np.clip(x, 1e-300, None))
res = minimize(lambda z: -np.sum(q * g(np.exp(z) / np.exp(z).sum())), np.zeros(5), method="BFGS",
               options={"gtol": 1e-12})
p_jsd = np.exp(res.x) / np.exp(res.x).sum()
p_emd = np.array([0, 0, 1.0, 0, 0])
x = np.arange(5); w = 0.26
b.bar(x - w, p_emd, w * 0.95, color=C_EMD, label=r"EMD (W$_1$)")
b.bar(x, p_jsd, w * 0.95, color=C_JSD, label="JSD")
b.bar(x + w, q, w * 0.95, color=C_COS, label="Cosine")
for xi, qi in zip(x, q):
    b.plot([xi - 1.6 * w, xi + 0.4 * w], [qi, qi], color="black", lw=2.0, solid_capstyle="butt")
import matplotlib.lines as mlines, matplotlib.patches as mpatches
handles = [mlines.Line2D([], [], color="black", lw=2.0), mpatches.Patch(color=C_EMD), mpatches.Patch(color=C_JSD), mpatches.Patch(color=C_COS)]
b.legend(handles, [r"target $q$", r"EMD (W$_1$)", "JSD", "Cosine"], loc="upper right", frameon=False, fontsize=7.5)
b.text(-0.5, 0.84, "EMD commits all mass\nto the median bin", fontsize=7.2)
b.annotate(r"Cosine reproduces $q$", xy=(3 + w, 0.21), xytext=(2.55, 0.52), fontsize=7.2,
           arrowprops=dict(arrowstyle="-", color="#777777", lw=0.9))
b.tick_params(axis="x", which="both", top=False); b.set_xticks(x); b.set_xticklabels([r"$-2$", r"$-1$", "0", r"$+1$", r"$+2$"])
b.set_xlim(-0.6, 4.6); b.set_ylim(0, 1.06)
b.set_xlabel("bin offset from most probable position")
b.set_ylabel("optimal predicted mass")
b.set_title("(b) Uncertain position", loc="left", fontsize=8.5)
b.grid(axis="y", color="#e6e6e6", lw=0.8); b.set_axisbelow(True)

ap = argparse.ArgumentParser(description="Fig. 4: optimal predictions of the minimal model under EMD, JSD and cosine losses.")
ap.add_argument("--output-dir", default="results/figures")
args = ap.parse_args()
os.makedirs(args.output_dir, exist_ok=True)
fig.savefig(os.path.join(args.output_dir, "failure_mode_model.pdf"), bbox_inches="tight")
print(f"threshold crossings: cosine pi = {pc_cos:.3f}, JSD pi = {pc_jsd:.3f}; JSD optimum over five bins = {np.round(p_jsd, 3)}")
