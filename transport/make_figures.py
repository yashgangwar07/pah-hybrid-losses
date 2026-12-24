"""Draw the figures of the paper from ../results/transport. usage: python make_figures.py OUT_FOLDER"""
import json
import os
import sys
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import core
from make_results import GEOMETRY, RES, SEEDS, TIMES, load, predict_by_rescaling

BIN, TRANSPORT, OPTIMUM, MIXED = "#0072B2", "#D55E00", "#333333", "#00785A"
DARK_TRANSPORT, FIELD = "#A84900", "#7B3294"
WIDE, NARROW = 7.05, 3.45
LABEL = {"tv": "TV", "mse": "MSE", "kl": "KL", "jsd": "JSD", "emd": "$W_1$", "cdfp2": "$C$", "sob05": "half way", "w2": "$W_2$"}


def style():
    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "mathtext.fontset": "dejavusans", "axes.labelsize": 9,
        "axes.titlesize": 9, "font.size": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "xtick.major.size": 3, "ytick.major.size": 3, "legend.frameon": False, "savefig.dpi": 400, "pdf.fonttype": 42, "ps.fonttype": 42})


def letter(ax, s, x, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


class ClockCurves:
    """The kernel learning curves stored by make_results.py."""

    def __init__(self):
        z = np.load(f"{RES}/clock_curves.npz")
        self.curves = {float(k[1:]): z[k] for k in z.files}

    def read(self, G, s):
        import kernel_model
        return kernel_model.fit_time(G, TIMES, self.curves[s])


def log_groups(n=166, parts=19):
    e = np.unique(np.round(np.geomspace(1, n, parts)).astype(int))
    c = np.array([np.sqrt(a * (b - 1)) if b - 1 > a else a for a, b in zip(e[:-1], e[1:])])
    return c, lambda g: np.array([g[a:b].mean() for a, b in zip(e[:-1], e[1:])])


def per_seed(num, stem, key):
    return num["table"][stem][key]


def figure_benchmark(bench, path):
    losses, bands = bench["losses"], ("6.2", "7.7", "8.6", "11.2", "12.7")
    family = lambda n: TRANSPORT if n.startswith("EMD") or n in ("JSD_EMD", "Sinkhorn_EMD") else BIN
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(WIDE, 2.75), gridspec_kw=dict(width_ratios=[1, 1.25, 1]))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.9, bottom=0.175, wspace=0.36)
    for n, d in losses.items():
        plain = n in ("EMD", "JSD")
        a.plot(d["region_w1"], d["mean_f1"], "s" if family(n) == TRANSPORT else "o", color=family(n), mfc=family(n) if plain else "white",
               ms=6.5 if plain else 5, mew=1.2, zorder=4 if plain else 3)
    for n, text, dx, dy, ha in (("EMD", "$W_1$ (EMD)", 1.3, 0.0, "left"), ("JSD", "JSD", 0.8, 0.012, "left"), ("Cosine_Smoothness", "cosine", 0, -0.035, "center"),
                                ("EMD_SAM", "$W_1$ + SAM", 1.0, 0.008, "left")):
        d = losses[n]
        a.text(d["region_w1"] + dx, d["mean_f1"] + dy, text, fontsize=8, ha=ha, va="center", color=DARK_TRANSPORT if family(n) == TRANSPORT else BIN)
    a.plot([], [], "s", color=TRANSPORT, mfc="white", ms=5, mew=1.2, label="transport-based")
    a.plot([], [], "o", color=BIN, mfc="white", ms=5, mew=1.2, label="bin by bin")
    a.legend(loc="lower right", fontsize=7.5, handletextpad=0.1, borderpad=0.1)
    a.set(xlabel="Transport distance (cm$^{-1}$)", ylabel="Band detection $F_1$", xlim=(42.5, 63), ylim=(0.06, 0.5), title="Two rankings")
    for i, x in enumerate(bands):
        for key, off in (("presence", -0.2), ("placement", 0.2)):
            for j, (n, d) in enumerate(losses.items()):
                b.plot(i + off + 0.013 * (j - 6), d[key][x], "s" if family(n) == TRANSPORT else "o", color=family(n), ms=3.6, mew=0.9,
                       mfc=family(n) if key == "presence" else "white")
    for key, face in (("presence", "0.35"), ("placement", "white")):
        b.plot([], [], "o", color="0.35", mfc=face, ms=4, label=key)
    b.legend(loc="lower left", fontsize=7.5, ncol=2, handletextpad=0.1, columnspacing=0.8, bbox_to_anchor=(-0.02, 1.0), borderpad=0.1)
    b.set_xticks(range(5))
    b.set_xticklabels(bands)
    b.set(xlabel="Band (\u03bcm)", ylabel="Presence $D$, placement $Q$", ylim=(-0.02, 1.02))
    marks = {"SAM": ("^", "-"), "Cosine": ("D", "--"), "PeakPreservation": ("v", ":")}
    for primary, color in (("EMD", TRANSPORT), ("JSD", BIN)):
        for term, (m, ls) in marks.items():
            v = [h for h in bench["hybrids"] if h["primary"] == primary and h["term"] == term and h["half"] == "low"]
            c.plot([h["alpha"] for h in v], [100 * h["change"] for h in v], m + ls, color=color, ms=4.5, lw=1.1)
    for term, (m, ls) in marks.items():
        c.plot([], [], m + ls, color="0.35", ms=4.5, lw=1.1, label={"SAM": "spectral angle", "Cosine": "cosine", "PeakPreservation": "soft peak"}[term])
    c.axhline(0, color="0.6", lw=0.8)
    c.text(0.71, 6.3, "added to JSD", color=BIN, fontsize=8, ha="right", va="center")
    c.text(0.29, -10.3, "added to $W_1$", color=DARK_TRANSPORT, fontsize=8, ha="left", va="center")
    c.legend(loc="lower left", fontsize=7.5, borderpad=0.1, handlelength=2.2, labelspacing=0.25)
    c.set(xlabel="Weight of the added term $\\alpha$", ylabel="Change in JSD (%)", xlim=(0.27, 0.73), ylim=(-17.5, 8), title="Auxiliary terms")
    c.set_xticks([0.3, 0.5, 0.7])
    for ax, s, x in zip((a, b, c), "abc", (-0.2, -0.16, -0.2)):
        letter(ax, s, x, 1.03)
    fig.savefig(path)
    return fig


def figure_main(num, data, pred, path):
    ex = num["example"]
    fig = plt.figure(figsize=(WIDE, 3.45))
    gs = fig.add_gridspec(4, 2, width_ratios=[1.55, 1], hspace=0.12, wspace=0.28, left=0.07, right=0.985, top=0.945, bottom=0.135)
    y = data.Yte[ex]
    tracks = [("Computed spectrum (target)", y, "black"), ("Transport optimum, no network", pred["opt_w1"][ex], OPTIMUM),
              ("Network trained on transport ($W_1$)", pred["M_emd_s0"][ex], TRANSPORT), ("Network trained bin by bin (TV)", pred["M_tv_s0"][ex], BIN)]
    true, x, axes = core.lines(data.Yte[ex:ex + 1])[0], data.freq, []
    for r, (name, s, c) in enumerate(tracks):
        ax = fig.add_subplot(gs[r, 0], sharex=axes[0] if axes else None)
        axes.append(ax)
        for t in true:
            ax.axvspan(x[t] - 1.5 * core.BIN_WIDTH, x[t] + 1.5 * core.BIN_WIDTH, color="0.91", lw=0, zorder=0)
        s = core.normalize(s[None])[0]
        ax.fill_between(x, 0, s / y.max(), step="mid", color=c, alpha=0.25, lw=0)
        ax.step(x, s / y.max(), where="mid", color=c, lw=1)
        ax.set_ylim(0, 1.42)
        ax.set_yticks([0, 1])
        ax.set_xlim(380, 1760)
        ax.text(0.012, 0.95, name, transform=ax.transAxes, va="top", ha="left", fontsize=8, color=DARK_TRANSPORT if c == TRANSPORT else c)
        ax.tick_params(labelbottom=r == 3)
    axes[-1].set_xlabel("Frequency (cm$^{-1}$)")
    fig.text(0.012, 0.54, "Intensity (target maximum = 1)", rotation=90, va="center", fontsize=9)
    g = gs[:, 1].subgridspec(2, 1, hspace=0.14)
    a = fig.add_subplot(g[0])
    b = fig.add_subplot(g[1], sharex=a)
    for ax in (a, b):
        ax.axvspan(-0.5, 1.5, color=BIN, alpha=0.07, lw=0)
        ax.axvspan(1.5, 3.5, color=TRANSPORT, alpha=0.07, lw=0)
        ax.set_xlim(-0.5, 3.5)
    optimum = {"tv": "opt_tv", "mse": "opt_mean", "emd": "opt_w1", "cdfp2": "opt_mean"}
    for i, l in enumerate(("tv", "mse", "emd", "cdfp2")):
        c, m = BIN if i < 2 else TRANSPORT, "o" if l in ("tv", "emd") else "s"
        s, r = per_seed(num, "M_" + l, "skill"), per_seed(num, "M_" + l, "resolution")
        dx = np.linspace(-0.09, 0.09, len(s)) if len(s) > 1 else np.zeros(1)
        a.plot([i - 0.22], per_seed(num, optimum[l], "skill"), marker="D", mfc="white", mec=OPTIMUM, ms=5.5, ls="none", mew=1.1)
        a.plot(i + 0.2 + dx, s, marker=m, color=c, ms=4, ls="none")
        b.plot(i + dx, r, marker=m, color=c, ms=4, ls="none")
    a.set_ylabel("Line skill")
    a.set_ylim(0, 0.44)
    a.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    a.tick_params(labelbottom=False)
    b.set_ylabel("Finest detail\nresolved (cm$^{-1}$)")
    b.set_ylim(71, 22)
    b.set_yticks([30, 40, 50, 60, 70])
    b.set_xticks(range(4))
    b.set_xticklabels(["TV\nmedian", "MSE\nmean", "$W_1$\nmedian", "$C$\nmean"])
    a.text(0.5, 0.432, "bin by bin", ha="center", va="top", fontsize=8, color=BIN)
    a.text(2.5, 0.432, "transport", ha="center", va="top", fontsize=8, color=DARK_TRANSPORT)
    a.plot([], [], marker="D", mfc="white", mec=OPTIMUM, ls="none", ms=5.5, mew=1.1, label="optimum, no network")
    a.plot([], [], marker="o", color="0.35", ls="none", ms=4, label="trained network")
    a.legend(loc="lower left", fontsize=7, handletextpad=0.2, borderaxespad=0.2)
    letter(axes[0], "a", -0.08)
    letter(a, "b", -0.22)
    letter(b, "c", -0.22, 0.98)
    fig.savefig(path)
    return fig


def figure_theory(data, path):
    fig = plt.figure(figsize=(WIDE, 2.75))
    g = fig.add_gridspec(2, 2, width_ratios=[1, 1.12], height_ratios=[1, 1.35], wspace=0.25, hspace=0.12, left=0.072, right=0.985, top=0.86, bottom=0.165)
    a = fig.add_subplot(g[0, 0])
    b = fig.add_subplot(g[1, 0], sharex=a)
    c = fig.add_subplot(g[:, 1])
    x = np.arange(-14, 15)
    y = (x == 0).astype(float)
    p = np.exp(-x ** 2 / (2 * 2.5 ** 2))
    p /= p.sum()
    e = p - y
    a.step(x, y, where="mid", color="black", lw=1.2)
    a.step(x, p, where="mid", color=TRANSPORT, lw=1.2)
    a.fill_between(x, 0, p, step="mid", color=TRANSPORT, alpha=0.25, lw=0)
    a.set_ylabel("Intensity")
    a.set_yticks([0, 0.5, 1])
    a.set_ylim(0, 1.12)
    a.text(1.2, 0.9, "line in the target", fontsize=8, va="center")
    a.text(14.3, 0.32, "smeared prediction", fontsize=8, va="center", ha="right", color=DARK_TRANSPORT)
    a.tick_params(labelbottom=False)
    b.bar(x, e, width=0.8, color=np.where(e > 0, "#56B4E9", "#4D4D4D"), lw=0)
    b.plot(x + 0.5, np.cumsum(e), color=FIELD, lw=1.6)
    b.axhline(0, color="black", lw=0.6)
    b.set_ylim(-1.0, 0.72)
    b.set_yticks([-1, -0.5, 0, 0.5])
    b.set_xlim(-14.5, 14.5)
    b.set_xlabel("Position (bins)")
    b.set_ylabel("Error, field")
    b.text(-13.9, 0.45, "field $F$,\nzero outside", fontsize=8, color=FIELD, va="center")
    b.text(1.0, -0.74, "error $e$ (a charge)", fontsize=8, va="center", color="#4D4D4D")
    k, mu = np.arange(1, data.N), core.mode_rates(data.N)[1:]
    c.loglog(k, mu, color=TRANSPORT, lw=1.8)
    c.loglog(k, np.ones(len(k)), color=BIN, lw=1.8)
    c.loglog(k, mu + 30, color="#009E73", lw=1.8, ls=(0, (4, 1.5)))
    c.set_xlabel("Output wave number $k$")
    c.set_ylabel("Learning rate of mode $k$")
    c.set_ylim(0.12, 6000)
    c.set_xlim(1, data.N)
    c.text(2.3, 1000, "transport, $1/k^2$", fontsize=8, color=DARK_TRANSPORT, va="bottom")
    c.text(1.25, 1.3, "bin by bin", fontsize=8, color=BIN, va="bottom")
    c.text(160, 52, "transport + 30 $\\times$ bin by bin", fontsize=8, color=MIXED, va="bottom", ha="right")
    f = lambda q: data.span / np.maximum(q, 1e-9)
    t = c.secondary_xaxis("top", functions=(f, f))
    t.set_xlabel("Half period (cm$^{-1}$)", labelpad=4)
    t.set_xticks([1000, 300, 100, 30])
    t.set_xticklabels(["1000", "300", "100", "30"])
    t.minorticks_off()
    c.set_xticks([1, 3, 10, 30, 100])
    c.set_xticklabels(["1", "3", "10", "30", "100"])
    c.minorticks_off()
    c.set_yticks([1, 10, 100, 1000])
    c.set_yticklabels(["1", "10", "100", "1000"])
    letter(a, "a", -0.16)
    letter(b, "b", -0.16, 0.9)
    letter(c, "c", -0.13)
    fig.savefig(path)
    return fig


def figure_order(num, tracks, curves, epochs, clock, path):
    fig, axs = plt.subplots(1, 3, figsize=(WIDE, 2.75), gridspec_kw=dict(wspace=0.36, width_ratios=[1, 1, 1.12]))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.87, bottom=0.17)
    centre, group = log_groups()
    shade = plt.get_cmap("viridis_r")
    for ax, l, title, chosen in ((axs[0], "mse", "Bin by bin (MSE)", (16, 23, 45, 250)), (axs[1], "emd", "Transport ($W_1$)", (16, 32, 91, 250))):
        run = f"M_{l}_s0"
        for e, c in zip(chosen, shade(np.linspace(0.18, 0.95, len(chosen)))):
            g = curves[run][list(epochs[run]).index(e)]
            t = clock.read(g, GEOMETRY[l])[0]
            ax.plot(centre, group(clock.curves[GEOMETRY[l]][int(np.argmin(np.abs(TIMES - t)))]), color=c, lw=1.3)
            ax.plot(centre, group(g), "o", color=c, ms=3.6, mew=0, label=str(e))
        ax.set_xscale("log")
        ax.set_xticks([1, 3, 10, 30, 100])
        ax.set_xticklabels(["1", "3", "10", "30", "100"])
        ax.minorticks_off()
        ax.set_ylim(-0.05, 1.02)
        ax.set_xlim(0.9, 180)
        ax.set_title(title)
        ax.set_xlabel("Output wave number $k$")
        ax.legend(title="epoch", fontsize=7, title_fontsize=7, loc="upper right", handletextpad=0.1, labelspacing=0.25, borderaxespad=0.1)
    axs[0].set_ylabel("Recovered fraction $G_k$")
    ax = axs[2]
    for l, c, m in (("tv", BIN, "o"), ("mse", BIN, "s"), ("emd", TRANSPORT, "o"), ("cdfp2", TRANSPORT, "s")):
        e, r = tracks[f"M_{l}"]
        ok = np.isfinite(r) & (r < 900)
        ax.loglog(e[ok], r[ok], marker=m, color=c, ms=3.6, lw=1.1, mfc=c if m == "o" else "white", label=LABEL[l])
    for l, m in (("emd", "o"), ("cdfp2", "s")):
        e, r = tracks[f"H_{l}"]
        ok = np.isfinite(r) & (r < 900)
        ax.loglog(5 * e[ok], r[ok], marker=m, color="#8C3A00", ms=3.6, lw=1, ls=":", mfc="#8C3A00" if m == "o" else "white")
    ax.axvline(250, color="0.6", lw=0.8, ls="--", zorder=0)
    ax.set_xlabel("Epochs at the standard rate")
    ax.set_ylabel("Finest detail resolved (cm$^{-1}$)")
    ax.set_yticks([30, 50, 100, 200, 400])
    ax.set_yticklabels(["30", "50", "100", "200", "400"])
    ax.set_xticks([20, 50, 100, 250, 1250])
    ax.set_xticklabels(["20", "50", "100", "250", "1250"])
    ax.minorticks_off()
    ax.legend(fontsize=7, loc="upper right")
    ax.set_title("Resolution against training")
    for a, s in zip(axs, "abc"):
        letter(a, s, -0.19, 1.03)
    fig.savefig(path)
    return fig


def figure_rescaling(curves, epochs, clock, mu, path, seed=0, first=16):
    fig, axs = plt.subplots(1, 3, figsize=(WIDE, 2.6), sharey=True, gridspec_kw=dict(wspace=0.16))
    fig.subplots_adjust(left=0.07, right=0.895, top=0.88, bottom=0.18)
    shade, norm = plt.get_cmap("viridis_r"), LogNorm(14, 260)

    def points(t, m):
        a, b = f"M_{t}_s{seed}", f"M_{m}_s{seed}"
        keep = epochs[a] >= first
        P, B = predict_by_rescaling(clock, curves[b], GEOMETRY[m], curves[a][keep], GEOMETRY[t], mu)
        same = np.array([core.smooth(curves[b][int(np.argmin(np.abs(epochs[b] - e)))]) for e in epochs[a][keep]])
        return epochs[a][keep], P[:, 1:], same[:, 1:], B[:, 1:]

    e, P, same, B = points("cdfp2", "mse")
    e2, P2, _, B2 = points("emd", "tv")
    for ax, ee, X, Y, title, xl in ((axs[0], e, same, B, "$C$, same epoch", "$G_k$ in the MSE network"),
                                    (axs[1], e, P, B, "$C$, clocks rescaled", "Predicted from MSE network"),
                                    (axs[2], e2, P2, B2, "$W_1$, clocks rescaled", "Predicted from TV network")):
        for q in range(len(ee)):
            ax.plot(X[q], Y[q], "o", ms=1.7, mew=0, color=shade(norm(ee[q])), alpha=0.75)
        ax.plot([0, 1], [0, 1], color="black", lw=0.8)
        ax.text(0.05, 0.94, f"rms {np.sqrt(((Y - X) ** 2).mean()):.3f}", transform=ax.transAxes, va="top", fontsize=8)
        ax.set_title(title)
        ax.set_xlabel(xl)
        ax.set_xlim(-0.04, 1)
        ax.set_ylim(-0.04, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    axs[0].set_ylabel("$G_k$ in the transport network")
    bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm, shade), cax=fig.add_axes([0.912, 0.18, 0.014, 0.7]))
    bar.set_ticks([16, 32, 64, 128, 250])
    bar.set_ticklabels(["16", "32", "64", "128", "250"])
    bar.ax.minorticks_off()
    bar.set_label("Epoch of the transport network")
    letter(axs[0], "a", -0.2, 1.03)
    letter(axs[1], "b", -0.09, 1.03)
    letter(axs[2], "c", -0.09, 1.03)
    fig.savefig(path)
    return fig


def figure_remedy(num, path):
    fig, axs = plt.subplots(1, 3, figsize=(WIDE, 2.9), gridspec_kw=dict(wspace=0.42, width_ratios=[1, 1, 1.6]))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.91, bottom=0.18)
    T, green = num["table"], "#009E73"
    where = lambda k: -1.0 if k == 0 else (2.8 if k == np.inf else np.log10(k))
    kappas = [k for k in (0.3, 1, 3, 10, 30, 100) if f"B_k{k:g}" in T]
    points = [(0, "M_cdfp2", TRANSPORT)] + [(k, f"B_k{k:g}", green) for k in kappas] + [(np.inf, "M_mse", BIN)]
    a, b, c = axs
    for k, stem, colour in points:
        runs = [f"{stem}_s{s}" for s in SEEDS if f"{stem}_s{s}" in num["fine"]]
        f, w = [num["fine"][r] for r in runs], T[stem]["w1"]
        dx = np.linspace(-0.05, 0.05, len(f)) if len(f) > 1 else np.zeros(1)
        a.plot(where(k) + dx, f, "o", color=colour, ms=4)
        b.plot(where(k) + dx, w, "o", color=colour, ms=4)
    sweep = np.array(num["kernel_sweep"])[1:]
    keep = (sweep[:, 0] >= 0.1) & (sweep[:, 0] <= 1000)
    a.plot(np.log10(sweep[keep, 0]), sweep[keep, 1], color="black", lw=1.1, zorder=0)
    a.text(0.04, 0.97, "line: kernel model,\nnot refitted", transform=a.transAxes, fontsize=7.5, ha="left", va="top")
    a.set_ylabel("Recovered fraction, $k\\geq64$")
    a.set_ylim(0, 0.25)
    b.set_ylabel("Transport distance $W_1$ (cm$^{-1}$)")
    for ax in (a, b):
        ax.set_xticks([-1, 0, 1, 2, 2.8])
        ax.set_xticklabels(["0", "1", "10", "100", "MSE\nonly"])
        ax.set_xlabel("Weight $\\kappa$ of the MSE term")
        ax.set_xlim(-1.3, 3.1)
    at = lambda stem: (np.mean(T[stem]["w1"]), np.mean(T[stem]["skill"]))
    for stems, mark, ends in (([p[1] for p in points], "s", (TRANSPORT, BIN)), (["M_emd"] + [f"T_k{k}" for k in (3, 10, 30) if f"T_k{k}" in T] + ["M_tv"], "o", (TRANSPORT, BIN))):
        xy = np.array([at(q) for q in stems])
        c.plot(*xy.T, color=green, lw=0.9, zorder=1)
        for q, (x, y) in enumerate(xy):
            c.plot(x, y, mark, color=ends[0] if q == 0 else ends[1] if q == len(xy) - 1 else green, ms=4.5, zorder=2)
    named = [("M_tv", "TV", BIN, None, (5, 2)), ("M_mse", "MSE", BIN, None, (6, -3)), ("M_kl", "KL, JSD", BIN, "^", (-1, -12)), ("M_jsd", "", BIN, "v", (1, -12)),
             ("M_emd", "$W_1$", TRANSPORT, None, (-14, -4)), ("M_cdfp2", "$C$", TRANSPORT, None, (6, -5)), ("M_w2", "$W_2$", TRANSPORT, "^", (6, -3)),
             ("T_k30", "+30 TV", green, None, (2, -11)), ("B_k30", "+30 MSE", green, None, (2, -14)), ("S2_tv_emd", "TV first,\nthen $W_1$", green, "D", (-7, -4)),
             ("opt_w1", "$W_1$ optimum", OPTIMUM, "D", (-2, -13)), ("opt_mean", "mean of neighbors", OPTIMUM, "D", (5, 4)), ("kernel_mse", "kernel (MSE)", OPTIMUM, "P", (4, 5))]
    for stem, name, colour, mark, off in named:
        if stem not in T:
            continue
        x, y = at(stem)
        no_net = colour == OPTIMUM
        if mark:
            c.plot(x, y, mark, color=colour, mfc="white" if no_net else colour, ms=5.5 if no_net else 4.5, mew=1.1, zorder=3)
        c.annotate(name, (x, y), xytext=off, textcoords="offset points", fontsize=7.5, color={TRANSPORT: DARK_TRANSPORT, green: MIXED}.get(colour, colour),
                   ha="right" if off[0] < -6 and stem == "S2_tv_emd" else "left", va="center" if stem == "S2_tv_emd" else "bottom" if off[1] > 0 else "baseline")
    c.set_xlabel("Transport distance $W_1$ (cm$^{-1}$)")
    c.set_ylabel("Line skill")
    c.set_xlim(37.5, 61.5)
    c.set_ylim(0.03, 0.38)
    letter(a, "a", -0.27)
    letter(b, "b", -0.27)
    letter(c, "c", -0.15)
    fig.savefig(path)
    return fig


def figure_race(num, ph, path):
    """Transport distance against the length of training: kernel model for two losses, and networks at two learning rates."""
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(NARROW, 4.7))
    fig.subplots_adjust(left=0.16, right=0.975, top=0.955, bottom=0.1, hspace=0.42)
    for rows, dash in ((num["descent"], "-"), (ph["descent"], (0, (4, 1.5)))):
        n, by_bin, transport = np.array(rows).T
        ax.plot(n, by_bin, color=BIN, ls=dash, lw=1.5)
        ax.plot(n, transport, color=TRANSPORT, ls=dash, lw=1.5)
        ax.fill_between(n, by_bin, transport, where=transport > by_bin, color="0.92", lw=0, zorder=0)
    ax.set_xlabel("Gradient-descent steps")
    ax.set_xlim(1, 1e5)
    ax.set_ylim(19, 150)
    ax.set_title("Kernel model")
    ax.text(2.2e4, 57, "infrared", fontsize=8, ha="center")
    ax.text(2.2e4, 26, "phonons", fontsize=8, ha="center", va="bottom")
    ax.text(1.6, 128, "trained on transport ($C$)", fontsize=8, color=DARK_TRANSPORT, ha="left", va="bottom")
    ax.text(1.25, 26, "trained bin by\nbin (MSE)", fontsize=8, color=BIN, ha="left", va="center")
    for loss, colour in (("kl", BIN), ("emd", TRANSPORT)):
        for rate, dash in (("1em2", "-"), ("1em4", (0, (4, 1.5)))):
            runs = [f"L_{loss}_{rate}_s{s}" for s in SEEDS] if rate == "1em2" or loss == "kl" else [f"X_emd_s{s}" for s in SEEDS]
            runs = [r for r in runs if r in ph["distance"]]
            D = np.array([ph["distance"][r] for r in runs])
            e = np.array(ph["epochs"][runs[0]])
            bx.plot(e, D.mean(0), color=colour, ls=dash, lw=1.4)
            if len(runs) > 1:
                bx.fill_between(e, D.min(0), D.max(0), color=colour, alpha=0.18, lw=0)
    bx.set_xlabel("Epoch")
    bx.set_xlim(1, 512)
    bx.set_ylim(18, 210)
    bx.set_title("Networks, phonon data")
    bx.plot([], [], color=BIN, lw=1.5, label="trained on KL")
    bx.plot([], [], color=TRANSPORT, lw=1.5, label="trained on $W_1$")
    bx.plot([], [], color="0.3", lw=1.2, label="learning rate $10^{-2}$")
    bx.plot([], [], color="0.3", lw=1.2, ls=(0, (4, 1.5)), label="learning rate $10^{-4}$")
    bx.legend(fontsize=7, loc="upper right", borderaxespad=0.1)
    for q, s in ((ax, "a"), (bx, "b")):
        q.set_xscale("log")
        q.set_yscale("log")
        q.set_ylabel("Distance $W_1$ (cm$^{-1}$)")
        q.set_yticks([20, 30, 50, 100] if q is ax else [20, 30, 50, 100, 200])
        q.set_yticklabels(["20", "30", "50", "100"] if q is ax else ["20", "30", "50", "100", "200"])
        q.minorticks_off()
        letter(q, s, -0.17, 1.03)
    ax.set_xticks([1, 10, 100, 1000, 10000, 100000])
    ax.set_xticklabels(["1", "10", "100", "10³", "10⁴", "10⁵"])
    bx.set_xticks([1, 3, 10, 30, 100, 300])
    bx.set_xticklabels(["1", "3", "10", "30", "100", "300"])
    fig.savefig(path)
    return fig


def figure_phonon(ph, path):
    fig, axs = plt.subplots(1, 3, figsize=(WIDE, 2.75), gridspec_kw=dict(wspace=0.36))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.88, bottom=0.175)
    a, b, c = axs
    N = len(next(iter(ph["curves"].values()))[0])
    centre, group = log_groups(N, 13)
    losses = (("tv", BIN, "o"), ("mse", BIN, "s"), ("emd", TRANSPORT, "o"), ("cdfp2", TRANSPORT, "s"))
    for ax, kind, title in ((a, "X", "Perceptrons on descriptors"), (b, "G", "Graph networks")):
        for l, colour, m in losses:
            G = np.array([group(np.array(ph["curves"][f"{kind}_{l}_s{s}"][-1])) for s in SEEDS if f"{kind}_{l}_s{s}" in ph["curves"]])
            if not len(G):
                continue
            ax.plot(centre, G.mean(0), marker=m, color=colour, ms=4, lw=1.2, mfc=colour if m == "o" else "white", label=LABEL[l])
            for s in SEEDS:
                r = ph["runs"].get(f"{kind}_{l}_s{s}")
                if r:
                    c.plot(r["recall"], r["precision"], m, color=colour, ms=5, mew=1.1, mfc=colour if kind == "X" else "white")
        ax.set_xscale("log")
        ax.set_xticks([1, 3, 10, 30])
        ax.set_xticklabels(["1", "3", "10", "30"])
        ax.minorticks_off()
        ax.set_ylim(-0.05, 1.03)
        ax.set_title(title)
        ax.set_xlabel("Output wave number $k$")
    a.set_ylabel("Recovered fraction $G_k$")
    a.legend(fontsize=7.5, loc="lower left")
    for m, face, name in (("o", "0.35", "perceptron"), ("o", "white", "graph network")):
        c.plot([], [], m, color="0.35", mfc=face, ms=5, mew=1.1, label=name)
    c.legend(fontsize=7.5, loc="best", handletextpad=0.2)
    c.set_title("Peaks")
    c.set_xlabel("Recall")
    c.set_ylabel("Precision")
    for ax, s, x in zip(axs, "abc", (-0.17, -0.17, -0.2)):
        letter(ax, s, x, 1.03)
    fig.savefig(path)
    return fig


def main(out):
    os.makedirs(out, exist_ok=True)
    style()
    data = core.Data("low")
    num = json.load(open(f"{RES}/numbers.json"))
    table, pred, curves, epochs = load("low")
    clock, mu, basis = ClockCurves(), core.mode_rates(data.N), core.cosine_basis(data.N)
    figure_benchmark(json.load(open(f"{RES}/benchmark.json")), f"{out}/fig1.pdf")
    figure_theory(data, f"{out}/fig2.pdf")
    figure_main(num, data, pred, f"{out}/fig3.pdf")
    tracks = {k: (np.array(v["epoch"]), np.array(v["resolution"])) for k, v in num["tracks"].items()}
    figure_order(num, tracks, curves, epochs, clock, f"{out}/fig4.pdf")
    figure_rescaling(curves, epochs, clock, mu, f"{out}/fig5.pdf")
    figure_remedy(num, f"{out}/fig6.pdf")
    ph = json.load(open(f"{RES}/phonon.json"))
    figure_phonon(ph, f"{out}/fig7.pdf")
    figure_race(num, ph, f"{out}/fig8.pdf")
    plt.close("all")


if __name__ == "__main__":
    main(sys.argv[1])
