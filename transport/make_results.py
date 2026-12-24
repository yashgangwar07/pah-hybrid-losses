"""Compute every number and table of the paper from the stored predictions and learning curves.

usage: python make_results.py            (about ten minutes, most of it one eigendecomposition)
Results go to ../results/transport/numbers.json."""
import json
import os
import numpy as np
import core
import kernel_model
import optimal_predictions as op

RES = os.path.join(core.HERE, "..", "results", "transport")
SPAN = 166 * core.BIN_WIDTH
TIMES = 10.0 ** np.arange(-5, 2.01, 0.05)
GEOMETRY = {"tv": 0.0, "mse": 0.0, "kl": 0.0, "jsd": 0.0, "sob05": 0.5, "emd": 1.0, "cdfp2": 1.0, "w2": 1.0}
SEEDS = (0, 1, 2)


def load(half="low"):
    m = json.load(open(f"{RES}/pah_{half}_measures.json"))
    p = dict(np.load(f"{RES}/pah_{half}_predictions.npz"))
    if half == "low" and os.path.exists(f"{RES}/pah_low_reference_predictions.npz"):
        p.update(np.load(f"{RES}/pah_low_reference_predictions.npz"))
    c = np.load(f"{RES}/pah_{half}_curves.npz")
    return m, {k: v.astype(float) for k, v in p.items()}, {k[2:]: c[k] for k in c.files if k[0] == "G"}, {k[2:]: c[k] for k in c.files if k[0] == "E"}


def kernel(data, cache=None):
    if cache and os.path.exists(cache):
        z = np.load(cache)
        return kernel_model.KernelModel.from_eig(z["w"], z["V"], {"test": z["Ks"], "val": z["Kv"]}, data.Ytr), z["V"].astype(np.float32)
    from scipy.linalg import eigh
    w, V = eigh(kernel_model.charge_kernel(data.Xtr, data.Xtr).astype(float), overwrite_a=True)
    V = V.astype(np.float32)
    cross = {"test": kernel_model.charge_kernel(data.Xte, data.Xtr) @ V, "val": kernel_model.charge_kernel(data.Xva, data.Xtr) @ V}
    if cache:
        np.savez(cache, w=w, V=V, Ks=cross["test"], Kv=cross["val"])
    return kernel_model.KernelModel.from_eig(w, V, cross, data.Ytr), V


def neighbour_sets(data):
    S = kernel_model.tanimoto(data.Xte, data.Xtr)
    same = data.Cte[:, None] == data.Ctr[None, :]
    return S, same


class Clock:
    """Kernel learning curves for each geometry, used to read off the training time of a network."""

    def __init__(self, km, Y):
        self.curves = {s: kernel_model.recovered_curves(km, Y, TIMES, s) for s in (0.0, 0.5, 1.0)}

    def read(self, G, s):
        return kernel_model.fit_time(G, TIMES, self.curves[s])


def predict_by_rescaling(clock, Gm, sm, Gt, st, mu):
    """Recovered fraction expected in network t from the learning curve of network m, each mode at its rescaled time."""
    Tm = np.array([clock.read(g, sm)[0] for g in Gm])
    A = np.array([core.smooth(g) for g in Gm])
    u, first = np.unique(np.log(Tm), return_index=True)
    out = []
    for g in Gt:
        t = np.log(mu ** (st - sm) * clock.read(g, st)[0])
        out.append(np.array([np.interp(t[k], u, A[first, k]) for k in range(len(mu))]))
    return np.array(out), np.array([core.smooth(g) for g in Gt])


def rescaling_error(clock, curves, epochs, target, source, mu, first_epoch=16):
    """rms over modes and epochs: after rescaling, at the last epoch, and at equal epochs without rescaling."""
    lt, ls = target.split("_")[1], source.split("_")[1]
    keep = epochs[target] >= first_epoch
    P, B = predict_by_rescaling(clock, curves[source], GEOMETRY[ls], curves[target][keep], GEOMETRY[lt], mu)
    same = np.array([core.smooth(curves[source][int(np.argmin(np.abs(epochs[source] - e)))]) for e in epochs[target][keep]])
    d, u = (B - P)[:, 1:], (B - same)[:, 1:]
    return np.sqrt((d ** 2).mean()), np.sqrt((d[-1] ** 2).mean()), np.sqrt((u ** 2).mean())


def rescaling_by_epoch(Gt, Et, Gs, Es, mu, ds, first_epoch=16, window=9, factors=10.0 ** np.arange(-4, 3.5, 0.02)):
    """The same test without a kernel: training time is taken as proportional to the epoch in both networks.

    For every epoch of the target network one factor is fitted; mode k of the source network is then read at the epoch
    factor * mu_k ** ds. Returns the rms deviation, the rms deviation at equal epochs, the epochs, and predicted and found values."""
    A, B = np.array([core.smooth(np.asarray(g), window) for g in Gs]), np.array([core.smooth(np.asarray(g), window) for g in Gt])
    Et, Es = np.asarray(Et), np.asarray(Es, float)
    keep = Et >= first_epoch
    L, X = np.log(Es), np.log(mu ** ds)[None, :] + np.log(factors)[:, None]
    P = np.array([np.where(X[:, k] >= L[0], np.interp(X[:, k], L, A[:, k]), A[0, k] * np.exp(X[:, k] - L[0])) for k in range(len(mu))]).T
    Q = np.array([P[int((((P - b)[:, 1:]) ** 2).mean(1).argmin())] for b in B[keep]])
    same = np.array([A[int(np.argmin(np.abs(Es - e)))] for e in Et[keep]])
    rms = lambda d: float(np.sqrt((d[:, 1:] ** 2).mean()))
    return rms(B[keep] - Q), rms(B[keep] - same), Et[keep], Q, B[keep]


def seeds(table, stem):
    """Values of every measure over the available networks of one kind."""
    runs = [f"{stem}_s{s}" for s in SEEDS if f"{stem}_s{s}" in table]
    return {k: np.array([table[r][k] for r in runs]) for k in table[runs[0]]}, runs


def identified(v):
    """Share found among the ten closest, for the best of the three search metrics."""
    return np.max([v["top10_tv"], v["top10_cos"], v["top10_w1"]], axis=0)


def non_network_predictions(data, km, S, same):
    """Loss-optimal predictions from neighbours and kernel ridge regressions with the ridge chosen on validation."""
    idx, a = op.neighbours(S, same, 20, 10)
    out = {"opt_w1": op.transport_median(data.Ytr, idx, a), "opt_mean": op.mean_prediction(data.Ytr, idx, a)}
    out["opt_tv"], level = op.total_variation_quantile(data.Ytr, idx, a)
    grid = 10.0 ** np.arange(-3, 3.01, 0.25)
    err = {0.0: lambda d: (d ** 2).sum(1).mean(), 1.0: lambda d: (np.cumsum(d, 1) ** 2).sum(1).mean()}
    for s, name in ((0.0, "kernel_mse"), (1.0, "kernel_c")):
        best = min(grid, key=lambda l: err[s](km.spectra(km.ridge_modes(l, s, on="val")) - data.Yva))
        out[name] = km.spectra(km.ridge_modes(best, s))
        out[name + "_ridge"] = best
    return out, float(np.median(level))


def typical_example(data, optimum, transport, local, charge=2, fewest=10, most=13):
    """The neutral test molecule with 10 to 13 lines whose three F1 values lie closest to the medians of the test set."""
    F, n = [], None
    for P in (optimum, transport, local):
        c = core.line_counts(P, data.Yte)
        n = c[:, 1]
        F.append(2 * c[:, 0] / np.maximum(c[:, 1] + c[:, 2], 1))
    away = np.abs(F[0] - F[1] - np.median(F[0] - F[1])) + sum(np.abs(f - np.median(f)) for f in F)
    away[(n < fewest) | (n > most) | (data.Cte != charge)] = np.inf
    return int(np.argmin(away))


def half_time(km, Y, k, s=1.0):
    """Training time at which the kernel has recovered half of what it will ever recover of mode k."""
    t = 10.0 ** np.arange(-5, 3.6, 0.05)
    g = kernel_model.recovered_curves(km, Y, t, s)
    g = np.array([core.smooth(x) for x in g])[:, k]
    y = g / g.max()
    i = int(np.argmax(y >= 0.5))
    return float(np.exp(np.interp(0.5, [y[i - 1], y[i]], [np.log(t[i - 1]), np.log(t[i])])))


def bootstrap_skill(P1, P2, data, partners, draws=1000, seed=0):
    """Difference in line skill between two predictors: mean and 95 per cent interval over distinct fingerprints."""
    T = core.lines(data.Yte)
    G = data.graph.max() + 1
    W = np.random.default_rng(seed).multinomial(G, np.ones(G) / G, size=draws)
    s = []
    for P in (P1, P2):
        Q = core.lines(core.normalize(P))
        own = np.array([(core.match(t, q, 1), len(t), len(q)) for t, q in zip(T, Q)], float)
        oth = np.mean([[(core.match(T[j], Q[i], 1), len(T[j]), len(Q[i])) for i, j in enumerate(row)] for row in partners], 0)
        f = []
        for c in (own, oth):
            a = W @ np.stack([np.bincount(data.graph, weights=c[:, j], minlength=G) for j in range(3)], 1)
            f.append(2 * a[:, 0] / (a[:, 1] + a[:, 2]))
        s.append((f[0] - f[1]) / (1 - f[1]))
    d = s[0] - s[1]
    return float(d.mean()), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))



def definitions_of_a_line(predictions, data, partners):
    """Line skill under other thresholds and matching tolerances: rows of prominence, tolerance and one skill per predictor."""
    rows = []
    for prominence, tol in ((0.1, 1), (0.05, 1), (0.2, 1), (0.3, 1), (0.1, 0), (0.1, 2)):
        rows.append(dict(prominence=prominence, tolerance=tol,
                         **{k: float(core.line_skill(P, data.Yte, partners, tol, prominence)["skill"]) for k, P in predictions.items()}))
    return rows


def main(cache=None):
    data = core.Data("low")
    table, pred, curves, epochs = load("low")
    basis, mu = core.cosine_basis(data.N), core.mode_rates(data.N)
    partners = core.stranger_pairs(data.Cte, data.graph)
    km, V = kernel(data, cache)
    clock = Clock(km, data.Yte)
    S, same = neighbour_sets(data)
    extra, tv_level = non_network_predictions(data, km, S, same)
    from collect import measures
    for name in ("opt_w1", "opt_mean", "opt_tv", "kernel_mse", "kernel_c"):
        table[name] = measures(extra[name], data, basis, partners)

    np.savez_compressed(f"{RES}/pah_low_reference_predictions.npz", **{k: core.normalize(v).astype(np.float16) for k, v in extra.items() if np.ndim(v) == 2})
    np.savez_compressed(f"{RES}/clock_curves.npz", **{f"s{s:g}": v for s, v in clock.curves.items()})
    out = {"tv_level": tv_level, "example": typical_example(data, extra["opt_w1"], pred["M_emd_s0"], pred["M_tv_s0"]), "kernel_mse_ridge": extra["kernel_mse_ridge"], "kernel_c_ridge": extra["kernel_c_ridge"], "table": {}}
    stems = sorted({r.rsplit("_s", 1)[0] for r in table if "_s" in r})
    for stem in stems:
        v, runs = seeds(table, stem)
        out["table"][stem] = {"n": len(runs), "identified": [float(x) for x in identified(v)],
                              **{k: [float(x) for x in v[k]] for k in v}}
    for name in ("opt_w1", "opt_mean", "opt_tv", "kernel_mse", "kernel_c"):
        v = {k: np.array([x]) for k, x in table[name].items()}
        out["table"][name] = {"n": 1, "identified": [float(x) for x in identified(v)], **{k: [float(x) for x in v[k]] for k in v}}

    saved = np.load(f"{RES}/pah_low_curves.npz")
    out["tracks"] = {}
    for stem in stems:
        if stem[0] in "MH":
            runs = [f"{stem}_s{s}" for s in SEEDS if f"{stem}_s{s}" in curves]
            out["tracks"][stem] = {"epoch": epochs[runs[0]].tolist(), "resolution": np.mean([saved["R_" + r] for r in runs], 0).tolist()}

    fits = {}
    for run, G in curves.items():
        s = GEOMETRY.get(run.split("_")[1])
        if s is not None and run[0] in "MH":
            fits[run] = [(int(e),) + clock.read(g, s) for e, g in zip(epochs[run], G)]
    out["clock"] = fits

    pairs = {}
    for t, m in (("cdfp2", "mse"), ("emd", "tv"), ("emd", "mse"), ("sob05", "mse"), ("cdfp2", "sob05")):
        e = [rescaling_error(clock, curves, epochs, f"M_{t}_s{s}", f"M_{m}_s{s}", mu) for s in SEEDS
             if f"M_{t}_s{s}" in curves and f"M_{m}_s{s}" in curves]
        pairs[f"{t}_from_{m}"] = np.array(e).tolist()
    out["rescaling"] = pairs
    out["rescaling_by_epoch"] = {f"{t}_from_{m}": [rescaling_by_epoch(curves[f"M_{t}_s{s}"], epochs[f"M_{t}_s{s}"], curves[f"M_{m}_s{s}"], epochs[f"M_{m}_s{s}"], mu,
                                                                      GEOMETRY[t] - GEOMETRY[m])[:2] for s in SEEDS if f"M_{t}_s{s}" in curves and f"M_{m}_s{s}" in curves]
                                 for t, m in (("cdfp2", "mse"), ("emd", "tv"), ("emd", "mse"), ("sob05", "mse"))}
    out["descent"] = kernel_model.descent_race(km, data.Yte, core.BIN_WIDTH)

    out["step_limit"] = 2 * 7250 / (km.w.max() * mu[1])
    out["step_limit_bin"] = 2 * 7250 / km.w.max()
    out["condition_number"] = mu[1] / mu[-1]
    out["half_time"] = {k: half_time(km, data.Yte, k) for k in (20, 40, 60, 80, 100, 120)}

    rows = []
    for q, beta in ((20, 10), (30, 5), (60, 5), (60, 0), (120, 5), (120, 0)):
        idx, a = op.neighbours(S, same, q, beta)
        for kind, P in (("median", op.transport_median(data.Ytr, idx, a)), ("mean", op.mean_prediction(data.Ytr, idx, a))):
            l = core.line_skill(P, data.Yte, partners)
            rows.append(dict(q=q, beta=beta, n_eff=float(1 / (a ** 2).sum(1).mean()), kind=kind, w1=float(core.w1(P, data.Yte).mean()),
                             resolution=float(core.resolution(P, data.Yte, data.mean, basis, data.span)), recall=float(l["recall"]), skill=float(l["skill"])))
    out["neighbours"] = rows

    t_end = np.mean([f[-1][1] for r, f in fits.items() if r.startswith("M_cdfp2")])
    sweep = []
    for kappa in [0.0] + [float(x) for x in 10 ** np.arange(-1, 3.01, 0.125)]:
        P = km.spectra(km.flow_modes(t_end, 1.0, kappa))
        sweep.append((kappa, float(core.recovered_fraction(P, data.Yte, data.mean, basis)[64:].mean()), float(core.w1(P, data.Yte).mean()),
                      float(core.line_skill(P, data.Yte, partners[:5])["skill"])))
    out["kernel_sweep"], out["kernel_sweep_time"] = sweep, float(t_end)
    out["fine"] = {r: table[r]["fine"] for r in table if "_s" in r}

    diff = {}
    for name, (a, b) in {"optimum_minus_w1_network": (extra["opt_w1"], pred["M_emd_s0"]), "tv_minus_w1": (pred["M_tv_s0"], pred["M_emd_s0"]),
                         "mse_minus_c": (pred["M_mse_s0"], pred["M_cdfp2_s0"]), "c_minus_w1": (pred["M_cdfp2_s0"], pred["M_emd_s0"])}.items():
        diff[name] = bootstrap_skill(a, b, data, partners[:5])
    out["skill_differences"] = diff
    out["definitions"] = definitions_of_a_line({"opt_w1": extra["opt_w1"], "opt_mean": extra["opt_mean"], **{k: pred[f"M_{k}_s0"] for k in ("tv", "mse", "emd", "cdfp2")}},
                                               data, partners[:5])
    json.dump(out, open(f"{RES}/numbers.json", "w"), indent=1)
    return out, dict(data=data, table=table, pred=pred, curves=curves, epochs=epochs, km=km, clock=clock, extra=extra, basis=basis, mu=mu)


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else None)
