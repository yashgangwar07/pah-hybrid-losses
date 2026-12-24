"""The same analysis for phonon densities of states: networks, kernel model and the rescaling law.

Runs named X_ are the networks on crystal descriptors, runs named G_ the graph networks of graph_network.py, and runs
named L_ repeat two of the losses at other learning rates (L_emd_1em2_s0: Wasserstein-1, rate 1e-2, seed 0).

usage: python phonon.py RUN_FOLDER      (reads phonon.npz beside this file, writes ../results/transport/phonon.json)"""
import glob
import json
import os
import sys
import numpy as np
from scipy.spatial.distance import cdist
import core
import kernel_model
from make_results import GEOMETRY, rescaling_by_epoch

WIDTH = 20.0


class Crystals:
    def __init__(self, path=os.path.join(core.HERE, "phonon.npz")):
        z = np.load(path)
        self.X, Y = z["X"].astype(float), z["Y"].astype(float)
        self.part = {k: z[k] for k in ("train", "valid", "test")}
        self.Xtr, self.Xva, self.Xte = (self.X[self.part[k]] for k in ("train", "valid", "test"))
        self.Ytr, self.Yva, self.Yte = (Y[self.part[k]] for k in ("train", "valid", "test"))
        self.N, self.mean = Y.shape[1], self.Ytr.mean(0)
        self.span, self.freq = self.N * WIDTH, z["frequency"]


def laplace_kernel(A, B, width):
    return np.exp(-cdist(A, B, "cityblock") / width)


def kernel(d, factors=(0.5, 1, 2, 4), ridges=10.0 ** np.arange(-4, 1.1, 0.5)):
    """Laplace kernel of the descriptors with its width chosen on the validation set."""
    base = np.median(cdist(d.Xtr[:300], d.Xtr[:300], "cityblock"))
    best = None
    for f in factors:
        m = kernel_model.KernelModel(laplace_kernel(d.Xtr, d.Xtr, f * base),
                                     {"val": laplace_kernel(d.Xva, d.Xtr, f * base), "test": laplace_kernel(d.Xte, d.Xtr, f * base)}, d.Ytr)
        for r in ridges:
            e = ((m.spectra(m.ridge_modes(r, 0.0, on="val")) - d.Yva) ** 2).sum(1).mean()
            if best is None or e < best[0]:
                best = (e, f, r, m)
    return best


def measures(P, d, basis, partners):
    l = core.line_skill(P, d.Yte, partners)
    return dict(w1=float(core.w1(P, d.Yte, WIDTH).mean()), jsd=float(core.jsd(P, d.Yte).mean()), mse=float(((core.normalize(P) - d.Yte) ** 2).sum(1).mean()),
                resolution=float(core.resolution(P, d.Yte, d.mean, basis, d.span, w=5)), **{k: float(v) for k, v in l.items()})


def main(folder):
    d = Crystals()
    basis, mu = core.cosine_basis(d.N), core.mode_rates(d.N)
    everyone = np.zeros(len(d.Yte), int)
    partners = core.stranger_pairs(everyone, np.arange(len(d.Yte)))
    err, factor, ridge, km = kernel(d)
    out = {"n": {k: int(len(v)) for k, v in d.part.items()}, "kernel_width_factor": factor, "kernel_ridge": ridge, "runs": {}, "curves": {}, "epochs": {}, "distance": {}}
    out["kernel"] = measures(km.spectra(km.ridge_modes(ridge, 0.0)), d, basis, partners)
    for f in sorted(glob.glob(os.path.join(folder, "[XGL]_*.pred"))):
        run = os.path.basename(f)[:-5]
        P = np.fromfile(f, np.float32).reshape(-1, d.N).astype(float)[len(d.Yva):]
        out["runs"][run] = measures(P, d, basis, partners)
        s = sorted((int(q.rsplit("snap", 1)[1]), q) for q in glob.glob(f[:-5] + ".snap*"))
        saved = [np.fromfile(q, np.float32).reshape(-1, d.N).astype(float) for _, q in s]
        out["curves"][run] = np.array([core.recovered_fraction(q, d.Yte, d.mean, basis) for q in saved]).tolist()
        out["epochs"][run], out["distance"][run] = [e for e, _ in s], [float(core.w1(q, d.Yte, WIDTH).mean()) for q in saved]
    pairs, points = {}, {}
    for kind in ("X", "G"):
        for t, m in (("cdfp2", "mse"), ("emd", "tv"), ("emd", "mse")):
            rows = []
            for s in range(3):
                a, c = f"{kind}_{t}_s{s}", f"{kind}_{m}_s{s}"
                if a not in out["curves"] or c not in out["curves"]:
                    continue
                r = rescaling_by_epoch(out["curves"][a], out["epochs"][a], out["curves"][c], out["epochs"][c], mu, GEOMETRY[t] - GEOMETRY[m], window=5)
                rows.append(r[:2])
                points[f"{kind}_{t}_from_{m}_s{s}"] = dict(epoch=r[2].tolist(), predicted=r[3][:, 1:].tolist(), found=r[4][:, 1:].tolist())
            pairs[f"{kind}_{t}_from_{m}"] = rows
    out["rescaling"], out["points"] = pairs, points
    out["descent"] = kernel_model.descent_race(km, d.Yte, WIDTH)
    json.dump(out, open(os.path.join(core.HERE, "..", "results", "transport", "phonon.json"), "w"))
    return out


if __name__ == "__main__":
    main(sys.argv[1])
