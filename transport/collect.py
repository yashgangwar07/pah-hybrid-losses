"""Turn the raw files written by the trainer into the compact result files that every table and figure is made from.

Measures and learning curves are kept for every network, test predictions for one network of each kind (KEEP).

usage: python collect.py RUN_FOLDER OUT_FOLDER"""
import glob
import json
import os
import sys
import numpy as np
import core


KEEP = [f"M_{l}_s0" for l in ("tv", "mse", "kl", "jsd", "sob05", "emd", "cdfp2", "w2")] + ["H_emd_s0", "B_k30_s0", "T_k30_s0", "S2_tv_emd_s0"]


def snapshots(folder, run):
    files = glob.glob(os.path.join(folder, run + ".snap*"))
    return sorted((int(f.rsplit("snap", 1)[1]), f) for f in files)


def measures(P, data, basis, partners):
    """Every scalar measure of the paper for one set of test predictions, with per-spectrum values where a mean is taken."""
    Y = data.Yte
    line = core.line_skill(P, Y, partners)
    out = dict(w1=core.w1(P, Y).mean(), cramer=core.cramer(P, Y).mean(), jsd=core.jsd(P, Y).mean(),
               tv=np.abs(core.normalize(P) - Y).sum(1).mean(), mse=((core.normalize(P) - Y) ** 2).sum(1).mean(),
               recall=line["recall"], precision=line["precision"], f1=line["f1"], f1_chance=line["f1_chance"],
               skill=line["skill"], lines_per_spectrum=line["lines"],
               resolution=core.resolution(P, Y, data.mean, basis, data.span),
               fine=core.recovered_fraction(P, Y, data.mean, basis)[64:].mean())
    for m in ("tv", "cos", "w1"):
        rank = core.identification_rank(P, Y, m)
        out["top1_" + m], out["top10_" + m] = float((rank < 1).mean()), float((rank < 10).mean())
    if data.half == "low":
        for b, (rec, cf1) in core.band_recall(P, data).items():
            out["band_recall_" + b], out["band_f1_" + b] = rec, cf1
    return {k: float(v) for k, v in out.items()}


def collect(folder, runs, data):
    """Measures, best-epoch predictions and the recovered fraction of every output mode at every saved epoch."""
    basis = core.cosine_basis(data.N)
    partners = core.stranger_pairs(data.Cte, data.graph)
    table, pred, curves, epochs, detail = {}, {}, {}, {}, {}
    nva = len(data.Yva)
    for run in runs:
        f = os.path.join(folder, run + ".pred")
        if not os.path.exists(f):
            continue
        P = np.fromfile(f, np.float32).reshape(-1, data.N).astype(float)[nva:][data.rows]
        table[run] = measures(P, data, basis, partners)
        meta = dict(l.split() for l in open(os.path.join(folder, run + ".meta")))
        table[run].update(best_epoch=int(meta["best_epoch"]), last_epoch=int(meta["last_epoch"]))
        if run in KEEP or data.half == "high":
            pred[run] = core.normalize(P).astype(np.float16)
        s = snapshots(folder, run)
        epochs[run] = np.array([e for e, _ in s])
        saved = [np.fromfile(q, np.float32).reshape(-1, data.N).astype(float)[data.rows] for _, q in s]
        curves[run] = np.array([core.recovered_fraction(P, data.Yte, data.mean, basis) for P in saved])
        detail[run] = np.array([core.resolution(P, data.Yte, data.mean, basis, data.span) for P in saved])
    return table, pred, curves, epochs, detail


if __name__ == "__main__":
    folder, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    names = sorted(os.path.basename(f)[:-5] for f in glob.glob(os.path.join(folder, "*.pred")))
    for half, keep in (("low", ("M_", "H_", "B_", "T_", "S_", "S2_", "P_")), ("high", ("U_",))):
        data = core.Data(half)
        runs = [n for n in names if n.startswith(keep)]
        table, pred, curves, epochs, detail = collect(folder, runs, data)
        json.dump(table, open(os.path.join(out, f"pah_{half}_measures.json"), "w"), indent=1)
        np.savez_compressed(os.path.join(out, f"pah_{half}_predictions.npz"), **pred)
        np.savez_compressed(os.path.join(out, f"pah_{half}_curves.npz"), **{"G_" + k: v for k, v in curves.items()},
                            **{"E_" + k: v for k, v in epochs.items()}, **{"R_" + k: v for k, v in detail.items()})
        print(half, len(table), "runs")
