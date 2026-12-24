"""Kernel regression with the Wasserstein-1 loss, solved to its global optimum for a list of ridge penalties.

usage: python kernel_w1.py [kernel_cache.npz]      (about one minute per penalty, each started from the previous one)
Writes ../results/transport/kernel_w1.json."""
import json
import sys
import numpy as np
import core
import kernel_model
from make_results import RES, kernel

RIDGES = (1e5, 3e4, 1e4, 3e3, 1e3, 3e2, 1e2, 3e1)


def summarize(solutions, data):
    """Validation and test distance, resolution and line recovery for predictions {ridge: (validation, test)}."""
    basis, partners, rows = core.cosine_basis(data.N), core.stranger_pairs(data.Cte, data.graph), []
    for lam in sorted(solutions, reverse=True):
        val, test = solutions[lam]
        l = core.line_skill(test, data.Yte, partners)
        rows.append(dict(ridge=float(lam), w1_val=float(core.w1(val, data.Yva).mean()), w1=float(core.w1(test, data.Yte).mean()),
                         resolution=float(core.resolution(test, data.Yte, data.mean, basis, data.span)), recall=float(l["recall"]),
                         precision=float(l["precision"]), skill=float(l["skill"])))
    return rows


def write(solutions, data):
    json.dump(summarize(solutions, data), open(f"{RES}/kernel_w1.json", "w"), indent=1)


if __name__ == "__main__":
    data = core.Data("low")
    km, V = kernel(data, sys.argv[1] if len(sys.argv) > 1 else None)
    start, found = None, {}
    for lam in RIDGES:
        out, start = kernel_model.l1_transport_ridge(km, V, data.Ytr, lam, 100, start)
        found[lam] = (out["val"], out["test"])
        print(lam, core.w1(out["val"], data.Yva).mean(), flush=True)
    write(found, data)
