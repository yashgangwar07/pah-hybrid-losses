"""Does a predicted library bias the ionized share of a PAH population that is inferred from a band ratio?

The test molecules stand for a population. Its true ratio of two bands is computed for a known ionized share of the light in
the low-frequency half, and the share is then read off with the mean band strengths of the predicted library.

usage: python charge_ratio.py
"""
import json
import os
import numpy as np
import core

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "transport")
CATION, NEUTRAL = 1, 2
SHARES = (0.3, 0.5, 0.7)
RATIOS = (("6.2", "11.2"), ("7.7", "11.2"))


def strengths(S, window, group, w):
    x = S[:, window].sum(1) * w
    return x[group].sum() / w[group].sum()


def inferred_share(target, library, num, den, charge, w, share):
    neutral, cation = charge == NEUTRAL, charge == CATION
    n0, n1, d0, d1 = (strengths(target, b, g, w) for b in (num, den) for g in (neutral, cation))
    ratio = (share * n1 + (1 - share) * n0) / (share * d1 + (1 - share) * d0)
    a0, a1, b0, b1 = (strengths(library, b, g, w) for b in (num, den) for g in (neutral, cation))
    return (ratio * b0 - a0) / ((a1 - a0) - ratio * (b1 - b0))


def main(draws=1000):
    data = core.Data("low")
    window = {b: np.abs(data.freq - c) <= h for b, (c, h, _) in core.BANDS.items()}
    P = np.load(f"{RES}/pah_low_predictions.npz")
    R = np.load(f"{RES}/pah_low_reference_predictions.npz")
    lib = {k: P[f"M_{k}_s0"] for k in ("emd", "cdfp2", "w2", "tv", "mse", "kl", "jsd")}
    lib.update(opt_w1=R["opt_w1"], opt_mean=R["opt_mean"])
    lib = {k: core.normalize(np.asarray(v, float)) for k, v in lib.items()}
    rng, groups = np.random.default_rng(0), data.graph.max() + 1
    boot = [rng.multinomial(groups, np.ones(groups) / groups)[data.graph].astype(float) for _ in range(draws)]
    one, out = np.ones(len(data.Yte)), {}
    for num, den in RATIOS:
        for k, S in lib.items():
            f = lambda w, s: inferred_share(data.Yte, S, window[num], window[den], data.Cte, w, s)
            low, high = np.quantile([f(w, 0.5) for w in boot], [0.025, 0.975])
            out[f"{num}/{den} {k}"] = dict(shares=[float(f(one, s)) for s in SHARES], interval=[float(low), float(high)])
            print(f"{num}/{den} {k:9s}", " ".join("%.2f" % f(one, s) for s in SHARES), "[%.2f, %.2f]" % (low, high))
    counts = {n: int((data.Cte == c).sum()) for n, c in (("neutral", NEUTRAL), ("cation", CATION))}
    json.dump(dict(true_shares=SHARES, counts=counts, inferred=out), open(f"{RES}/charge_ratio.json", "w"), indent=1)


if __name__ == "__main__":
    main()
