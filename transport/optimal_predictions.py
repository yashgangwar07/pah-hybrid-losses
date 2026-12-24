"""The prediction that each loss asks for, estimated from similar training molecules without training a network."""
import numpy as np


def neighbours(S, same, k, beta):
    """Indices and weights exp(beta * similarity) of the k most similar training items of the same class."""
    s = np.where(same, S, -1.0)
    idx = np.argpartition(-s, k, axis=1)[:, :k]
    v = np.take_along_axis(s, idx, 1)
    a = np.exp(beta * (v - v.max(1, keepdims=True))) * (v >= 0)
    return idx, a / a.sum(1, keepdims=True)


def mean_prediction(Y, idx, a):
    """Optimum of the mean squared error, the Kullback-Leibler divergence and the squared transport loss."""
    return np.einsum("nk,nkj->nj", a, Y[idx])


def _weighted_quantile(Z, a, level):
    o = np.argsort(Z, axis=1)
    z = np.take_along_axis(Z, o, 1)
    w = np.take_along_axis(np.broadcast_to(a[:, :, None], Z.shape), o, 1)
    i = np.minimum((np.cumsum(w, 1) >= level - 1e-12).argmax(1), Z.shape[1] - 1)
    return np.take_along_axis(z, i[:, None, :], 1)[:, 0, :]


def transport_median(Y, idx, a, chunk=250):
    """Optimum of the Wasserstein-1 distance: the median, bin by bin, of the cumulative spectra."""
    F = np.cumsum(Y, 1)
    M = np.concatenate([_weighted_quantile(F[idx[i:i + chunk]], a[i:i + chunk], 0.5) for i in range(0, len(idx), chunk)])
    return np.diff(M, axis=1, prepend=0)


def total_variation_quantile(Y, idx, a, steps=25):
    """Optimum of the summed absolute error under unit sum: one common quantile level in every bin."""
    Z = Y[idx]
    o = np.argsort(Z, axis=1)
    z = np.take_along_axis(Z, o, 1)
    c = np.cumsum(np.take_along_axis(np.broadcast_to(a[:, :, None], Z.shape), o, 1), 1)

    def at(t):
        i = np.minimum((c >= t[:, None, None] - 1e-12).argmax(1), Z.shape[1] - 1)
        return np.take_along_axis(z, i[:, None, :], 1)[:, 0, :]

    lo, hi = np.zeros(len(Z)), np.ones(len(Z))
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        low = at(mid).sum(1) < 1
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    A, B = at(lo), at(hi)
    f = np.clip((1 - A.sum(1)) / np.maximum(B.sum(1) - A.sum(1), 1e-12), 0, 1)[:, None]
    return A + f * (B - A), 0.5 * (lo + hi)
