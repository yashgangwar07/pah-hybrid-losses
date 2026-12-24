"""Shared definitions for the transport-loss study: data, output modes, and every measure used in the paper."""
import os
import numpy as np
from scipy.signal import find_peaks

HERE = os.path.dirname(os.path.abspath(__file__))
SPLIT = os.path.join(HERE, "..", "data", "split.npz")
BIN_WIDTH = 11.81
BANDS = {"6.2": (1614.0, 70.0, 15.0), "7.7": (1299.0, 85.0, 25.0), "8.6": (1163.0, 40.0, 15.0),
         "11.2": (893.0, 35.0, 15.0), "12.7": (787.0, 70.0, 15.0)}


def charge_class(X):
    """Charge state as an integer 0 to 4; rows with no charge bit set form class 4."""
    c = X[:, 2048:]
    return np.where(c.sum(1) > 0, c.argmax(1), 4)


class Data:
    """One half of the spectrum: training, validation and test inputs and unit-sum targets.

    Hydrogen-free molecules have no intensity in the high half. They are left out of its test set and of its mean
    spectrum; rows holds the positions of the test spectra that remain."""

    def __init__(self, half="low", path=SPLIT):
        d = np.load(path, allow_pickle=True)
        self.half = half
        for part, name in (("train", "tr"), ("val", "va"), ("test", "te")):
            setattr(self, "X" + name, d["X_" + part])
            setattr(self, "Y" + name, d[f"Y_{part}_{half}"].astype(float))
            setattr(self, "C" + name, charge_class(d["X_" + part]))
        self.has_high = d["Y_test_high"].sum(1) > 0
        self.N = self.Ytr.shape[1]
        self.span = self.N * BIN_WIDTH
        self.freq = np.arange(self.N) * BIN_WIDTH
        self.mean = self.Ytr[self.Ytr.sum(1) > 0].mean(0)
        self.graph = np.unique(np.packbits(self.Xte[:, :2048].astype(np.uint8), axis=1), axis=0,
                               return_inverse=True)[1].ravel()
        self.rows = np.where(self.Yte.sum(1) > 0)[0]
        for name in ("Xte", "Yte", "Cte", "graph", "has_high"):
            setattr(self, name, getattr(self, name)[self.rows])


def normalize(P):
    P = np.clip(P, 0, None)
    return P / P.sum(1, keepdims=True)


def cosine_basis(N):
    """Orthonormal DCT-II basis, bins by modes."""
    k = np.arange(N)
    return np.sqrt(np.where(k == 0, 1.0, 2.0) / N)[None, :] * np.cos(np.pi * np.outer(k + 0.5, k) / N)


def mode_rates(N):
    """Rate mu_k at which a squared transport loss corrects output mode k, relative to a bin-by-bin loss."""
    k = np.arange(1, N)
    mu = np.empty(N)
    mu[1:] = 1.0 / (4.0 * np.sin(np.pi * k / (2 * N)) ** 2)
    mu[0] = mu[1]
    return mu


def recovered_fraction(P, Y, mean, basis, norm=True):
    """Regression of predicted on true mode amplitude, both measured from the training mean."""
    a = ((normalize(P) if norm else P) - mean) @ basis
    b = (Y - mean) @ basis
    return (a * b).sum(0) / (b * b).sum(0)


def coherence(P, Y, mean, basis):
    a = (normalize(P) - mean) @ basis
    b = (Y - mean) @ basis
    return (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0))


def smooth(v, w=9):
    """Running mean over w neighbouring modes; mode 0 is left out."""
    x = np.pad(v[1:], (w // 2, w // 2), mode="edge")
    return np.concatenate([[v[0]], np.convolve(x, np.ones(w) / w, "valid")])


def resolution(P, Y, mean, basis, span, level=0.5, w=9):
    """Half period, in the units of span, of the first mode whose smoothed coherence falls below level."""
    c = smooth(coherence(P, Y, mean, basis), w)
    below = np.where(c[1:] < level)[0]
    if not len(below):
        return np.nan
    k1 = below[0] + 1
    k0 = max(k1 - 1, 1)
    kc = k1 if c[k0] == c[k1] else k0 + (c[k0] - level) / (c[k0] - c[k1]) * (k1 - k0)
    return span / kc


def band_average(v, edges=(1, 4, 8, 16, 32, 64, 100, 166)):
    return np.array([v[a:b].mean() for a, b in zip(edges[:-1], edges[1:])])


def w1(P, Y, width=BIN_WIDTH):
    """Mean transport distance in the units of width."""
    return width * np.abs(np.cumsum(normalize(P) - Y, 1)).sum(1)


def cramer(P, Y):
    return (np.cumsum(normalize(P) - Y, 1) ** 2).sum(1)


def jsd(P, Y, eps=1e-8):
    y = np.clip(Y, eps, 1)
    p = np.clip(normalize(P), eps, 1)
    m = 0.5 * (y + p)
    return 0.5 * (y * np.log(y / (m + eps) + eps) + p * np.log(p / (m + eps) + eps)).sum(1)


def lines(S, prominence=0.1):
    """Positions of all lines: local maxima whose prominence is at least the given share of the spectrum's maximum."""
    out = []
    for y in S:
        z = np.pad(np.maximum(y, 0) / y.max(), 1)
        out.append(find_peaks(z, prominence=prominence)[0] - 1)
    return out


def match(t, q, tol):
    """Greedy one-to-one matching of true and predicted positions within tol bins; number of matches."""
    if not len(t) or not len(q):
        return 0
    D = np.abs(np.subtract.outer(t, q))
    used_t, used_q, n = np.zeros(len(t), bool), np.zeros(len(q), bool), 0
    for a, b in np.dstack(np.unravel_index(np.argsort(D, axis=None, kind="stable"), D.shape))[0]:
        if D[a, b] > tol:
            break
        if not used_t[a] and not used_q[b]:
            used_t[a] = used_q[b] = True
            n += 1
    return n


def line_counts(P, Y, tol=1, prominence=0.1, prominence_pred=None):
    """Per spectrum: matched lines, true lines, predicted lines."""
    T = lines(Y, prominence)
    Q = lines(normalize(P), prominence if prominence_pred is None else prominence_pred)
    return np.array([(match(t, q, tol), len(t), len(q)) for t, q in zip(T, Q)], float)


def stranger_pairs(classes, graph, repeats=20, seed=0):
    """For each spectrum, repeats random partners from the same charge state but with a different fingerprint."""
    rng = np.random.default_rng(seed)
    out = np.empty((repeats, len(classes)), int)
    for i in range(len(classes)):
        pool = np.where((classes == classes[i]) & (graph != graph[i]))[0]
        out[:, i] = rng.choice(pool, repeats) if len(pool) else i
    return out


def line_skill(P, Y, partners, tol=1, prominence=0.1):
    """Recall, precision, F1, the F1 reached against the lines of other molecules, and the skill beyond it."""
    T, Q = lines(Y, prominence), lines(normalize(P), prominence)
    own = np.array([(match(t, q, tol), len(t), len(q)) for t, q in zip(T, Q)], float)
    other = np.array([[(match(T[j], Q[i], tol), len(T[j]), len(Q[i])) for i, j in enumerate(row)] for row in partners], float)
    r, p, f = f1_from_counts(own)
    chance = f1_from_counts(other)[2]
    return dict(recall=r, precision=p, f1=f, f1_chance=chance, skill=(f - chance) / (1 - chance), lines=own[:, 2].mean())


def f1_from_counts(c):
    c = np.asarray(c).reshape(-1, 3).sum(0)
    r, p = c[0] / c[1], c[0] / max(c[2], 1)
    return r, p, 2 * r * p / max(r + p, 1e-12)


def band_recall(P, data, ratio=0.1):
    """Recall and conditional F1 in the five interstellar band windows, with the detection rule of the loss benchmark."""
    P = normalize(P)
    ref = data.Yte.max(1)
    Y = data.Yte / (1.0 + data.has_high)[:, None]
    out = {}
    for b, (c, h, tol) in BANDS.items():
        w = np.where((data.freq >= c - h) & (data.freq <= c + h))[0]
        hit = nt = 0
        f = []
        for n in range(len(Y)):
            pr = max(ratio * ref[n], 1e-6)
            t = data.freq[w][find_peaks(Y[n, w], prominence=pr)[0]]
            q = data.freq[w][find_peaks(P[n, w] / 2.0, prominence=pr)[0]]
            nt += len(t) > 0
            hit += len(t) > 0 and len(q) > 0
            if len(t) == 0 and len(q) == 0:
                continue
            if len(t) == 0 or len(q) == 0:
                f.append(0.0)
                continue
            m, used = 0, set()
            for x in t:
                d = np.abs(q - x)
                for i in np.argsort(d):
                    if i not in used and d[i] <= tol:
                        m += 1
                        used.add(i)
                        break
            f.append(2.0 * m / (len(q) + len(t)))
        out[b] = (hit / nt, float(np.mean(f)))
    return out


def identification_rank(P, Y, metric="tv"):
    """Rank of each molecule's own prediction when its true spectrum is searched against all predictions; ties count half."""
    P = normalize(P).astype(np.float32)
    Y = Y.astype(np.float32)
    if metric == "cos":
        D = -(Y / np.linalg.norm(Y, axis=1, keepdims=True)) @ (P / np.linalg.norm(P, axis=1, keepdims=True)).T
    elif metric == "tv":
        D = np.stack([np.abs(P - y).sum(1) for y in Y])
    else:
        A, B = np.cumsum(P, 1), np.cumsum(Y, 1)
        D = np.stack([np.abs(A - f).sum(1) for f in B])
    d = np.diag(D)[:, None]
    return (D < d - 1e-7).sum(1) + 0.5 * ((np.abs(D - d) <= 1e-7).sum(1) - 1)
