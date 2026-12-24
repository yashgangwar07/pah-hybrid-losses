"""Kernel regression with a transport or bin-by-bin loss, solved exactly in the eigenbasis of the training kernel."""
import numpy as np
from scipy.linalg import eigh
import core


def tanimoto(A, B):
    A, B = A[:, :2048].astype(np.float32), B[:, :2048].astype(np.float32)
    I = A @ B.T
    return I / (A.sum(1)[:, None] + B.sum(1)[None, :] - I)


def charge_kernel(XA, XB):
    """Tanimoto similarity of the fingerprints, halved between different charge states."""
    same = core.charge_class(XA)[:, None] == core.charge_class(XB)[None, :]
    return tanimoto(XA, XB) * (0.5 + 0.5 * same)


def gaussian_kernel(ZA, ZB, width):
    d = (ZA ** 2).sum(1)[:, None] + (ZB ** 2).sum(1)[None, :] - 2 * ZA @ ZB.T
    return np.exp(-np.maximum(d, 0) / (2 * width ** 2))


class KernelModel:
    """Predictions for any training time or ridge, any rate exponent s and any bin-by-bin admixture kappa.

    The loss is the sum over output modes k of (mu_k ** s + kappa) times the squared error of mode k:
    s = 0 is the mean squared error, s = 1 the squared transport (Cramer) loss."""

    def __init__(self, Ktt, cross, Ytr):
        w, V = eigh(Ktt.astype(np.float64), overwrite_a=True)
        self._setup(np.clip(w, 0, None), V.astype(np.float32), {n: (K.astype(np.float32) @ V.astype(np.float32)) for n, K in cross.items()}, Ytr)

    @classmethod
    def from_eig(cls, w, V, cross, Ytr):
        m = cls.__new__(cls)
        m._setup(np.clip(w, 0, None).astype(float), V.astype(np.float32), {n: a.astype(np.float32) for n, a in cross.items()}, Ytr)
        return m

    def _setup(self, w, V, cross, Ytr):
        self.w, self.cross, self.N = w, cross, Ytr.shape[1]
        self.basis, self.mu = core.cosine_basis(self.N), core.mode_rates(self.N)
        self.mean = Ytr.mean(0)
        self.R = (V.T @ ((Ytr - self.mean) @ self.basis).astype(np.float32)).astype(float)

    def _rates(self, s, kappa):
        return self.mu ** s + kappa

    def flow_modes(self, t, s=1.0, kappa=0.0, on="test"):
        """Mode amplitudes, measured from the training mean, after gradient flow for time t."""
        x = self.w[:, None] * self._rates(s, kappa)[None, :] * t
        h = np.where(x > 1e-6, -np.expm1(-x), x) / np.maximum(self.w[:, None], 1e-12)
        h[self.w < 1e-9] = 0
        return self.cross[on] @ (h * self.R).astype(np.float32)

    def descent_modes(self, steps, s=1.0, on="test"):
        """Mode amplitudes after a number of gradient descent steps, each as long as the stiffest mode of the loss allows."""
        x = self.w[:, None] / self.w.max() * (self._rates(s, 0.0) / self._rates(s, 0.0).max())[None, :]
        h = -np.expm1(steps * np.log1p(-np.minimum(x, 1 - 1e-12))) / np.maximum(self.w[:, None], 1e-12)
        h[self.w < 1e-9] = 0
        return self.cross[on] @ (h * self.R).astype(np.float32)

    def ridge_modes(self, lam, s=1.0, kappa=0.0, on="test"):
        g = self._rates(s, kappa)
        return self.cross[on] @ (self.R * g[None, :] / (self.w[:, None] * g[None, :] + lam)).astype(np.float32)

    def spectra(self, modes):
        return modes @ self.basis.T + self.mean


def recovered_curves(model, Y, times, s, kappa=0.0):
    """Recovered fraction of every output mode on the test set for a list of training times."""
    b = (Y - model.mean) @ model.basis
    d = (b * b).sum(0)
    return np.array([(model.flow_modes(t, s, kappa) * b).sum(0) / d for t in times])


def fit_time(G, times, curves):
    """The one training time whose kernel curve is closest to a network's recovered fraction G (modes 1 and up)."""
    e = ((curves[:, 1:] - G[1:]) ** 2).mean(1)
    i = int(e.argmin())
    return times[i], float(np.sqrt(e[i])), float(np.corrcoef(curves[i, 1:], G[1:])[0, 1])


def descent_race(model, Y, width, steps=np.unique(np.round(10.0 ** np.arange(0, 5.01, 0.125)).astype(int))):
    """Transport distance on the test set against the number of steps, for the bin-by-bin and the squared transport loss."""
    return [(int(n),) + tuple(float(core.w1(model.spectra(model.descent_modes(n, s)), Y, width).mean()) for s in (0.0, 1.0)) for n in steps]


def l1_transport_ridge(model, V, Ytr, lam, iterations=150, start=None):
    """Global optimum of sum |F| + (lam/2) |f|^2 in the kernel space, by the alternating direction method of multipliers."""
    N, k = model.N, np.arange(model.N)
    s = np.zeros(N)
    s[1:] = 1 / (2 * np.sin(np.pi * k[1:] / (2 * N)))
    Psi = np.zeros((N, N), np.float32)
    Psi[:, 1:] = np.sqrt(2 / N) * np.sin(np.pi * np.outer(k + 1, k[1:]) / N)
    D = np.cumsum(Ytr - model.mean, 1).astype(np.float32)
    w, s = model.w.astype(np.float32), s.astype(np.float32)
    Z, U, rho = start if start is not None else (np.zeros_like(D), np.zeros_like(D), 1 / np.abs(D).mean())
    for it in range(iterations):
        T = (V.T @ (D - Z - U)) @ Psi
        a = rho * s * T / (rho * s * s * w[:, None] + lam)
        E = D - V @ ((w[:, None] * a * s) @ Psi.T)
        Eh = 1.6 * E - 0.6 * Z
        old, X = Z, Eh - U
        Z = np.sign(X) * np.maximum(np.abs(X) - 1 / rho, 0)
        U = U + Z - Eh
        if it % 25 == 24:
            primal, dual = np.linalg.norm(Z - E), rho * np.linalg.norm(Z - old)
            if primal > 5 * dual:
                rho, U = rho * 1.6, U / 1.6
            elif dual > 5 * primal:
                rho, U = rho / 1.6, U * 1.6
    out = {n: (c @ a) @ model.basis.T + model.mean for n, c in model.cross.items()}
    return out, (Z, U, rho)
