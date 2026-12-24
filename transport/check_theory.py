"""Numerical check of the identities in Section II and Appendix A of the paper. usage: python check_theory.py"""
import numpy as np
import core
import kernel_model


def main(N=166, seed=0):
    rng = np.random.default_rng(seed)
    p, y = rng.dirichlet(np.full(N, 0.1), 2)
    e = p - y
    F, i, basis, mu = np.cumsum(e), np.arange(N), core.cosine_basis(N), core.mode_rates(N)
    a = e @ basis
    energy = (F ** 2).sum()
    print("field energy                 ", energy)
    print("sum over cosine modes        ", (mu[1:] * a[1:] ** 2).sum())
    print("Coulomb form                 ", -0.5 * e @ np.abs(np.subtract.outer(i, i)) @ e)
    print("ratio of extreme rates       ", mu[1] / mu[-1], " (2N/pi)^2 =", (2 * N / np.pi) ** 2)

    n, m = 60, 20
    X, Z = rng.normal(size=(n, 3)), rng.normal(size=(m, 3))
    k = lambda A, B: np.exp(-((A[:, None] - B[None]) ** 2).sum(-1))
    Y = rng.dirichlet(np.full(N, 0.1), n)
    model = kernel_model.KernelModel(k(X, X), {"test": k(Z, X)}, Y)
    t = 0.01
    transport = model.flow_modes(t, 1.0)[:, 1:]
    rescaled = np.stack([model.flow_modes(mu[q] * t, 0.0)[:, q] for q in range(1, N)], 1)
    print("rescaling law, largest error ", np.abs(transport - rescaled).max(), " of", np.abs(transport).max())

    K, c, step = k(X, X), np.zeros((n, N)), 1.0 / (model.w.max() * mu[1])
    for _ in range(200):
        field = np.cumsum(Y - model.mean - K @ c, 1)
        slope = np.cumsum(field[:, ::-1], 1)[:, ::-1]
        c += step * (slope - slope.mean(1, keepdims=True))
    print("gradient descent, 200 steps  ", np.abs((k(Z, X) @ c) @ basis - model.descent_modes(200, 1.0))[:, 1:].max())


if __name__ == "__main__":
    main()
