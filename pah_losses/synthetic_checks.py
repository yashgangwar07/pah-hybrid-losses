"""
Behaviour of the individual loss terms and of the Sinkhorn implementation on
synthetic spectra (last two paragraphs of Sec. S5 of the Supplemental Material).

1. Synthetic multi-peak spectra: per-spectrum gradient norms of each term with
   respect to the prediction, projected onto the unit-sum constraint, and the
   soft peak indicator at true peaks and elsewhere.
2. Sinkhorn against the exact EMD for one Gaussian peak displaced by s bins,
   with the training settings (epsilon=0.1, 10 iterations) and with a
   reference setting (epsilon=2, 500 iterations).
3. On the synthetic spectra: the Sinkhorn plan's target-marginal error, its
   diagonal mass, and the correlation of the Sinkhorn loss with the EMD.

No data or models are needed.

Usage
-----
python synthetic_checks.py
python synthetic_checks.py --n-spectra 512 --seed 0 --output-dir results/synthetic
"""
import argparse
import os
import sys

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (LOW_BINS, BIN_WIDTH, UIB_WINDOWS, LOW_UIB_BANDS, freq_axis_low,
                    emd_loss, jsd_loss, sam_loss, cosine_loss, peak_preservation_loss,
                    sinkhorn_loss, _find_peaks_soft)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--n-spectra', type=int, default=512)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--output-dir', default=None)
    return p.parse_args()


def synthetic_spectra(n, rng):
    uib_bins = [int(round(UIB_WINDOWS[b]['center_cm'] / BIN_WIDTH)) for b in LOW_UIB_BANDS]
    y = np.zeros((n, LOW_BINS))
    for i in range(n):
        n_lines = rng.integers(50, 111)
        pos = rng.integers(0, LOW_BINS, n_lines)
        np.add.at(y[i], pos, rng.lognormal(0.0, 1.0, n_lines))
        for c in rng.choice(uib_bins, rng.integers(2, 6), replace=False):
            p = np.clip(c + rng.integers(-2, 3, 3), 0, LOW_BINS - 1)
            np.add.at(y[i], p, rng.lognormal(2.0, 0.5, 3))
    y /= y.sum(axis=1, keepdims=True)
    blurred = gaussian_filter1d(y, 1.3, axis=1, mode='constant')
    blurred /= blurred.sum(axis=1, keepdims=True)
    pred = 0.75 * blurred + 0.25 * y.mean(axis=0, keepdims=True)
    pred = pred * rng.lognormal(0.0, 0.3, pred.shape)
    pred /= pred.sum(axis=1, keepdims=True)
    return y.astype(np.float32), pred.astype(np.float32)


def projected_grad_norms(fn, y_true, y_pred):
    yt = tf.constant(y_true)
    yp = tf.Variable(y_pred)
    with tf.GradientTape() as tape:
        value = fn(yt, yp)
    g = tape.gradient(value, yp).numpy() * y_true.shape[0]
    g = g - g.mean(axis=1, keepdims=True)
    return np.linalg.norm(g, axis=1)


def soft_peak_medians(y_true):
    soft = _find_peaks_soft(tf.constant(y_true)).numpy()
    at_peak, elsewhere = [], []
    for i in range(y_true.shape[0]):
        peaks, _ = find_peaks(y_true[i], prominence=0.1 * y_true[i].max())
        mask = np.zeros(LOW_BINS, bool)
        mask[peaks] = True
        inner = mask[1:-1]
        at_peak.append(soft[i][inner])
        elsewhere.append(soft[i][~inner])
    return float(np.median(np.concatenate(at_peak))), float(np.median(np.concatenate(elsewhere)))


def gaussian(centre, width=1.0):
    x = np.arange(LOW_BINS)
    g = np.exp(-0.5 * ((x - centre) / width) ** 2)
    return g / g.sum()


def sinkhorn_plan(y_true, y_pred, epsilon=0.1, num_iterations=10):
    eps = 1e-8
    idx = np.arange(LOW_BINS, dtype=np.float64)
    log_K = -np.abs(idx[:, None] - idx[None, :]) / epsilon
    log_a = np.log(np.clip(y_true, eps, 1.0) + eps)
    log_b = np.log(np.clip(y_pred, eps, 1.0) + eps)
    log_u = np.zeros_like(log_a)
    log_v = np.zeros_like(log_b)
    lse = lambda m, ax: np.log(np.exp(m - m.max(axis=ax, keepdims=True)).sum(axis=ax)) + m.max(axis=ax)
    for _ in range(num_iterations):
        log_u = log_a - lse(log_K[None] + log_v[:, None, :], 2)
        log_v = log_b - lse(log_K[None] + log_u[:, :, None], 1)
    log_P = log_u[:, :, None] + log_v[:, None, :] + log_K[None]
    log_P -= lse(log_P.reshape(log_P.shape[0], -1), 1)[:, None, None]
    return np.exp(log_P)


def shift_test(start=40, shifts=(1, 2, 5, 10, 15, 20, 22, 25, 28, 30, 32, 40, 60, 80)):
    rows = []
    for s in shifts:
        a = gaussian(start)[None].astype(np.float32)
        b = gaussian(start + s)[None].astype(np.float32)
        rows.append({
            'shift_bins': s,
            'emd_exact': float(emd_loss(tf.constant(a), tf.constant(b))),
            'sinkhorn_eps0.1_it10': float(sinkhorn_loss(tf.constant(a), tf.constant(b))),
            'sinkhorn_eps2_it500': float(sinkhorn_loss(tf.constant(a), tf.constant(b),
                                                       epsilon=2.0, num_iterations=500)),
        })
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    y_true, y_pred = synthetic_spectra(args.n_spectra, rng)

    terms = {'EMD': emd_loss, 'JSD': jsd_loss, 'SAM': sam_loss, 'Cosine': cosine_loss,
             'PeakPreservation': peak_preservation_loss}
    norms = pd.DataFrame([{'term': k, 'median_grad_norm': float(np.median(projected_grad_norms(f, y_true, y_pred)))}
                          for k, f in terms.items()])
    at_peak, elsewhere = soft_peak_medians(y_true)

    shifts = shift_test()

    plan = sinkhorn_plan(y_true[:128].astype(np.float64), y_pred[:128].astype(np.float64))
    tv = 0.5 * np.abs(plan.sum(axis=2) - y_true[:128]).sum(axis=1)
    diag = np.trace(plan, axis1=1, axis2=2)
    emd_each = np.abs(np.cumsum(y_true, 1) - np.cumsum(y_pred, 1)).sum(axis=1)
    sk_each = np.array([float(sinkhorn_loss(tf.constant(y_true[i:i + 1]), tf.constant(y_pred[i:i + 1])))
                        for i in range(y_true.shape[0])])
    r = float(np.corrcoef(emd_each, sk_each)[0, 1])

    print('Median per-spectrum gradient norm (projected onto the unit-sum constraint)')
    print(norms.to_string(index=False, float_format='%.3g'))
    print(f'\nSoft peak indicator: median {at_peak:.3f} at find_peaks bins, {elsewhere:.3f} elsewhere')
    print('\nSinkhorn vs exact EMD for one Gaussian peak displaced by s bins')
    print(shifts.to_string(index=False, float_format='%.2f'))
    print(f'\nSinkhorn plan on the synthetic spectra (first 128): median target-marginal TV error '
          f'{np.median(tv):.3f}, median diagonal mass {np.median(diag):.2f}')
    print(f'Correlation of the Sinkhorn loss with the EMD over {len(emd_each)} spectra: r = {r:.2f}')

    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        norms.to_csv(os.path.join(args.output_dir, 'synthetic_grad_norms.csv'), index=False)
        shifts.to_csv(os.path.join(args.output_dir, 'sinkhorn_shift_test.csv'), index=False)
        pd.DataFrame([{'soft_peak_at_peaks': at_peak, 'soft_peak_elsewhere': elsewhere,
                       'plan_target_tv_median': float(np.median(tv)), 'plan_diagonal_mass_median': float(np.median(diag)),
                       'sinkhorn_emd_correlation': r}]).to_csv(
            os.path.join(args.output_dir, 'synthetic_summary.csv'), index=False)


if __name__ == '__main__':
    main()
