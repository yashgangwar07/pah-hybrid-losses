#!/usr/bin/env python3
"""
Example spectra for the band-presence result, inference only.

Finds the test spectra in which a band (default 8.6 um) is present in the
truth, is matched within tolerance by the prediction of one loss (default
JSD) and has no predicted peak at all from another (default EMD), i.e. a
missed detection in the paper's sense, and the reverse; prints both counts; and plots
examples from the first set. Examples are chosen at evenly spaced quantiles of
the true band's prominence relative to the detection threshold, not by hand,
so the figure shows typical rather than best cases. Peak detection follows
evaluate_metrics.py.

Saves a PDF and a PNG of the figure and a CSV listing every qualifying
spectrum with its true and predicted band intensities.

Usage
-----
python spectra_figure.py --split-npz data/split.npz --models-dir results/best_seed_models --output-dir results/figures
python spectra_figure.py ... --band 11.2 --detected-by JSD --missed-by EMD --n-examples 6
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import peak_prominences, find_peaks
from common import (
    UIB_WINDOWS, BAND_REGION, LOW_BINS, COLORS, freq_axis_full, apply_mnras_style,
    load_test_data, load_ensemble_models, ensemble_predict, extract_charge,
    band_peak_positions, compute_f1,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--split-npz', required=True)
    p.add_argument('--models-dir', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--band', default='8.6', choices=list(UIB_WINDOWS))
    p.add_argument('--detected-by', default='JSD')
    p.add_argument('--missed-by', default='EMD')
    p.add_argument('--n-examples', type=int, default=4)
    p.add_argument('--prominence-ratio', type=float, default=0.1)
    p.add_argument('--context-cm', type=float, default=500.0,
                   help="Half-width of the plotted frequency range around the band centre.")
    return p.parse_args()


def predict_full(models_dir, loss, X):
    low = load_ensemble_models(models_dir, loss, 'low')
    high = load_ensemble_models(models_dir, loss, 'high')
    if not low or not high:
        raise SystemExit(f"Models for {loss} not found in {models_dir}.")
    return np.concatenate([ensemble_predict(low, X), ensemble_predict(high, X)], axis=1)


def normalized(y):
    return y / (np.sum(y, axis=1, keepdims=True) + 1e-12)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    apply_mnras_style()

    td = load_test_data(args.split_npz)
    X, y_true = td['X_test'], td['y_test_full']
    region_max = td['low_maxima'] if BAND_REGION[args.band] == 'low' else td['high_maxima']
    charge = extract_charge(X)

    win = UIB_WINDOWS[args.band]
    mask = (freq_axis_full >= win['center_cm'] - win['half_width']) & (freq_axis_full <= win['center_cm'] + win['half_width'])
    f_win = freq_axis_full[mask]

    preds = {args.detected_by: predict_full(args.models_dir, args.detected_by, X),
             args.missed_by: predict_full(args.models_dir, args.missed_by, X)}
    yt_n = normalized(y_true)
    yp_n = {k: normalized(v) for k, v in preds.items()}

    rows = []
    for i in range(X.shape[0]):
        true_pos = band_peak_positions(yt_n[i][mask], f_win, region_max[i], args.prominence_ratio)
        if len(true_pos) == 0:
            continue
        matched, predicted = {}, {}
        for loss in preds:
            pred_pos = band_peak_positions(yp_n[loss][i][mask], f_win, region_max[i], args.prominence_ratio)
            predicted[loss] = len(pred_pos) > 0
            matched[loss] = predicted[loss] and compute_f1(true_pos, pred_pos, win['tolerance']) > 0
        seg = yt_n[i][mask]
        idx, _ = find_peaks(seg)
        prom = float(peak_prominences(seg, idx)[0].max()) if len(idx) else 0.0
        threshold = args.prominence_ratio * region_max[i]
        rows.append({'sample_idx': i, 'uid': None if td['uids_test'] is None else td['uids_test'][i],
                     'charge': charge[i], 'true_prominence_over_threshold': prom / threshold,
                     f'matched_{args.detected_by}': matched[args.detected_by],
                     f'any_peak_{args.detected_by}': predicted[args.detected_by],
                     f'matched_{args.missed_by}': matched[args.missed_by],
                     f'any_peak_{args.missed_by}': predicted[args.missed_by],
                     'true_window_intensity': float(y_true[i][mask].sum()),
                     f'{args.detected_by}_window_intensity': float(preds[args.detected_by][i][mask].sum()),
                     f'{args.missed_by}_window_intensity': float(preds[args.missed_by][i][mask].sum())})
    df = pd.DataFrame(rows)
    ma, mb = df[f'matched_{args.detected_by}'], df[f'matched_{args.missed_by}']
    pa, pb = df[f'any_peak_{args.detected_by}'], df[f'any_peak_{args.missed_by}']
    target = df[ma & ~pb].sort_values('true_prominence_over_threshold')
    reverse = df[mb & ~pa]
    df.to_csv(os.path.join(args.output_dir, f'band_{args.band}_present_spectra.csv'), index=False)
    print(f"{args.band} um present in truth: {len(df)} spectra")
    print(f"  matched by {args.detected_by}, no predicted peak from {args.missed_by}: {len(target)}")
    print(f"  matched by {args.missed_by}, no predicted peak from {args.detected_by}: {len(reverse)}")
    print(f"  matched by both: {int((ma & mb).sum())}; matched by neither: {int((~ma & ~mb).sum())}")
    if target.empty:
        return

    n = min(args.n_examples, len(target))
    picks = target.iloc[np.unique(np.round(np.linspace(0, len(target) - 1, n)).astype(int))]
    lo, hi = win['center_cm'] - args.context_cm, win['center_cm'] + args.context_cm
    sel = (freq_axis_full >= lo) & (freq_axis_full <= hi)
    if BAND_REGION[args.band] == 'low':
        sel &= np.arange(freq_axis_full.size) < LOW_BINS
    else:
        sel &= np.arange(freq_axis_full.size) >= LOW_BINS

    fig, axes = plt.subplots(len(picks), 1, figsize=(3.4, 1.55 * len(picks) + 0.4), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (_, r) in zip(axes, picks.iterrows()):
        i = int(r['sample_idx'])
        ax.axvspan(win['center_cm'] - win['half_width'], win['center_cm'] + win['half_width'], color='0.9', zorder=0)
        ax.step(freq_axis_full[sel], yt_n[i][sel], where='mid', color='k', lw=1.0, label='DFT')
        for loss, ls, fallback in ((args.detected_by, '-', '#e41a1c'), (args.missed_by, '--', '#377eb8')):
            colour = COLORS.get(loss, fallback)
            if loss == args.detected_by and colour == COLORS.get(args.missed_by):
                colour = fallback
            ax.step(freq_axis_full[sel], yp_n[loss][i][sel], where='mid', lw=1.0, ls=ls, color=colour, label=loss)
        ax.axhline(args.prominence_ratio * region_max[i], color='0.5', lw=0.6, ls=':')
        ax.set_xlim(hi, lo)
        ax.text(0.02, 0.85, f"{r['charge']}", transform=ax.transAxes, fontsize=7)
        ax.set_ylabel('Norm. int.')
    axes[0].legend(fontsize=6, loc='upper right', frameon=False)
    axes[-1].set_xlabel('Wavenumber (cm$^{-1}$)')
    fig.tight_layout()
    stem = os.path.join(args.output_dir, f'band_{args.band}_{args.detected_by}_vs_{args.missed_by}_examples')
    fig.savefig(stem + '.pdf')
    fig.savefig(stem + '.png', dpi=300)
    print(f"Saved {stem}.pdf/.png ({len(picks)} examples)")


if __name__ == '__main__':
    main()
