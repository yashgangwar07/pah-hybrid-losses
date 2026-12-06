#!/usr/bin/env python3
"""
Tolerance sweep for UIB bands, EMD & JSD baselines.

Half-width is held fixed at a uniform 40 cm^-1 for every band (intentional --
isolates the tolerance effect from each band's own half-width, unlike
halfwidth_sweep.py which uses each band's real half-width). Tolerance factor
is swept 0.3x-3.0x of each band's original tolerance.

Tracks F1 and the 4-way NaN-reason breakdown at each tolerance step.
Saves one CSV and the figures (PNG) to --output-dir.

Peak detection can be switched to the normalization used by evaluate_metrics.py
with --detection-normalization two_half_total, and the prominence ratio set
with --prominence-ratio; the defaults reproduce the original sweep.

Usage
-----
python tolerance_sweep.py --split-npz data/split.npz --models-dir models/evaluated --output-dir results/reports
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (
    BAND_REGION, LOSSES_TO_SWEEP, COLORS, NAN_CATEGORIES,
    freq_axis_full, apply_mnras_style,
    load_test_data, load_all_models, ensemble_predict_lowhigh,
    compute_f1, band_peak_positions, nan_reason,
)

UIB_WINDOWS_TOL = {
    '3.3':  {'center_cm': 3030.0, 'half_width': 40.0, 'tolerance': 15.0},
    '6.2':  {'center_cm': 1614.0, 'half_width': 40.0, 'tolerance': 15.0},
    '7.7':  {'center_cm': 1299.0, 'half_width': 40.0, 'tolerance': 35.0},
    '8.6':  {'center_cm': 1163.0, 'half_width': 40.0, 'tolerance': 15.0},
    '11.2': {'center_cm': 893.0,  'half_width': 40.0, 'tolerance': 15.0},
    '12.7': {'center_cm': 787.0,  'half_width': 40.0, 'tolerance': 15.0},
}
FACTORS = np.linspace(0.3, 3.0, 25)
CATEGORIES = NAN_CATEGORIES


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--split-npz', required=True)
    p.add_argument('--models-dir', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--losses', nargs='+', default=LOSSES_TO_SWEEP)
    p.add_argument('--detection-normalization', choices=['stored', 'two_half_total'], default='stored',
                   help="stored: detect peaks on the spectra as stored (each half unit-sum; effective threshold "
                        "= prominence ratio x true half maximum). two_half_total: divide each spectrum by its "
                        "total over both halves first, as evaluate_metrics.py does (effective threshold doubled).")
    p.add_argument('--prominence-ratio', type=float, default=0.1)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    apply_mnras_style()

    print(f"Loading test data from {args.split_npz} ...")
    td = load_test_data(args.split_npz)
    y_test_full, n_samples = td['y_test_full'], td['n_samples']
    low_maxima, high_maxima = td['low_maxima'], td['high_maxima']

    models_dict = load_all_models(args.models_dir, args.losses)

    all_results = []
    for loss, models in models_dict.items():
        print(f"\n--- Evaluating {loss} ---")
        y_pred_full = ensemble_predict_lowhigh(models, td['X_test'])
        if args.detection_normalization == 'two_half_total':
            y_det_true = y_test_full / (np.sum(y_test_full, axis=1, keepdims=True) + 1e-12)
            y_det_pred = y_pred_full / (np.sum(y_pred_full, axis=1, keepdims=True) + 1e-12)
        else:
            y_det_true, y_det_pred = y_test_full, y_pred_full

        for band, win in UIB_WINDOWS_TOL.items():
            orig_tol, center, orig_hw = win['tolerance'], win['center_cm'], win['half_width']
            region = BAND_REGION[band]
            mask = (freq_axis_full >= center - orig_hw) & (freq_axis_full <= center + orig_hw)

            for factor in FACTORS:
                new_tol = orig_tol * factor
                f1_vals = []
                reason_counts = {c: 0 for c in CATEGORIES}

                for i in range(n_samples):
                    yt_band, yp_band = y_test_full[i][mask], y_pred_full[i][mask]
                    molecule_max = low_maxima[i] if region == 'low' else high_maxima[i]
                    true_pos = band_peak_positions(y_det_true[i][mask], freq_axis_full[mask], molecule_max, args.prominence_ratio)
                    pred_pos = band_peak_positions(y_det_pred[i][mask], freq_axis_full[mask], molecule_max, args.prominence_ratio)

                    reason_counts[nan_reason(len(true_pos), len(pred_pos))] += 1
                    f1_vals.append(compute_f1(true_pos, pred_pos, new_tol))

                all_results.append({
                    'Loss': loss, 'Band': band, 'Factor': factor, 'Tolerance_cm': new_tol,
                    'HalfWidth_cm': orig_hw, 'Region': region,
                    'F1': np.nanmean(f1_vals), 'F1_std': np.nanstd(f1_vals),
                    'F1_nan_count': int(np.sum(np.isnan(f1_vals))), 'F1_total_count': len(f1_vals),
                    **{f'nan_{c}': reason_counts[c] for c in CATEGORIES},
                })

        del y_pred_full, y_det_true, y_det_pred

    df = pd.DataFrame(all_results)
    suffix = '' if (args.detection_normalization == 'stored' and args.prominence_ratio == 0.1) else f"_{args.detection_normalization}_p{args.prominence_ratio:g}"
    out_csv = os.path.join(args.output_dir, f'tolerance_sweep_results{suffix}.csv')
    df.to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv} ({len(df)} rows)")

    if df.empty:
        return

    bands = list(UIB_WINDOWS_TOL.keys())
    losses_present = list(models_dict)

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, band in zip(axes.flatten(), bands):
        orig_tol = UIB_WINDOWS_TOL[band]['tolerance']
        orig_hw = UIB_WINDOWS_TOL[band]['half_width']
        for loss in losses_present:
            sub = df[(df['Band'] == band) & (df['Loss'] == loss)]
            ax.plot(sub['Tolerance_cm'], sub['F1'], 'o-', label=loss, color=COLORS.get(loss), linewidth=1.8, markersize=5)
        ax.axvline(orig_tol, color='k', linestyle='--', alpha=0.5, linewidth=1.5, label='Original')
        ax.set_xlabel('Tolerance (cm$^{-1}$)')
        ax.set_ylabel('F1 Score')
        ax.set_title(f'{band} \u03bcm (HW={orig_hw:.0f} cm$^{{-1}}$)', fontweight='bold')
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
        ax.set_ylim(0, 1)
    plt.suptitle('Tolerance Sweep: F1 vs Tolerance', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, f'tolerance_sweep_F1{suffix}.png'), dpi=200)
    plt.close()


if __name__ == '__main__':
    main()
