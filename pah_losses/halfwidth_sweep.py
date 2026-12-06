#!/usr/bin/env python3
"""
Half-width sweep for UIB bands (bin-aligned steps), EMD & JSD baselines.

Tracks local EMD, peak-matching F1, and the 4-way NaN-reason breakdown
(no_true_no_pred / true_only / pred_only / both) at each half-width step,
in a single pass over the models -- no separate NaN-breakdown script needed.

Saves one CSV and the figures (PNG) to --output-dir.

Peak detection can be switched to the normalization used by evaluate_metrics.py
with --detection-normalization two_half_total, and the prominence ratio set
with --prominence-ratio; the defaults reproduce the original sweep.

Usage
-----
python halfwidth_sweep.py --split-npz data/split.npz --models-dir models/evaluated --output-dir results/reports
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (
    UIB_WINDOWS, BAND_REGION, LOSSES_TO_SWEEP, COLORS, BIN_WIDTH, NAN_CATEGORIES, NAN_CATEGORY_LABELS,
    freq_axis_full, apply_mnras_style,
    load_test_data, load_all_models, ensemble_predict_lowhigh,
    compute_emd_mean, compute_f1, band_peak_positions, nan_reason,
)

MAX_HW_BINS = 30
HALF_WIDTHS_CM = np.arange(1, MAX_HW_BINS + 1) * (BIN_WIDTH / 2)
CATEGORIES = NAN_CATEGORIES
CATEGORY_LABELS = NAN_CATEGORY_LABELS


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

        for band, win in UIB_WINDOWS.items():
            orig_hw, orig_tol, center = win['half_width'], win['tolerance'], win['center_cm']
            region = BAND_REGION[band]

            for new_hw in HALF_WIDTHS_CM:
                mask = (freq_axis_full >= center - new_hw) & (freq_axis_full <= center + new_hw)
                n_bins_in_window = int(np.sum(mask))

                emd_vals, f1_vals = [], []
                n_true_zero = n_pred_zero = 0
                reason_counts = {c: 0 for c in CATEGORIES}

                for i in range(n_samples):
                    yt_band, yp_band = y_test_full[i][mask], y_pred_full[i][mask]

                    if np.sum(yt_band) == 0 or np.sum(yp_band) == 0:
                        emd_vals.append(0.0)
                    else:
                        emd_vals.append(compute_emd_mean(yt_band / np.sum(yt_band), yp_band / np.sum(yp_band)))

                    molecule_max = low_maxima[i] if region == 'low' else high_maxima[i]
                    true_pos = band_peak_positions(y_det_true[i][mask], freq_axis_full[mask], molecule_max, args.prominence_ratio)
                    pred_pos = band_peak_positions(y_det_pred[i][mask], freq_axis_full[mask], molecule_max, args.prominence_ratio)

                    n_true_zero += len(true_pos) == 0
                    n_pred_zero += len(pred_pos) == 0
                    reason_counts[nan_reason(len(true_pos), len(pred_pos))] += 1
                    f1_vals.append(compute_f1(true_pos, pred_pos, orig_tol))

                all_results.append({
                    'Loss': loss, 'Band': band, 'HalfWidth_cm': new_hw, 'Factor': new_hw / orig_hw,
                    'N_Bins_in_Window': n_bins_in_window, 'Region': region, 'Tolerance_cm': orig_tol,
                    'EMD': np.mean(emd_vals),
                    'F1': np.nanmean(f1_vals), 'F1_std': np.nanstd(f1_vals),
                    'F1_nan_count': int(np.sum(np.isnan(f1_vals))), 'F1_total_count': len(f1_vals),
                    'n_true_zero_count': n_true_zero, 'n_pred_zero_count': n_pred_zero,
                    **{f'nan_{c}': reason_counts[c] for c in CATEGORIES},
                })

        del y_pred_full, y_det_true, y_det_pred

    df = pd.DataFrame(all_results)
    suffix = '' if (args.detection_normalization == 'stored' and args.prominence_ratio == 0.1) else f"_{args.detection_normalization}_p{args.prominence_ratio:g}"
    out_csv = os.path.join(args.output_dir, f'halfwidth_sweep_bin_aligned{suffix}.csv')
    df.to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv} ({len(df)} rows)")

    if df.empty:
        return

    bands = list(UIB_WINDOWS.keys())
    losses_present = list(models_dict)

    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    for ax, band in zip(axes.flatten(), bands):
        orig_hw = UIB_WINDOWS[band]['half_width']
        for loss in losses_present:
            sub = df[(df['Band'] == band) & (df['Loss'] == loss)]
            ax.plot(sub['HalfWidth_cm'], sub['EMD'], 'o-', label=loss, color=COLORS.get(loss), linewidth=1.8, markersize=5)
        ax.axvline(orig_hw, color='k', linestyle='--', alpha=0.6, linewidth=1.5, label='Original HW')
        ax.set_xlabel('Half-Width (cm$^{-1}$)')
        ax.set_ylabel('EMD (local)')
        ax.set_title(f'{band} \u03bcm', fontweight='bold')
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
        ax.set_xlim(0, 210)
    plt.suptitle('Half-Width Sweep: EMD vs Half-Width', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, f'halfwidth_sweep_EMD{suffix}.png'), dpi=200)
    plt.close()

    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    for ax, band in zip(axes.flatten(), bands):
        orig_hw = UIB_WINDOWS[band]['half_width']
        for loss in losses_present:
            sub = df[(df['Band'] == band) & (df['Loss'] == loss)]
            ax.plot(sub['HalfWidth_cm'], sub['F1'], 'o-', label=loss, color=COLORS.get(loss), linewidth=1.8, markersize=5)
        ax.axvline(orig_hw, color='k', linestyle='--', alpha=0.6, linewidth=1.5, label='Original HW')
        ax.set_xlabel('Half-Width (cm$^{-1}$)')
        ax.set_ylabel('F1 Score')
        ax.set_title(f'{band} \u03bcm', fontweight='bold')
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
        ax.set_ylim(0, 1)
        ax.set_xlim(0, 210)
    plt.suptitle('Half-Width Sweep: F1 vs Half-Width', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, f'halfwidth_sweep_F1{suffix}.png'), dpi=200)
    plt.close()

    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    for ax, band in zip(axes.flatten(), bands):
        orig_hw = UIB_WINDOWS[band]['half_width']
        sub = df[(df['Band'] == band) & (np.isclose(df['HalfWidth_cm'], orig_hw, atol=BIN_WIDTH / 2))]
        x = np.arange(len(losses_present))
        width = 0.2
        for j, (cat, label) in enumerate(zip(CATEGORIES, CATEGORY_LABELS)):
            values = []
            for loss in losses_present:
                row = sub[sub['Loss'] == loss]
                values.append(row[f'nan_{cat}'].values[0] / row['F1_total_count'].values[0] * 100 if len(row) else 0)
            ax.bar(x + j * width, values, width, label=label, color=COLORS[cat], alpha=0.8)
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels(losses_present)
        ax.set_ylabel('% of samples')
        ax.set_title(f'{band} \u03bcm', fontweight='bold')
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3, axis='y')
        ax.set_ylim(0, 100)
    plt.suptitle('NaN Breakdown at Original Half-Width', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, f'halfwidth_peak_categories{suffix}.png'), dpi=200)
    plt.close()

    if 'JSD' in losses_present:
        fig, axes = plt.subplots(2, 3, figsize=(14, 9))
        for ax, band in zip(axes.flatten(), bands):
            sub = df[(df['Band'] == band) & (df['Loss'] == 'JSD')].sort_values('HalfWidth_cm')
            bottom = np.zeros(len(sub))
            for cat, label in zip(CATEGORIES[:3], CATEGORY_LABELS[:3]):
                values = sub[f'nan_{cat}'].values / sub['F1_total_count'].values * 100
                ax.bar(sub['HalfWidth_cm'], values, width=3, bottom=bottom, label=label, color=COLORS[cat], alpha=0.8)
                bottom += values
            ax.set_xlabel('Half-Width (cm$^{-1}$)')
            ax.set_ylabel('% of samples')
            ax.set_title(f'{band} \u03bcm (JSD)', fontweight='bold')
            ax.legend(fontsize=7)
            ax.grid(alpha=0.3, axis='y')
            ax.set_ylim(0, 100)
        plt.suptitle('NaN Breakdown vs Half-Width (JSD)', fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(args.output_dir, f'halfwidth_peak_categories_vs_width_JSD{suffix}.png'), dpi=200)
        plt.close()


if __name__ == '__main__':
    main()
