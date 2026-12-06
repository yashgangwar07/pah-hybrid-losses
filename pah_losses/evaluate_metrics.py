#!/usr/bin/env python3
"""
Evaluate the three-seed ensembles: EMD/JSD (UIB-weighted + region), peak-matching F1
(conditional and unconditional, real and shuffled-pairing baseline), and
peak-presence categorization (correct_absence / missed_detection /
hallucination / both_have_peaks) — all in one pass over the models.

Saves CSVs only; heatmaps are displayed (plt.show()), never written to disk.

Usage
-----
python evaluate_metrics.py --split-npz data/split.npz --models-dir models/evaluated --output-dir results/reports
python evaluate_metrics.py --split-npz ... --models-dir ... --output-dir ... --losses EMD_SAM JSD_Cosine
"""
import argparse
import os
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

from common import (
    UIB_WINDOWS, LOW_UIB_BANDS, HIGH_UIB_BANDS, BAND_REGION,
    freq_axis_full, LOW_BINS, PEAK_CATEGORIES, COLORS,
    load_test_data, discover_losses, load_ensemble_models, ensemble_predict,
    compute_emd_mean, compute_jsd_mean, compute_intensity_weighted_uib_metric, compute_region_metric,
    band_peak_positions, compute_f1, classify_peaks,
)

CATEGORIES = PEAK_CATEGORIES


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--split-npz', required=True)
    p.add_argument('--models-dir', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--losses', nargs='+', default=None, help="Default: auto-discover from --models-dir.")
    p.add_argument('--seed', type=int, default=0, help="Seed for the shuffled-pairing random baseline.")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    print(f"Loading test data from {args.split_npz} ...")
    td = load_test_data(args.split_npz)
    y_test_full = td['y_test_full']
    n_samples = td['n_samples']
    low_maxima, high_maxima = td['low_maxima'], td['high_maxima']

    low_mask = np.concatenate([np.ones(LOW_BINS, dtype=bool), np.zeros(len(freq_axis_full) - LOW_BINS, dtype=bool)])
    high_mask = ~low_mask

    loss_list = args.losses if args.losses else discover_losses(args.models_dir)
    print(f"Evaluating {len(loss_list)} losses: {loss_list}\n")

    uib_region_rows, band_rows, f1_rows, category_rows = [], [], [], []

    for loss in loss_list:
        print(f"Processing: {loss}")
        low_models = load_ensemble_models(args.models_dir, loss, 'low')
        high_models = load_ensemble_models(args.models_dir, loss, 'high')
        if not low_models or not high_models:
            print("  models not found, skipping.")
            continue

        y_pred_low = ensemble_predict(low_models, td['X_test'])
        y_pred_high = ensemble_predict(high_models, td['X_test'])
        y_pred_full = np.concatenate([y_pred_low, y_pred_high], axis=1)
        del low_models, high_models
        y_pred_shuffled = y_pred_full[rng.permutation(n_samples)]

        low_uib_emd, low_region_emd, high_uib_emd, high_region_emd = [], [], [], []
        low_uib_jsd, low_region_jsd, high_uib_jsd, high_region_jsd = [], [], [], []
        band_emd = {b: [] for b in UIB_WINDOWS}
        band_jsd = {b: [] for b in UIB_WINDOWS}
        f1c_real = {b: [] for b in UIB_WINDOWS}
        f1u_real = {b: [] for b in UIB_WINDOWS}
        f1c_rand = {b: [] for b in UIB_WINDOWS}
        f1u_rand = {b: [] for b in UIB_WINDOWS}
        category_counts = {b: Counter() for b in UIB_WINDOWS}

        for i in range(n_samples):
            yt, yp, yp_r = y_test_full[i], y_pred_full[i], y_pred_shuffled[i]

            le, lbe = compute_intensity_weighted_uib_metric(yt, yp, freq_axis_full, UIB_WINDOWS, compute_emd_mean, LOW_UIB_BANDS)
            low_uib_emd.append(le)
            he, hbe = compute_intensity_weighted_uib_metric(yt, yp, freq_axis_full, UIB_WINDOWS, compute_emd_mean, HIGH_UIB_BANDS)
            high_uib_emd.append(he)
            for b in LOW_UIB_BANDS:
                band_emd[b].append(lbe[b])
            band_emd['3.3'].append(hbe['3.3'])
            low_region_emd.append(compute_region_metric(yt, yp, freq_axis_full, low_mask, compute_emd_mean))
            high_region_emd.append(compute_region_metric(yt, yp, freq_axis_full, high_mask, compute_emd_mean))

            lj, lbj = compute_intensity_weighted_uib_metric(yt, yp, freq_axis_full, UIB_WINDOWS, compute_jsd_mean, LOW_UIB_BANDS)
            low_uib_jsd.append(lj)
            hj, hbj = compute_intensity_weighted_uib_metric(yt, yp, freq_axis_full, UIB_WINDOWS, compute_jsd_mean, HIGH_UIB_BANDS)
            high_uib_jsd.append(hj)
            for b in LOW_UIB_BANDS:
                band_jsd[b].append(lbj[b])
            band_jsd['3.3'].append(hbj['3.3'])
            low_region_jsd.append(compute_region_metric(yt, yp, freq_axis_full, low_mask, compute_jsd_mean))
            high_region_jsd.append(compute_region_metric(yt, yp, freq_axis_full, high_mask, compute_jsd_mean))

            yt_norm = yt / (np.sum(yt) + 1e-12)
            yp_norm = yp / (np.sum(yp) + 1e-12)
            ypr_norm = yp_r / (np.sum(yp_r) + 1e-12)
            for band, win in UIB_WINDOWS.items():
                mask = (freq_axis_full >= win['center_cm'] - win['half_width']) & (freq_axis_full <= win['center_cm'] + win['half_width'])
                region_max = low_maxima[i] if BAND_REGION[band] == 'low' else high_maxima[i]
                true_pos = band_peak_positions(yt_norm[mask], freq_axis_full[mask], region_max)
                pred_pos = band_peak_positions(yp_norm[mask], freq_axis_full[mask], region_max)
                pred_pos_r = band_peak_positions(ypr_norm[mask], freq_axis_full[mask], region_max)

                f1c_real[band].append(compute_f1(true_pos, pred_pos, win['tolerance'], conditional=True))
                f1u_real[band].append(compute_f1(true_pos, pred_pos, win['tolerance'], conditional=False))
                f1c_rand[band].append(compute_f1(true_pos, pred_pos_r, win['tolerance'], conditional=True))
                f1u_rand[band].append(compute_f1(true_pos, pred_pos_r, win['tolerance'], conditional=False))
                category_counts[band][classify_peaks(true_pos, pred_pos)] += 1

        uib_region_rows.append({
            'Loss': loss,
            'low_uib_emd': np.mean(low_uib_emd), 'low_uib_emd_std': np.std(low_uib_emd), 'low_uib_emd_sem': stats.sem(low_uib_emd),
            'low_region_emd': np.mean(low_region_emd), 'low_region_emd_std': np.std(low_region_emd), 'low_region_emd_sem': stats.sem(low_region_emd),
            'high_uib_emd': np.mean(high_uib_emd), 'high_uib_emd_std': np.std(high_uib_emd), 'high_uib_emd_sem': stats.sem(high_uib_emd),
            'high_region_emd': np.mean(high_region_emd), 'high_region_emd_std': np.std(high_region_emd), 'high_region_emd_sem': stats.sem(high_region_emd),
            'low_uib_jsd': np.mean(low_uib_jsd), 'low_uib_jsd_std': np.std(low_uib_jsd), 'low_uib_jsd_sem': stats.sem(low_uib_jsd),
            'low_region_jsd': np.mean(low_region_jsd), 'low_region_jsd_std': np.std(low_region_jsd), 'low_region_jsd_sem': stats.sem(low_region_jsd),
            'high_uib_jsd': np.mean(high_uib_jsd), 'high_uib_jsd_std': np.std(high_uib_jsd), 'high_uib_jsd_sem': stats.sem(high_uib_jsd),
            'high_region_jsd': np.mean(high_region_jsd), 'high_region_jsd_std': np.std(high_region_jsd), 'high_region_jsd_sem': stats.sem(high_region_jsd),
        })

        for band in UIB_WINDOWS:
            band_rows.append({
                'Loss': loss, 'Band': band,
                'emd_mean': np.mean(band_emd[band]), 'emd_std': np.std(band_emd[band]), 'emd_sem': stats.sem(band_emd[band]),
                'jsd_mean': np.mean(band_jsd[band]), 'jsd_std': np.std(band_jsd[band]), 'jsd_sem': stats.sem(band_jsd[band]),
            })
            f1_rows.append({
                'Loss': loss, 'Band': band,
                'f1_conditional_real': np.nanmean(f1c_real[band]), 'f1_conditional_real_n_valid': int(np.sum(~np.isnan(f1c_real[band]))),
                'f1_unconditional_real': np.mean(f1u_real[band]),
                'f1_conditional_random': np.nanmean(f1c_rand[band]), 'f1_conditional_random_n_valid': int(np.sum(~np.isnan(f1c_rand[band]))),
                'f1_unconditional_random': np.mean(f1u_rand[band]),
            })
            total = sum(category_counts[band].values())
            row = {'Loss': loss, 'Band': band, 'n_samples': total}
            for cat in CATEGORIES:
                cnt = category_counts[band].get(cat, 0)
                row[f'{cat}_count'] = cnt
                row[f'{cat}_frac'] = cnt / total if total else np.nan
            category_rows.append(row)

        del y_pred_full, y_pred_shuffled

    df_uib_region = pd.DataFrame(uib_region_rows)
    df_band = pd.DataFrame(band_rows)
    df_f1 = pd.DataFrame(f1_rows)
    df_category = pd.DataFrame(category_rows)

    df_uib_region.to_csv(os.path.join(args.output_dir, 'uib_region_metrics.csv'), index=False)
    df_band.to_csv(os.path.join(args.output_dir, 'band_metrics.csv'), index=False)
    df_f1.to_csv(os.path.join(args.output_dir, 'f1_results.csv'), index=False)
    df_category.to_csv(os.path.join(args.output_dir, 'peak_categories.csv'), index=False)
    print(f"\nSaved uib_region_metrics.csv, band_metrics.csv, f1_results.csv, peak_categories.csv to {args.output_dir}")

    if df_band.empty:
        return

    def heatmap(df, value_col, title, cmap, vmin=None, vmax=None):
        pivot = df.pivot(index='Loss', columns='Band', values=value_col)
        fig, ax = plt.subplots(figsize=(10, max(4, len(pivot) * 0.4)))
        sns.heatmap(pivot, annot=True, fmt='.3f', cmap=cmap, ax=ax, vmin=vmin, vmax=vmax, linewidths=0.5)
        ax.set_title(title, fontsize=13, fontweight='bold')
        plt.tight_layout()
        plt.show()

    heatmap(df_band, 'emd_mean', 'EMD by loss / band', 'RdYlGn_r')
    heatmap(df_band, 'jsd_mean', 'JSD by loss / band', 'RdYlGn_r')
    heatmap(df_f1, 'f1_conditional_real', 'Conditional F1 (TN=NaN) by loss / band', 'RdYlGn', 0, 1)
    heatmap(df_f1, 'f1_unconditional_real', 'Unconditional F1 (TN=1.0) by loss / band', 'RdYlGn', 0, 1)

    bands = list(UIB_WINDOWS)
    fig, axes = plt.subplots(1, len(bands), figsize=(4 * len(bands), 5), sharey=True)
    colors = COLORS
    for ax, band in zip(axes, bands):
        sub = df_category[df_category['Band'] == band].set_index('Loss')
        frac_cols = [f'{c}_frac' for c in CATEGORIES]
        sub[frac_cols].plot(kind='bar', stacked=True, ax=ax, color=[colors[c] for c in CATEGORIES], legend=False)
        ax.set_title(f'{band} \u03bcm')
        ax.set_xlabel('')
    axes[-1].legend(CATEGORIES, bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
    plt.suptitle('Peak-presence category breakdown', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
