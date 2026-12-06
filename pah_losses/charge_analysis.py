#!/usr/bin/env python3
"""
Charge-stratified analysis: 6.2/11.2 ionization ratio and 8.6um missed-detection
classification, broken down by molecule charge state and ratio bin.

Data-only: saves CSVs, no plots (not even displayed).

Usage
-----
python charge_analysis.py --split-npz data/split.npz --models-dir results/best_seed_models --output-dir results/reports
"""
import argparse
import os
import gc

import numpy as np
import pandas as pd

from common import (
    load_test_data, load_ensemble_models, ensemble_predict, freq_axis_full,
    extract_charge, integrate_band, ratio_bin, band_peak_positions, classify_8_6,
)

DEFAULT_LOSSES = ['JSD', 'EMD', 'EMD_SAM', 'EMD_Cosine', 'Cosine_Smoothness']

RATIO_BANDS = {
    '6.2':  {'center_cm': 1614.0, 'half_width': 70.0, 'tolerance': 15.0},
    '8.6':  {'center_cm': 1163.0, 'half_width': 40.0, 'tolerance': 15.0},
    '11.2': {'center_cm': 893.0,  'half_width': 35.0, 'tolerance': 15.0},
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--split-npz', required=True)
    p.add_argument('--models-dir', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--losses', nargs='+', default=DEFAULT_LOSSES)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading test data from {args.split_npz} ...")
    td = load_test_data(args.split_npz)
    X_test, y_test_full, n_samples = td['X_test'], td['y_test_full'], td['n_samples']
    low_maxima = td['low_maxima']
    charge_names = extract_charge(X_test)

    records = []
    for loss in args.losses:
        print(f"Processing: {loss}")
        low_models = load_ensemble_models(args.models_dir, loss, 'low')
        high_models = load_ensemble_models(args.models_dir, loss, 'high')
        if not low_models or not high_models:
            print("  models not found, skipping.")
            continue

        y_pred_low = ensemble_predict(low_models, X_test)
        y_pred_high = ensemble_predict(high_models, X_test)
        y_pred_full = np.concatenate([y_pred_low, y_pred_high], axis=1)
        del low_models, high_models

        for i in range(n_samples):
            spec = y_pred_full[i]

            I6 = integrate_band(spec, freq_axis_full, RATIO_BANDS['6.2']['center_cm'], RATIO_BANDS['6.2']['half_width'])
            I11 = integrate_band(spec, freq_axis_full, RATIO_BANDS['11.2']['center_cm'], RATIO_BANDS['11.2']['half_width'])
            ratio = I6 / I11 if I11 > 0 else np.nan

            yt_norm = y_test_full[i] / (np.sum(y_test_full[i]) + 1e-12)
            yp_norm = spec / (np.sum(spec) + 1e-12)
            win = RATIO_BANDS['8.6']
            mask = (freq_axis_full >= win['center_cm'] - win['half_width']) & (freq_axis_full <= win['center_cm'] + win['half_width'])
            true_pos = band_peak_positions(yt_norm[mask], freq_axis_full[mask], low_maxima[i])
            pred_pos = band_peak_positions(yp_norm[mask], freq_axis_full[mask], low_maxima[i])
            classification = classify_8_6(true_pos, pred_pos)

            records.append({
                'Loss': loss, 'sample_idx': i, 'charge': charge_names[i],
                'ratio_6.2_11.2': ratio, 'classification_8.6': classification,
            })

        del y_pred_full
        gc.collect()

    df = pd.DataFrame(records)
    df.to_csv(os.path.join(args.output_dir, 'per_sample_charge_metrics.csv'), index=False)

    df['ratio_bin'] = df['ratio_6.2_11.2'].apply(ratio_bin)
    df['is_missed'] = df['classification_8.6'] == 'missed_detection'
    summary = df.groupby(['Loss', 'charge', 'ratio_bin']).agg(
        total=('is_missed', 'count'), missed=('is_missed', 'sum'), missed_frac=('is_missed', 'mean'),
    ).reset_index()
    summary.to_csv(os.path.join(args.output_dir, 'charge_ratio_bin_summary.csv'), index=False)

    print(f"\nSaved per_sample_charge_metrics.csv ({len(df)} rows) and charge_ratio_bin_summary.csv to {args.output_dir}")


if __name__ == '__main__':
    main()
