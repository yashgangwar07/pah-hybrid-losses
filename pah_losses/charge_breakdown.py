#!/usr/bin/env python3
"""
Charge-stratified band detection and band-ratio bias, inference only.

For every loss and every charge state this reports, at each UIB band, the
counts behind conditional F1 (TP / FN / FP / TN), the band-presence score
D = TP/(TP+FN+FP), the placement quality Q (mean peak-matching F1 over spectra
where truth and prediction both have the band), recall, false-presence rate
and conditional F1 = D*Q. Peak detection follows evaluate_metrics.py exactly.

It also reports, per loss and charge state, how well the predicted spectra
reproduce the within-low-region band ratios used as ionization and edge
diagnostics (6.2/11.2, 7.7/11.2, 8.6/11.2, 11.2/12.7): the median true and
predicted ratio, the median log10(predicted/true), the fraction of spectra
for which the predicted ratio is undefined although the true one is defined,
and the Spearman correlation between true and predicted ratios, both over all
spectra and over the spectra in which both bands are detected in the truth.

An optional CSV with columns uid,group (for example a PAH/PANH flag) adds a
second stratification; uids are matched against uids_test in the split file.

Usage
-----
python charge_breakdown.py --split-npz data/split.npz --models-dir results/best_seed_models --output-dir results/reports
python charge_breakdown.py ... --groups-csv data/panh_flags.csv
"""
import argparse
import gc
import os

import numpy as np
import pandas as pd
from scipy import stats
from common import (
    UIB_WINDOWS, BAND_REGION, freq_axis_full,
    load_test_data, load_ensemble_models, ensemble_predict, discover_losses,
    extract_charge, integrate_band, band_peak_positions, compute_f1, classify_peaks,
)

RATIOS = [('6.2', '11.2'), ('7.7', '11.2'), ('8.6', '11.2'), ('11.2', '12.7')]
CATEGORY_TO_COUNT = {'both_have_peaks': 'TP', 'missed_detection': 'FN',
                     'hallucination': 'FP', 'correct_absence': 'TN'}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--split-npz', required=True)
    p.add_argument('--models-dir', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--losses', nargs='+', default=None,
                   help="Default: every loss with a {loss}_low_seed0.keras file in --models-dir.")
    p.add_argument('--groups-csv', default=None, help="Optional CSV with columns uid,group.")
    p.add_argument('--detection-normalization', choices=['two_half_total', 'stored'], default='two_half_total',
                   help="two_half_total reproduces evaluate_metrics.py; stored reproduces the sweep scripts.")
    p.add_argument('--prominence-ratio', type=float, default=0.1)
    return p.parse_args()


def detection_view(spectrum, mode):
    if mode == 'stored':
        return spectrum
    return spectrum / (np.sum(spectrum) + 1e-12)


def window_mask(band):
    win = UIB_WINDOWS[band]
    return (freq_axis_full >= win['center_cm'] - win['half_width']) & (freq_axis_full <= win['center_cm'] + win['half_width'])


def band_intensity(spectrum, band):
    win = UIB_WINDOWS[band]
    return integrate_band(spectrum, freq_axis_full, win['center_cm'], win['half_width'])


def detection_records(loss, y_true, y_pred, low_max, high_max, strata, mode, prominence):
    masks = {b: window_mask(b) for b in UIB_WINDOWS}
    rows = []
    for i in range(y_true.shape[0]):
        yt = detection_view(y_true[i], mode)
        yp = detection_view(y_pred[i], mode)
        for band, win in UIB_WINDOWS.items():
            m = masks[band]
            region_max = low_max[i] if BAND_REGION[band] == 'low' else high_max[i]
            tp = band_peak_positions(yt[m], freq_axis_full[m], region_max, prominence)
            pp = band_peak_positions(yp[m], freq_axis_full[m], region_max, prominence)
            rows.append({'Loss': loss, 'sample_idx': i, 'band': band, **{k: v[i] for k, v in strata.items()},
                         'category': CATEGORY_TO_COUNT[classify_peaks(tp, pp)],
                         'F1_cond': compute_f1(tp, pp, win['tolerance'], conditional=True)})
    return rows


def summarize_detection(df, keys):
    out = []
    for key, g in df.groupby(keys, sort=False):
        c = g['category'].value_counts()
        TP, FN, FP, TN = (int(c.get(k, 0)) for k in ('TP', 'FN', 'FP', 'TN'))
        Q = float(g.loc[g['category'] == 'TP', 'F1_cond'].mean()) if TP else np.nan
        D = TP / (TP + FN + FP) if (TP + FN + FP) else np.nan
        out.append({**dict(zip(keys, key if isinstance(key, tuple) else (key,))),
                    'n': len(g), 'TP': TP, 'FN': FN, 'FP': FP, 'TN': TN,
                    'D': D, 'Q': Q, 'F1_cond': D * Q if TP else (0.0 if (FN + FP) else np.nan),
                    'recall': TP / (TP + FN) if (TP + FN) else np.nan,
                    'false_presence_rate': FP / (FP + TN) if (FP + TN) else np.nan,
                    'F1_cond_check': float(np.nanmean(g['F1_cond'])) if (TP + FN + FP) else np.nan})
    return pd.DataFrame(out)


def ratio_records(loss, y_true, y_pred, strata, true_present):
    rows = []
    for i in range(y_true.shape[0]):
        it = {b: band_intensity(y_true[i], b) for b in UIB_WINDOWS}
        ip = {b: band_intensity(y_pred[i], b) for b in UIB_WINDOWS}
        for num, den in RATIOS:
            rt = it[num] / it[den] if it[den] > 0 else np.nan
            rp = ip[num] / ip[den] if ip[den] > 0 else np.nan
            rows.append({'Loss': loss, 'sample_idx': i, **{k: v[i] for k, v in strata.items()},
                         'ratio': f'{num}/{den}', 'true': rt, 'pred': rp,
                         'both_bands_present_in_truth': (i, num) in true_present and (i, den) in true_present})
    return rows


def summarize_ratios(df, keys):
    out = []
    for subset in ('all', 'both_bands_present_in_truth'):
        frame = df if subset == 'all' else df[df['both_bands_present_in_truth']]
        part = summarize_ratio_subset(frame, keys)
        part.insert(len(keys), 'subset', subset)
        out.append(part)
    return pd.concat(out, ignore_index=True)


def summarize_ratio_subset(df, keys):
    out = []
    for key, g in df.groupby(keys, sort=False):
        defined = g['true'].notna() & np.isfinite(g['true'])
        both = defined & g['pred'].notna() & (g['true'] > 0) & (g['pred'] > 0)
        rho = stats.spearmanr(g.loc[both, 'true'], g.loc[both, 'pred']).correlation if both.sum() > 2 else np.nan
        out.append({**dict(zip(keys, key if isinstance(key, tuple) else (key,))),
                    'n_true_defined': int(defined.sum()),
                    'median_true': float(g.loc[defined, 'true'].median()) if defined.any() else np.nan,
                    'median_pred': float(g.loc[defined & g['pred'].notna(), 'pred'].median()) if defined.any() else np.nan,
                    'median_log10_pred_over_true': float(np.median(np.log10(g.loc[both, 'pred'] / g.loc[both, 'true']))) if both.any() else np.nan,
                    'frac_pred_undefined_when_true_defined': float((defined & g['pred'].isna()).sum() / defined.sum()) if defined.any() else np.nan,
                    'spearman_true_vs_pred': rho})
    return pd.DataFrame(out)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading test data from {args.split_npz} ...")
    td = load_test_data(args.split_npz)
    X_test, y_true = td['X_test'], td['y_test_full']
    strata = {'charge': np.array(extract_charge(X_test))}
    if args.groups_csv:
        if td['uids_test'] is None:
            raise SystemExit("--groups-csv needs uids_test in the split file.")
        groups = pd.read_csv(args.groups_csv).astype({'uid': str}).set_index('uid')['group']
        strata['group'] = np.array([groups.get(str(u), 'unknown') for u in td['uids_test']])

    losses = args.losses or discover_losses(args.models_dir)
    det_rows, ratio_rows = [], []
    for loss in losses:
        low = load_ensemble_models(args.models_dir, loss, 'low')
        high = load_ensemble_models(args.models_dir, loss, 'high')
        if not low or not high:
            print(f"  {loss}: models not found, skipping.")
            continue
        print(f"  {loss}: {len(low)} low / {len(high)} high models")
        y_pred = np.concatenate([ensemble_predict(low, X_test), ensemble_predict(high, X_test)], axis=1)
        del low, high
        new_det = detection_records(loss, y_true, y_pred, td['low_maxima'], td['high_maxima'], strata,
                                    args.detection_normalization, args.prominence_ratio)
        true_present = {(r['sample_idx'], r['band']) for r in new_det if r['category'] in ('TP', 'FN')}
        det_rows += new_det
        ratio_rows += ratio_records(loss, y_true, y_pred, strata, true_present)
        del y_pred
        gc.collect()

    det = pd.DataFrame(det_rows)
    rat = pd.DataFrame(ratio_rows)
    det.to_csv(os.path.join(args.output_dir, 'charge_detection_per_sample.csv'), index=False)
    rat.to_csv(os.path.join(args.output_dir, 'charge_ratio_per_sample.csv'), index=False)

    outputs = {'detection_by_loss_band.csv': summarize_detection(det, ['Loss', 'band']),
               'detection_by_loss_charge_band.csv': summarize_detection(det, ['Loss', 'charge', 'band']),
               'ratio_bias_by_loss.csv': summarize_ratios(rat, ['Loss', 'ratio']),
               'ratio_bias_by_loss_charge.csv': summarize_ratios(rat, ['Loss', 'charge', 'ratio'])}
    if 'group' in strata:
        outputs['detection_by_loss_group_band.csv'] = summarize_detection(det, ['Loss', 'group', 'band'])
        outputs['ratio_bias_by_loss_group.csv'] = summarize_ratios(rat, ['Loss', 'group', 'ratio'])
    for name, frame in outputs.items():
        frame.to_csv(os.path.join(args.output_dir, name), index=False)

    composition = pd.Series(strata['charge']).value_counts().rename_axis('charge').reset_index(name='n_test')
    composition.to_csv(os.path.join(args.output_dir, 'test_composition_by_charge.csv'), index=False)

    check = outputs['detection_by_loss_band.csv']
    err = float(np.nanmax(np.abs(check['F1_cond'] - check['F1_cond_check']))) if len(check) else np.nan
    print(f"\nTest composition by charge:\n{composition.to_string(index=False)}")
    print(f"F1_cond = D x Q reconstruction, max |error|: {err:.2e}")
    print(f"Saved {len(outputs) + 3} CSVs to {args.output_dir}")


if __name__ == '__main__':
    main()
