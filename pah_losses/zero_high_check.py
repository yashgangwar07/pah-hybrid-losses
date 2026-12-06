#!/usr/bin/env python3
"""
================================================================================
DO THE RESULTS SURVIVE WITHOUT THE ALL-ZERO HIGH-HALF SPECTRA?
================================================================================
810 spectra (124 in the test set) have no intensity above 1966 cm^-1. For them
the evaluation behaves differently from the rest, in three ways:

  3.3 um detection   the true high-half maximum is zero, so the prominence
                     threshold collapses to its 1e-6 floor and almost any
                     wiggle in the predicted window counts as a hallucinated
                     peak.
  low-band detection the true spectrum is divided by a total of 1 rather than
                     2, while the prediction is still divided by about 2, so
                     the effective threshold is 10 per cent for the truth and
                     20 per cent for the prediction, which favours misses.
  high-region error  the true high half is all zero, so JSD and Hellinger take
                     near-constant values for every loss.

This script reruns the paper's evaluation exactly (same functions, same
3-seed ensembles, same windows and tolerances) on all 1515 test
spectra and on the subset whose high half is not empty, and prints whether
each headline result holds on both. Inference only; nothing is trained.

python zero_high_check.py --split-npz data/split.npz --models-dir results/best_seed_models --output-dir results/zero_high_check
================================================================================
"""

import os

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

import gc
import warnings

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.signal import find_peaks

warnings.filterwarnings('ignore')


SPLIT_NPZ = "data/split.npz"
MODELS_DIR = "results/best_seed_models"
RESULTS_DIR = "results/zero_high_check"

N_SEEDS = 3
BATCH_SIZE = 512
BASELINE_JSD = 'JSD'
BASELINE_EMD = 'EMD'
EMD_HYBRIDS_33 = ['EMD_SAM', 'EMD_Cosine', 'EMD_PeakPreservation']

BIN_WIDTH = 11.81
LOW_BINS = 166
HIGH_BINS = 144
LOW_SPLIT = 1966.37

UIB_WINDOWS = {
    '3.3':  {'center_cm': 3030.0, 'half_width': 60.0, 'tolerance': 15.0},
    '6.2':  {'center_cm': 1614.0, 'half_width': 70.0, 'tolerance': 15.0},
    '7.7':  {'center_cm': 1299.0, 'half_width': 85.0, 'tolerance': 25.0},
    '8.6':  {'center_cm': 1163.0, 'half_width': 40.0, 'tolerance': 15.0},
    '11.2': {'center_cm': 893.0,  'half_width': 35.0, 'tolerance': 15.0},
    '12.7': {'center_cm': 787.0,  'half_width': 70.0, 'tolerance': 15.0},
}
BAND_REGION = {'3.3': 'high', '6.2': 'low', '7.7': 'low',
               '8.6': 'low', '11.2': 'low', '12.7': 'low'}
LOW_BANDS = ['6.2', '7.7', '8.6', '11.2', '12.7']

freq_axis_full = np.concatenate([np.arange(LOW_BINS) * BIN_WIDTH,
                                 LOW_SPLIT + np.arange(HIGH_BINS) * BIN_WIDTH])


def _normalize_output(x):
    return x / (tf.reduce_sum(x, axis=1, keepdims=True) + 2e-6)


def find_peaks_region(signal, region_max, prominence_ratio=0.1):
    if len(signal) == 0 or np.max(signal) == 0:
        return np.array([])
    prominence = max(prominence_ratio * region_max, 1e-6)
    peaks, _ = find_peaks(signal, prominence=prominence)
    return peaks


def compute_f1_conditional(true_pos, pred_pos, tolerance):
    n_true, n_pred = len(true_pos), len(pred_pos)
    if n_true == 0 and n_pred == 0:
        return np.nan
    if n_true == 0 or n_pred == 0:
        return 0.0
    matches, matched = 0, set()
    for t in true_pos:
        dist = np.abs(pred_pos - t)
        for idx in np.argsort(dist):
            if idx not in matched and dist[idx] <= tolerance:
                matches += 1
                matched.add(idx)
                break
    precision, recall = matches / n_pred, matches / n_true
    return 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0


def compute_emd_mean(y_true, y_pred):
    return float(np.mean(np.abs(np.cumsum(y_true) - np.cumsum(y_pred))))


def compute_jsd_mean(y_true, y_pred):
    eps = 1e-8
    a, b = np.clip(y_true, eps, 1.0), np.clip(y_pred, eps, 1.0)
    m = 0.5 * (a + b)
    return float(0.5 * (np.sum(a * np.log(a / (m + eps) + eps)) + np.sum(b * np.log(b / (m + eps) + eps))))


def compute_hd(y_true, y_pred):
    return float(np.sqrt(0.5 * np.sum((np.sqrt(np.clip(y_true, 0, None)) - np.sqrt(np.clip(y_pred, 0, None))) ** 2)))


def banner(text):
    print("\n" + "=" * 80)
    print(text)
    print("=" * 80)


def load_ensemble(loss, freq):
    tf.keras.utils.get_custom_objects()['_normalize_output'] = _normalize_output
    models = []
    for seed in range(N_SEEDS):
        for pattern in (f"{loss}_{freq}_seed{seed}.keras", f"{loss}_base_{freq}_seed{seed}.keras",
                        f"{loss}_config_{freq}_seed{seed}.keras"):
            path = os.path.join(MODELS_DIR, pattern)
            if os.path.exists(path):
                try:
                    models.append(tf.keras.models.load_model(path, compile=False))
                except Exception:
                    models.append(tf.keras.models.load_model(path, compile=False, safe_mode=False))
                break
    return models


def summarize(df, subset_mask, label):
    sub = df[df.sample_idx.isin(np.where(subset_mask)[0])]
    rows = []
    for (loss, band), g in sub.groupby(['Loss', 'band']):
        vals = g.f1.values
        valid = vals[~np.isnan(vals)]
        rows.append({'subset': label, 'Loss': loss, 'band': band,
                     'F1_cond': float(np.mean(valid)) if len(valid) else np.nan,
                     'SE': float(np.std(valid, ddof=1) / np.sqrt(len(valid))) if len(valid) > 1 else np.nan,
                     'n_valid': len(valid),
                     'missed': int((g.category == 'missed').sum()),
                     'hallucinated': int((g.category == 'hallucinated').sum())})
    return pd.DataFrame(rows)


def z_vs(summary, loss_a, loss_b, band):
    a = summary[(summary.Loss == loss_a) & (summary.band == band)]
    b = summary[(summary.Loss == loss_b) & (summary.band == band)]
    if a.empty or b.empty:
        return np.nan, np.nan, np.nan
    fa, fb = a.F1_cond.item(), b.F1_cond.item()
    return fa, fb, (fa - fb) / np.hypot(a.SE.item(), b.SE.item())


def parse_args():
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--split-npz', default=SPLIT_NPZ)
    p.add_argument('--models-dir', default=MODELS_DIR)
    p.add_argument('--output-dir', default=RESULTS_DIR)
    return p.parse_args()


def main():
    global SPLIT_NPZ, MODELS_DIR, RESULTS_DIR
    args = parse_args()
    SPLIT_NPZ, MODELS_DIR, RESULTS_DIR = args.split_npz, args.models_dir, args.output_dir
    os.makedirs(RESULTS_DIR, exist_ok=True)
    banner("DO THE RESULTS SURVIVE WITHOUT THE ALL-ZERO HIGH-HALF SPECTRA?")

    data = np.load(SPLIT_NPZ, allow_pickle=True)
    X_test = data['X_test']
    y_low = data['y_test_low'] if 'y_test_low' in data.files else data['Y_test_low']
    y_high = data['y_test_high'] if 'y_test_high' in data.files else data['Y_test_high']
    y_full = np.concatenate([y_low, y_high], axis=1)
    n = X_test.shape[0]
    low_max = y_low.max(axis=1)
    high_max = y_high.max(axis=1)
    nonzero = y_high.sum(axis=1) > 1e-9
    print(f"Test spectra: {n}    with an all-zero high half: {int((~nonzero).sum())}"
          f"    kept in the subset: {int(nonzero.sum())}")

    losses = sorted({f.split('_low_seed0')[0] for f in os.listdir(MODELS_DIR)
                     if f.endswith('.keras') and '_low_seed0' in f})
    print(f"Losses found: {len(losses)}")

    masks = {b: (freq_axis_full >= w['center_cm'] - w['half_width'])
                & (freq_axis_full <= w['center_cm'] + w['half_width'])
             for b, w in UIB_WINDOWS.items()}

    det_rows, region_rows = [], []
    for loss in losses:
        low_models, high_models = load_ensemble(loss, 'low'), load_ensemble(loss, 'high')
        if not low_models or not high_models:
            print(f"  {loss}: models missing, skipping")
            continue
        p_low = np.mean([m.predict(X_test, batch_size=BATCH_SIZE, verbose=0) for m in low_models], axis=0)
        p_high = np.mean([m.predict(X_test, batch_size=BATCH_SIZE, verbose=0) for m in high_models], axis=0)
        p_full = np.concatenate([p_low, p_high], axis=1)
        print(f"  {loss:22s} {len(low_models)} low / {len(high_models)} high models")

        for i in range(n):
            yt = y_full[i] / (np.sum(y_full[i]) + 1e-12)
            yp = p_full[i] / (np.sum(p_full[i]) + 1e-12)
            for band, w in UIB_WINDOWS.items():
                m = masks[band]
                rmax = high_max[i] if BAND_REGION[band] == 'high' else low_max[i]
                tp = find_peaks_region(yt[m], rmax)
                pp = find_peaks_region(yp[m], rmax)
                true_pos = freq_axis_full[m][tp] if len(tp) else np.array([])
                pred_pos = freq_axis_full[m][pp] if len(pp) else np.array([])
                if len(true_pos) and not len(pred_pos):
                    cat = 'missed'
                elif len(pred_pos) and not len(true_pos):
                    cat = 'hallucinated'
                elif len(true_pos):
                    cat = 'both'
                else:
                    cat = 'neither'
                det_rows.append({'Loss': loss, 'sample_idx': i, 'band': band, 'category': cat,
                                 'f1': compute_f1_conditional(true_pos, pred_pos, w['tolerance']),
                                 'zero_high': not nonzero[i]})
            th = y_high[i] / (np.sum(y_high[i]) + 1e-12)
            ph = p_high[i] / (np.sum(p_high[i]) + 1e-12)
            region_rows.append({'Loss': loss, 'sample_idx': i, 'zero_high': not nonzero[i],
                                'JSD': compute_jsd_mean(th, ph), 'EMD': compute_emd_mean(th, ph),
                                'HD': compute_hd(th, ph)})
        del low_models, high_models, p_low, p_high, p_full
        tf.keras.backend.clear_session()
        gc.collect()

    det = pd.DataFrame(det_rows)
    reg = pd.DataFrame(region_rows)
    det.to_csv(os.path.join(RESULTS_DIR, "detection_per_spectrum.csv"), index=False)
    reg.to_csv(os.path.join(RESULTS_DIR, "high_region_per_spectrum.csv"), index=False)

    s_all = summarize(det, np.ones(n, bool), 'all')
    s_nz = summarize(det, nonzero, 'nonzero_high')
    summary = pd.concat([s_all, s_nz], ignore_index=True)
    summary.to_csv(os.path.join(RESULTS_DIR, "detection_summary.csv"), index=False)

    banner("1. 3.3 um: HALLUCINATIONS THAT FALL ON ALL-ZERO HIGH-HALF SPECTRA")
    h33 = det[(det.band == '3.3') & (det.category == 'hallucinated')]
    tab = h33.groupby('Loss').zero_high.agg(total='size', on_zero_high='sum')
    tab['share_on_zero_high'] = (tab.on_zero_high / tab.total).round(2)
    print(tab.to_string())

    banner("2. 3.3 um: EMD HYBRIDS AGAINST BASELINE JSD (conditional F1, z)")
    for label, s in ((f'all {n}', s_all), (f'non-zero high half ({int(nonzero.sum())})', s_nz)):
        print(f"\n  {label}")
        for loss in EMD_HYBRIDS_33 + [BASELINE_EMD]:
            fa, fb, z = z_vs(s, loss, BASELINE_JSD, '3.3')
            print(f"    {loss:22s} F1 {fa:.3f}  vs JSD {fb:.3f}   z = {z:+.2f}")

    banner("3. LOW BANDS: BASELINE JSD AGAINST BASELINE EMD (conditional F1, z)")
    print("  band     all: JSD   EMD     z      |  non-zero: JSD   EMD     z")
    for band in LOW_BANDS:
        a = z_vs(s_all, BASELINE_JSD, BASELINE_EMD, band)
        b = z_vs(s_nz, BASELINE_JSD, BASELINE_EMD, band)
        print(f"  {band:>5s}   {a[0]:.3f}  {a[1]:.3f}  {a[2]:+6.2f}  |  {b[0]:.3f}  {b[1]:.3f}  {b[2]:+6.2f}")

    banner("4. LOW BANDS: MISSES AGAINST HALLUCINATIONS, SUMMED OVER ALL LOSSES")
    for label, s in (('all', s_all), ('non-zero high half', s_nz)):
        lb = s[s.band.isin(LOW_BANDS)]
        print(f"  {label:20s} missed {lb.missed.sum():6d}   hallucinated {lb.hallucinated.sum():6d}"
              f"   ratio {lb.missed.sum() / max(lb.hallucinated.sum(), 1):.1f} : 1")
    lb_zero = det[det.band.isin(LOW_BANDS) & det.zero_high]
    print(f"\n  on the all-zero high-half spectra alone: missed {(lb_zero.category == 'missed').sum()}"
          f"   hallucinated {(lb_zero.category == 'hallucinated').sum()}")

    banner("5. HIGH-REGION ERROR (mean over spectra)")
    rows = []
    for loss, g in reg.groupby('Loss'):
        r = {'Loss': loss}
        for metric in ('JSD', 'EMD', 'HD'):
            r[f'{metric}_all'] = g[metric].mean()
            r[f'{metric}_nonzero'] = g.loc[~g.zero_high, metric].mean()
            r[f'{metric}_on_zero'] = g.loc[g.zero_high, metric].mean()
        rows.append(r)
    hr = pd.DataFrame(rows)
    hr.to_csv(os.path.join(RESULTS_DIR, "high_region_summary.csv"), index=False)
    print(hr[['Loss', 'JSD_all', 'JSD_nonzero', 'JSD_on_zero', 'HD_all', 'HD_nonzero',
              'EMD_all', 'EMD_nonzero']].round(4).to_string(index=False))
    for metric in ('JSD', 'HD', 'EMD'):
        rho = hr[f'{metric}_all'].rank().corr(hr[f'{metric}_nonzero'].rank())
        print(f"\n  rank correlation of the {len(hr)} losses, all vs non-zero, {metric}: {rho:.3f}")

    banner("DONE")
    print(f"CSVs written to {RESULTS_DIR}")


if __name__ == '__main__':
    main()
