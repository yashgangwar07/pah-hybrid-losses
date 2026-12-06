#!/usr/bin/env python3
"""
Evaluate every trained model in a directory on EMD, JSD, and HD.

Works across all 13 loss types (the 8 alpha-hybrids and the 5 fixed/pure
losses) and any number of seeds per (loss, alpha, freq) group — it just
ensembles however many seed files it finds, so a group with 1 seed and a
group with 5 seeds are both handled correctly.

Usage
-----
python evaluate.py --models-dir results/models --split-npz data/split.npz --output-dir results/reports
"""
import argparse
import os
from collections import defaultdict

import numpy as np
import pandas as pd

from common import compute_all_metrics, load_model_for_inference, load_split_data, parse_model_filename


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models-dir', required=True)
    p.add_argument('--split-npz', required=True)
    p.add_argument('--output-dir', required=True)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading test data from {args.split_npz} ...")
    data = load_split_data(args.split_npz)
    y_test = data['y_test']

    model_files = [f for f in os.listdir(args.models_dir) if f.endswith('.keras')]
    print(f"Found {len(model_files)} model files in {args.models_dir}")

    groups = defaultdict(list)
    for fname in model_files:
        try:
            info = parse_model_filename(fname)
        except ValueError as e:
            print(f"  skipping unparseable file: {fname} ({e})")
            continue
        key = (info['loss_type'], info['alpha'], info['freq'])
        groups[key].append((info['seed'], fname))

    seed_rows = []
    ensemble_rows = []

    for (loss_type, alpha, freq), seed_files in sorted(groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1]), kv[0][2])):
        seed_files.sort()
        alpha_desc = f", alpha={alpha}" if alpha is not None else ""
        print(f"\nEvaluating {loss_type}{alpha_desc}, freq={freq} -- seeds {[s for s, _ in seed_files]}")

        preds, seeds_used = [], []
        for seed, fname in seed_files:
            model = load_model_for_inference(os.path.join(args.models_dir, fname))
            pred = model.predict(data['X_test'], verbose=0)
            metrics = compute_all_metrics(y_test[freq], pred)
            seed_rows.append({'Loss_Type': loss_type, 'Alpha': alpha, 'Frequency': freq, 'Seed': seed, **metrics})
            preds.append(pred)
            seeds_used.append(seed)
            print(f"  seed {seed}: EMD={metrics['EMD']:.4f} JSD={metrics['JSD']:.4f} HD={metrics['HD']:.4f}")

        if not preds:
            continue

        ensemble_pred = np.mean(preds, axis=0)
        ens_metrics = compute_all_metrics(y_test[freq], ensemble_pred)
        per_seed_metrics = [compute_all_metrics(y_test[freq], p) for p in preds]
        stds = {f"{k}_Std": float(np.std([m[k] for m in per_seed_metrics])) for k in ('EMD', 'JSD', 'HD')}

        ensemble_rows.append({
            'Loss_Type': loss_type, 'Alpha': alpha, 'Frequency': freq,
            'Num_Seeds': len(preds), 'Seeds_Used': ','.join(str(s) for s in seeds_used),
            **{f"Ensemble_{k}": v for k, v in ens_metrics.items()}, **stds,
        })
        print(f"  ensemble ({len(preds)} seeds): EMD={ens_metrics['EMD']:.4f} +/- {stds['EMD_Std']:.4f}")

    df_seeds = pd.DataFrame(seed_rows)
    df_ensemble = pd.DataFrame(ensemble_rows)
    df_seeds.to_csv(os.path.join(args.output_dir, 'per_seed_results.csv'), index=False)
    df_ensemble.to_csv(os.path.join(args.output_dir, 'ensemble_results.csv'), index=False)
    print(f"\nSaved per_seed_results.csv ({len(df_seeds)} rows) and ensemble_results.csv ({len(df_ensemble)} rows) to {args.output_dir}")


if __name__ == '__main__':
    main()
