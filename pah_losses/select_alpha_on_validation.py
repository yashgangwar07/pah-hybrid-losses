#!/usr/bin/env python3
"""
Re-select the blending weight alpha on the validation split instead of the
test set, inference only.

Reads the hyperparameter-sweep models ({loss}_a<alpha>_{freq}_seed{N}.keras),
scores every run on the validation and test splits (EMD, JSD, HD per region),
and for each of the eight alpha-hybrids reports the alpha that minimizes
low-region JSD under three rules:

  seed0      the run with seed 0 only, which every alpha has, so the
             comparison is like-for-like whatever the number of seeds;
  mean       the mean of the single-run scores over the available seeds;
  ensemble   the averaged prediction of the available seeds (the rule used
             for the paper's test-set selection).

Each rule is applied on the validation split and on the test split, and the
paper's choice is listed alongside. The validation split is the one used for
early stopping during training: the one stored in the split file, or else the
same deterministic carve-out from the training set that train.py makes.

Usage
-----
python select_alpha_on_validation.py --split-npz data/split.npz --models-dir results/hyperparameter_sweep/models --output-dir results/reports
"""
import argparse
import os
from collections import defaultdict

import numpy as np
import pandas as pd
from common import (
    ALPHA_LOSS_COMPONENTS, compute_all_metrics, load_model_for_inference, load_split_data, parse_model_filename,
)

PAPER_ALPHA = {
    'EMD_SAM': 0.7, 'EMD_Cosine': 0.7, 'EMD_PeakPreservation': 0.7, 'EMD_Smoothness': 0.7,
    'JSD_SAM': 0.3, 'JSD_Cosine': 0.3, 'JSD_PeakPreservation': 0.3, 'JSD_Smoothness': 0.5,
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--split-npz', required=True)
    p.add_argument('--models-dir', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--metric', default='JSD', choices=['JSD', 'EMD', 'HD'])
    p.add_argument('--region', default='low', choices=['low', 'high'])
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    data = load_split_data(args.split_npz)
    splits = {'val': (data['X_val'], data['y_val']), 'test': (data['X_test'], data['y_test'])}
    print(f"Validation spectra: {data['X_val'].shape[0]}; test spectra: {data['X_test'].shape[0]}")

    groups = defaultdict(list)
    for fname in sorted(os.listdir(args.models_dir)):
        if not fname.endswith('.keras'):
            continue
        try:
            info = parse_model_filename(fname)
        except ValueError:
            continue
        if info['loss_type'] in ALPHA_LOSS_COMPONENTS:
            groups[(info['loss_type'], float(info['alpha']), info['freq'])].append((int(info['seed']), fname))

    run_rows, ens_rows = [], []
    for (loss, alpha, freq), runs in sorted(groups.items()):
        preds = {s: [] for s in splits}
        for seed, fname in sorted(runs):
            model = load_model_for_inference(os.path.join(args.models_dir, fname))
            for split, (X, y) in splits.items():
                pred = model.predict(X, verbose=0)
                preds[split].append(pred)
                run_rows.append({'Loss': loss, 'alpha': alpha, 'freq': freq, 'seed': seed, 'split': split,
                                 **compute_all_metrics(y[freq], pred)})
        for split, (X, y) in splits.items():
            ens_rows.append({'Loss': loss, 'alpha': alpha, 'freq': freq, 'split': split, 'n_seeds': len(runs),
                             **compute_all_metrics(y[freq], np.mean(preds[split], axis=0))})
        print(f"  {loss} alpha={alpha} {freq}: {len(runs)} runs")

    runs_df = pd.DataFrame(run_rows)
    ens_df = pd.DataFrame(ens_rows)
    runs_df.to_csv(os.path.join(args.output_dir, 'alpha_sweep_per_run_val_test.csv'), index=False)
    ens_df.to_csv(os.path.join(args.output_dir, 'alpha_sweep_ensemble_val_test.csv'), index=False)

    m, r = args.metric, args.region
    sel_rows = []
    for loss in sorted({k[0] for k in groups}):
        row = {'Loss': loss, 'paper_alpha': PAPER_ALPHA.get(loss)}
        for split in splits:
            base = runs_df[(runs_df.Loss == loss) & (runs_df.freq == r) & (runs_df.split == split)]
            seed0 = base[base.seed == 0].set_index('alpha')[m]
            mean = base.groupby('alpha')[m].mean()
            ens = ens_df[(ens_df.Loss == loss) & (ens_df.freq == r) & (ens_df.split == split)].set_index('alpha')[m]
            for rule, series in (('seed0', seed0), ('mean', mean), ('ensemble', ens)):
                if series.empty:
                    continue
                best = float(series.idxmin())
                ordered = series.sort_values()
                row[f'{split}_{rule}_alpha'] = best
                row[f'{split}_{rule}_margin'] = float(ordered.iloc[1] - ordered.iloc[0]) if len(ordered) > 1 else np.nan
        sel_rows.append(row)
    sel = pd.DataFrame(sel_rows)
    sel.to_csv(os.path.join(args.output_dir, f'alpha_selection_{r}_{m}_val_vs_test.csv'), index=False)

    cols = ['Loss', 'paper_alpha'] + [c for c in sel.columns if c.endswith('_alpha') and c != 'paper_alpha']
    print(f"\nalpha minimizing {r}-region {m}:\n" + sel[cols].to_string(index=False))
    if 'val_seed0_alpha' in sel:
        agree = (sel['val_seed0_alpha'] == sel['paper_alpha']).sum()
        print(f"\nValidation (seed 0, like-for-like) agrees with the paper's alpha for {agree} of {len(sel)} hybrids.")


if __name__ == '__main__':
    main()
