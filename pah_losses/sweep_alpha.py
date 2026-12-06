#!/usr/bin/env python3
"""
Two-phase alpha sweep for the eight primary-auxiliary hybrids.

Phase 1 trains one seed per (loss, alpha, frequency) over the alpha grid.
Phase 2 selects one alpha per loss and trains the remaining seeds at it.

The selection metric is explicit, because the two rules disagree for the
EMD-rooted hybrids:

  primary   each loss is scored on its own primary metric (low-region EMD for
            the EMD-rooted hybrids, low-region JSD for the JSD-rooted ones);
  jsd       every loss is scored on low-region JSD.

Selection is scored on the split given by --selection-split. The published
results selected on 'test'; 'val' is the leakage-free alternative and needs no
retraining when the models already exist, since select_alpha_on_validation.py
rescores them directly.

Usage
-----
python sweep_alpha.py --split-npz data/split.npz --models-dir results/sweep/models --output-dir results/reports
python sweep_alpha.py ... --selection-metric jsd --selection-split val --alphas 0.3 0.5 0.7 --total-seeds 3
"""
import argparse
import os

import numpy as np
import pandas as pd

from common import (
    ALPHA_LOSS_COMPONENTS, EPOCHS, BATCH_SIZE, PATIENCE, LEARNING_RATE,
    compute_all_metrics, load_model_for_inference, load_split_data, model_filename,
)
from train import train_one


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--split-npz', required=True)
    p.add_argument('--models-dir', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--losses', nargs='+', default=list(ALPHA_LOSS_COMPONENTS))
    p.add_argument('--alphas', type=float, nargs='+', default=[0.3, 0.5, 0.7])
    p.add_argument('--total-seeds', type=int, default=3)
    p.add_argument('--selection-metric', choices=['primary', 'jsd'], default='primary')
    p.add_argument('--selection-split', choices=['test', 'val'], default='test')
    p.add_argument('--selection-region', choices=['low', 'high'], default='low')
    p.add_argument('--epochs', type=int, default=EPOCHS)
    p.add_argument('--batch-size', type=int, default=BATCH_SIZE)
    p.add_argument('--patience', type=int, default=PATIENCE)
    p.add_argument('--lr', type=float, default=LEARNING_RATE)
    return p.parse_args()


def metric_for(loss, selection_metric):
    if selection_metric == 'jsd':
        return 'JSD'
    return 'EMD' if loss.startswith('EMD_') else 'JSD'


def score(models_dir, loss, alpha, freq, seed, data, split):
    path = os.path.join(models_dir, model_filename(loss, freq, seed, alpha))
    model = load_model_for_inference(path)
    X = data['X_test'] if split == 'test' else data['X_val']
    y = data['y_test'][freq] if split == 'test' else data['y_val'][freq]
    return compute_all_metrics(y, model.predict(X, verbose=0))


def ensure(models_dir, loss, alpha, seed, freq, data, args):
    path = os.path.join(models_dir, model_filename(loss, freq, seed, alpha))
    if not os.path.exists(path):
        train_one(loss, alpha, seed, freq, data, models_dir,
                  args.epochs, args.batch_size, args.patience, args.lr)


def main():
    args = parse_args()
    os.makedirs(args.models_dir, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)
    data = load_split_data(args.split_npz)

    rows = []
    for loss in args.losses:
        for alpha in args.alphas:
            for freq in ('low', 'high'):
                ensure(args.models_dir, loss, alpha, 0, freq, data, args)
                rows.append({'Loss_Type': loss, 'Alpha': alpha, 'Frequency': freq, 'Seed': 0,
                             **score(args.models_dir, loss, alpha, freq, 0, data, args.selection_split)})
    phase1 = pd.DataFrame(rows)
    phase1.to_csv(os.path.join(args.output_dir, 'phase1_alpha_sweep.csv'), index=False)

    selected = {}
    for loss in args.losses:
        m = metric_for(loss, args.selection_metric)
        sub = phase1[(phase1.Loss_Type == loss) & (phase1.Frequency == args.selection_region)]
        selected[loss] = float(sub.loc[sub[m].idxmin(), 'Alpha'])
        print(f"  {loss:22s} -> alpha = {selected[loss]} (min {args.selection_region}-region {m} on {args.selection_split})")

    for loss, alpha in selected.items():
        for freq in ('low', 'high'):
            for seed in range(1, args.total_seeds):
                ensure(args.models_dir, loss, alpha, seed, freq, data, args)

    final = []
    for loss, alpha in selected.items():
        for freq in ('low', 'high'):
            preds = []
            for seed in range(args.total_seeds):
                path = os.path.join(args.models_dir, model_filename(loss, freq, seed, alpha))
                if not os.path.exists(path):
                    continue
                preds.append(load_model_for_inference(path).predict(data['X_test'], verbose=0))
            if not preds:
                continue
            final.append({'Loss_Type': loss, 'Selected_Alpha': alpha, 'Frequency': freq, 'Num_Seeds': len(preds),
                          **compute_all_metrics(data['y_test'][freq], np.mean(preds, axis=0))})
    pd.DataFrame(selected.items(), columns=['Loss_Type', 'Selected_Alpha']).to_csv(
        os.path.join(args.output_dir, 'selected_alpha.csv'), index=False)
    pd.DataFrame(final).to_csv(os.path.join(args.output_dir, 'selected_alpha_ensemble_test.csv'), index=False)
    print(f"\nWrote phase1_alpha_sweep.csv, selected_alpha.csv and selected_alpha_ensemble_test.csv to {args.output_dir}")


if __name__ == '__main__':
    main()
