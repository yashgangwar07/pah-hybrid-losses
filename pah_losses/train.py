#!/usr/bin/env python3
"""
Train PAH spectral-prediction models for any loss / alpha / seed combination.

Examples
--------
One of the 8 alpha-hybrid losses, three seeds, both frequencies:
python train.py --loss EMD_PeakPreservation --alpha 0.5 --seeds 0 1 2

A specific alpha not on the original 0.3/0.5/0.7 grid:
python train.py --loss JSD_SAM --alpha 0.35 --seeds 0

One of the 5 fixed-weight / pure losses — no --alpha allowed:
python train.py --loss Sinkhorn_EMD --seeds 0 1 2 3 4

Low frequency only:
python train.py --loss EMD_Cosine --alpha 0.7 --seeds 0 1 2 --freq low

Models already on disk are skipped by default; pass --force to retrain.
"""
import argparse
import gc
import os

import numpy as np
import tensorflow as tf
import tensorflow.keras.backend as K
from tensorflow.keras.callbacks import EarlyStopping

from common import (
    ALL_LOSS_TYPES, ALPHA_LOSS_COMPONENTS, NO_ALPHA_LOSSES,
    EPOCHS, BATCH_SIZE, PATIENCE, LEARNING_RATE,
    build_model, get_loss_fn, load_split_data, model_filename, configure_cpu_threads,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--loss', required=True, choices=ALL_LOSS_TYPES)
    p.add_argument('--alpha', type=float, default=None,
                    help="Required for the 8 hybrid losses; must be omitted for the 5 fixed/pure losses.")
    p.add_argument('--seeds', type=int, nargs='+', required=True)
    p.add_argument('--freq', choices=['low', 'high'], nargs='+', default=['low', 'high'])
    p.add_argument('--split-npz', required=True, help="Path to the train/val/test .npz split.")
    p.add_argument('--models-dir', required=True, help="Directory to save trained .keras models into.")
    p.add_argument('--epochs', type=int, default=EPOCHS)
    p.add_argument('--batch-size', type=int, default=BATCH_SIZE)
    p.add_argument('--patience', type=int, default=PATIENCE)
    p.add_argument('--lr', type=float, default=LEARNING_RATE)
    p.add_argument('--num-cores', type=int, default=None, help="Optional: pin TF thread pools to this many cores.")
    p.add_argument('--force', action='store_true', help="Retrain even if the model file already exists.")
    return p.parse_args()


def validate_loss_alpha(loss_type, alpha):
    if loss_type in ALPHA_LOSS_COMPONENTS and alpha is None:
        raise SystemExit(f"--loss {loss_type} is one of the 8 hybrid losses and requires --alpha.")
    if loss_type in NO_ALPHA_LOSSES and alpha is not None:
        raise SystemExit(f"--loss {loss_type} does not take --alpha (it's pure or fixed-weight).")


def train_one(loss_type, alpha, seed, freq, data, models_dir, epochs, batch_size, patience, lr):
    fname = model_filename(loss_type, freq, seed, alpha)
    model_path = os.path.join(models_dir, fname)

    alpha_desc = f", alpha={alpha}" if alpha is not None else ""
    print(f"[{loss_type}{alpha_desc}, freq={freq}, seed={seed}] -> {fname}")

    np.random.seed(42 + seed)
    tf.random.set_seed(42 + seed)

    model = build_model(data['input_dim'], data['output_dim'][freq])
    loss_fn = get_loss_fn(loss_type, alpha)
    model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss=loss_fn)

    callbacks = [EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True, verbose=1)]
    model.fit(
        data['X_train'], data['y_train'][freq],
        validation_data=(data['X_val'], data['y_val'][freq]),
        epochs=epochs, batch_size=batch_size, callbacks=callbacks, verbose=1,
    )
    model.save(model_path)
    K.clear_session()
    gc.collect()
    print(f"  saved: {model_path}")


def main():
    args = parse_args()
    validate_loss_alpha(args.loss, args.alpha)

    if args.num_cores:
        configure_cpu_threads(args.num_cores)

    os.makedirs(args.models_dir, exist_ok=True)
    print(f"Loading data from {args.split_npz} ...")
    data = load_split_data(args.split_npz)

    for freq in args.freq:
        for seed in args.seeds:
            fname = model_filename(args.loss, freq, seed, args.alpha)
            model_path = os.path.join(args.models_dir, fname)
            if os.path.exists(model_path) and not args.force:
                print(f"already exists, skipping (use --force to retrain): {fname}")
                continue
            train_one(args.loss, args.alpha, seed, freq, data,
                      args.models_dir, args.epochs, args.batch_size, args.patience, args.lr)

    print("Done.")


if __name__ == '__main__':
    main()
