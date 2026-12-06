#!/usr/bin/env python3
"""
How much of the training signal each term of a blended loss actually carries.

A hybrid loss is written (1 - alpha) * primary + alpha * auxiliary, but alpha
is not the share of the gradient the auxiliary term supplies, because the terms
differ in scale by one to two orders of magnitude. This script measures the
real share on the test set, using the trained models, and changes nothing: no
weights are updated and no file in the models directory is touched.

It reports two measures, which answer different questions.

  Output space   the gradient of each term with respect to the predicted
                 spectrum, per spectrum, projected onto the unit-sum constraint
                 because the output layer renormalizes. This is the share the
                 loss presents to a single spectrum.

  Weight space   the gradient of each term with respect to the network weights,
                 summed over the whole test set with dropout off. This is the
                 share that actually moves the model during an epoch, and it
                 can differ from the output-space share when the per-spectrum
                 gradients of one term cancel across spectra more than those of
                 the other. It also reports the angle between the two weighted
                 gradients, and the size of the L2 weight-penalty gradient
                 relative to the weighted primary loss, which shows how far the
                 blend's rescaling of the primary loss shifts the balance
                 towards the weight penalty.

Standalone: it imports nothing from the project. Model files are expected as
{loss}_{freq}_seed{N}.keras in --models-dir.

Usage
-----
python loss_component_scale.py --split-npz data/split.npz --models-dir results/best_seed_models
python loss_component_scale.py ... --losses EMD_SAM JSD_SAM --output-dir reports
"""
import argparse
import os

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

import numpy as np
import pandas as pd
import tensorflow as tf

LOW_BINS = 166
SELECTED_ALPHA = {
    'EMD_SAM': 0.7, 'EMD_Cosine': 0.7, 'EMD_PeakPreservation': 0.7, 'EMD_Smoothness': 0.7,
    'JSD_SAM': 0.3, 'JSD_Cosine': 0.3, 'JSD_PeakPreservation': 0.3, 'JSD_Smoothness': 0.5,
    'JSD_EMD': 0.5, 'Cosine_Smoothness': 0.5,
}


def emd_loss(y_true, y_pred):
    return tf.reduce_mean(tf.reduce_sum(tf.abs(tf.cumsum(y_true, -1) - tf.cumsum(y_pred, -1)), axis=-1))


def jsd_loss(y_true, y_pred):
    eps = 1e-8
    a = tf.clip_by_value(y_true, eps, 1.0)
    b = tf.clip_by_value(y_pred, eps, 1.0)
    m = 0.5 * (a + b)
    kl_a = tf.reduce_sum(a * tf.math.log(a / (m + eps) + eps), axis=-1)
    kl_b = tf.reduce_sum(b * tf.math.log(b / (m + eps) + eps), axis=-1)
    return 0.5 * tf.reduce_mean(kl_a + kl_b)


def sam_loss(y_true, y_pred):
    dot = tf.reduce_sum(y_true * y_pred, axis=-1)
    na = tf.sqrt(tf.reduce_sum(tf.square(y_true), axis=-1) + 1e-8)
    nb = tf.sqrt(tf.reduce_sum(tf.square(y_pred), axis=-1) + 1e-8)
    return tf.reduce_mean(tf.acos(tf.clip_by_value(dot / (na * nb + 1e-8), -1.0, 1.0)))


def cosine_loss(y_true, y_pred):
    dot = tf.reduce_sum(y_true * y_pred, axis=-1)
    na = tf.sqrt(tf.reduce_sum(tf.square(y_true), axis=-1) + 1e-8)
    nb = tf.sqrt(tf.reduce_sum(tf.square(y_pred), axis=-1) + 1e-8)
    return tf.reduce_mean(1.0 - dot / (na * nb + 1e-8))


def smoothness_loss(y_true, y_pred):
    d1 = y_pred[:, 1:] - y_pred[:, :-1]
    d2 = d1[:, 1:] - d1[:, :-1]
    n = tf.cast(tf.shape(y_pred)[1], tf.float32)
    return tf.reduce_mean(tf.reduce_sum(tf.square(d2), axis=-1)) / (n ** 2)


def _find_peaks_soft(signal, temperature=0.1):
    centre, left, right = signal[:, 1:-1], signal[:, :-2], signal[:, 2:]
    return tf.sigmoid((centre - left) / temperature) * tf.sigmoid((centre - right) / temperature)


def peak_preservation_loss(y_true, y_pred, temperature=0.1):
    pt = _find_peaks_soft(y_true, temperature)
    pp = _find_peaks_soft(y_pred, temperature)
    position = tf.reduce_mean(tf.reduce_sum(
        tf.abs(pt - pp) * (y_true[:, 1:-1] + y_pred[:, 1:-1]) / 2.0, axis=-1))
    height = tf.reduce_mean(tf.reduce_sum(
        (pt + pp) * tf.square(y_true[:, 1:-1] - y_pred[:, 1:-1]), axis=-1))
    return position + 0.5 * height


COMPONENTS = {
    'EMD_SAM': (emd_loss, sam_loss), 'EMD_Cosine': (emd_loss, cosine_loss),
    'EMD_Smoothness': (emd_loss, smoothness_loss), 'EMD_PeakPreservation': (emd_loss, peak_preservation_loss),
    'JSD_SAM': (jsd_loss, sam_loss), 'JSD_Cosine': (jsd_loss, cosine_loss),
    'JSD_Smoothness': (jsd_loss, smoothness_loss), 'JSD_PeakPreservation': (jsd_loss, peak_preservation_loss),
    'JSD_EMD': (jsd_loss, emd_loss), 'Cosine_Smoothness': (cosine_loss, smoothness_loss),
}


def _normalize_output(x):
    return x / (tf.reduce_sum(x, axis=1, keepdims=True) + 2e-6)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--split-npz', required=True)
    p.add_argument('--models-dir', required=True)
    p.add_argument('--output-dir', default=None)
    p.add_argument('--losses', nargs='+', default=list(SELECTED_ALPHA))
    p.add_argument('--alpha', nargs='+', default=None,
                   help="Override as loss=value pairs, e.g. EMD_SAM=0.5.")
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--max-seeds', type=int, default=3)
    return p.parse_args()


def load_models(models_dir, loss, freq, max_seeds):
    tf.keras.utils.get_custom_objects()['_normalize_output'] = _normalize_output
    models = []
    for seed in range(max_seeds):
        for name in (f'{loss}_{freq}_seed{seed}.keras', f'{loss}_base_{freq}_seed{seed}.keras'):
            path = os.path.join(models_dir, name)
            if os.path.exists(path):
                try:
                    models.append(tf.keras.models.load_model(path, compile=False))
                except Exception:
                    models.append(tf.keras.models.load_model(path, compile=False, safe_mode=False))
                break
    return models


def output_space(primary, auxiliary, y_true, y_pred, alpha, batch_size):
    norms = {'primary': [], 'auxiliary': []}
    for start in range(0, y_true.shape[0], batch_size):
        yt = tf.constant(y_true[start:start + batch_size], tf.float32)
        block = y_pred[start:start + batch_size]
        for key, fn in (('primary', primary), ('auxiliary', auxiliary)):
            yp = tf.Variable(block, dtype=tf.float32)
            with tf.GradientTape() as tape:
                value = fn(yt, yp)
            grad = tape.gradient(value, yp)
            grad = np.zeros_like(block) if grad is None else grad.numpy() * block.shape[0]
            grad = grad - grad.mean(axis=1, keepdims=True)
            norms[key].append(np.linalg.norm(grad, axis=1))
    gp = np.concatenate(norms['primary'])
    ga = np.concatenate(norms['auxiliary'])
    wp, wa = (1 - alpha) * gp, alpha * ga
    share = np.divide(wa, wp + wa, out=np.full_like(wa, np.nan), where=(wp + wa) > 0)
    return {'median_grad_primary': float(np.median(gp)), 'median_grad_auxiliary': float(np.median(ga)),
            'aux_share_median': float(np.nanmedian(share)),
            'aux_share_from_medians': float(alpha * np.median(ga) /
                                            (alpha * np.median(ga) + (1 - alpha) * np.median(gp)))}


def flatten(grads, variables):
    return tf.concat([tf.reshape(g if g is not None else tf.zeros_like(v), [-1])
                      for g, v in zip(grads, variables)], 0)


def weight_space(model, primary, auxiliary, X, y_true, alpha, batch_size):
    variables = model.trainable_variables
    totals = {'primary': None, 'auxiliary': None}
    n = X.shape[0]
    for start in range(0, n, batch_size):
        xb = tf.constant(X[start:start + batch_size], tf.float32)
        yb = tf.constant(y_true[start:start + batch_size], tf.float32)
        weight = xb.shape[0] / n
        with tf.GradientTape(persistent=True) as tape:
            yp = model(xb, training=False)
            lp, la = primary(yb, yp), auxiliary(yb, yp)
        for key, value in (('primary', lp), ('auxiliary', la)):
            g = flatten(tape.gradient(value, variables), variables) * weight
            totals[key] = g if totals[key] is None else totals[key] + g
        del tape
    if model.losses:
        with tf.GradientTape() as tape:
            reg = tf.add_n(model.losses)
        g_reg = flatten(tape.gradient(reg, variables), variables)
    else:
        g_reg = tf.zeros_like(totals['primary'])
    wp = (1 - alpha) * totals['primary']
    wa = alpha * totals['auxiliary']
    np_, na_, nr = float(tf.norm(wp)), float(tf.norm(wa)), float(tf.norm(g_reg))
    cos = float(tf.reduce_sum(wp * wa) / (np_ * na_)) if np_ > 0 and na_ > 0 else np.nan
    return {'grad_primary': np_, 'grad_auxiliary': na_,
            'aux_share': na_ / (np_ + na_) if (np_ + na_) > 0 else np.nan,
            'cosine_primary_auxiliary': cos, 'l2_grad': nr,
            'l2_over_weighted_primary': nr / np_ if np_ > 0 else np.nan}


def main():
    args = parse_args()
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
    alphas = dict(SELECTED_ALPHA)
    for item in args.alpha or []:
        key, value = item.split('=')
        alphas[key] = float(value)

    data = np.load(args.split_npz, allow_pickle=True)
    X = data['X_test']
    low = data['y_test_low'] if 'y_test_low' in data else data['Y_test_low']
    high = data['y_test_high'] if 'y_test_high' in data else data['Y_test_high']
    halves = {'low': low, 'high': high}

    out_rows, w_rows = [], []
    for loss in args.losses:
        if loss not in COMPONENTS:
            print(f'  {loss}: not a blended loss, skipping.')
            continue
        primary, auxiliary = COMPONENTS[loss]
        alpha = alphas[loss]
        for freq in ('low', 'high'):
            models = load_models(args.models_dir, loss, freq, args.max_seeds)
            if not models:
                print(f'  {loss} {freq}: no models found, skipping.')
                continue
            y_true = halves[freq]
            y_pred = np.mean([m.predict(X, batch_size=args.batch_size, verbose=0) for m in models], axis=0)
            o = output_space(primary, auxiliary, y_true, y_pred, alpha, args.batch_size)
            out_rows.append({'Loss': loss, 'alpha': alpha, 'freq': freq, 'n_models': len(models), **o})
            shares = []
            for k, model in enumerate(models):
                w = weight_space(model, primary, auxiliary, X, y_true, alpha, args.batch_size)
                w_rows.append({'Loss': loss, 'alpha': alpha, 'freq': freq, 'model': k, **w})
                shares.append(w['aux_share'])
            print(f'  {loss:22s} {freq:5s} alpha={alpha}  output-space share {o["aux_share_median"]:.3f}   '
                  f'weight-space share {np.mean(shares):.3f}')

    out = pd.DataFrame(out_rows)
    w = pd.DataFrame(w_rows)
    if out.empty:
        raise SystemExit('No models were evaluated. Check --models-dir and the file naming.')

    print('\nOutput space: median gradient norm per spectrum, and the auxiliary share')
    print(out[['Loss', 'alpha', 'freq', 'median_grad_primary', 'median_grad_auxiliary',
               'aux_share_median']].round(4).to_string(index=False))
    summary = w.groupby(['Loss', 'alpha', 'freq'], sort=False).agg(
        aux_share_mean=('aux_share', 'mean'), aux_share_min=('aux_share', 'min'),
        aux_share_max=('aux_share', 'max'), cosine_mean=('cosine_primary_auxiliary', 'mean'),
        l2_over_weighted_primary=('l2_over_weighted_primary', 'mean')).reset_index()
    print('\nWeight space: auxiliary share over the whole test set, per model')
    print(summary.round(4).to_string(index=False))

    if args.output_dir:
        out.to_csv(os.path.join(args.output_dir, 'loss_component_output_space.csv'), index=False)
        w.to_csv(os.path.join(args.output_dir, 'loss_component_weight_space_per_model.csv'), index=False)
        summary.to_csv(os.path.join(args.output_dir, 'loss_component_weight_space_summary.csv'), index=False)
        print(f'\nCSVs written to {args.output_dir}')


if __name__ == '__main__':
    main()
