"""
Shared utilities for the PAH spectral-prediction loss-function study --
training, ensemble evaluation, charge-stratified analysis, and the
half-width/tolerance sweeps all import from this one module, so constants
and helpers (frequency axis, peak-matching, model loading, ...) can't drift
apart the way they did when each stage had its own copy.

Two loss families used by train.py:
  - ALPHA_LOSS_COMPONENTS (8 losses): loss = (1-alpha)*primary + alpha*secondary,
    where alpha is chosen by the caller at train time.
  - NO_ALPHA_LOSSES (5 losses): either a pure single loss, or a hybrid with a
    fixed internal weighting. These never take a user-supplied alpha.

Three model-directory conventions, by pipeline stage:
  - train.py's hyperparameter-sweep output: `{loss_type}_{a<alpha>}_{freq}_seed{N}.keras`
    (see model_filename/parse_model_filename) -- read by evaluate.py.
  - evaluated models, at the adopted alpha:   `{loss}_{freq}_seed{N}.keras`
    (no alpha) -- read by evaluate_metrics.py / charge_analysis.py via load_ensemble_models.
  - raw EMD/JSD baseline sweep-phase (3 seeds required):
    `{loss}_Baseline_{freq}_seed{N}.keras` -- read by the sweep scripts via load_all_models.
"""
import os
import gc
import numpy as np
import tensorflow as tf
import matplotlib as mpl
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Input, Dense, Dropout, Lambda
from sklearn.model_selection import train_test_split
from scipy.signal import find_peaks

EPOCHS = 250
BATCH_SIZE = 256
PATIENCE = 20
LEARNING_RATE = 2e-5

BIN_WIDTH = 11.81
LOW_BINS = 166
HIGH_BINS = 144
LOW_SPLIT = 1966.37

freq_axis_low = np.arange(LOW_BINS) * BIN_WIDTH
freq_axis_high = LOW_SPLIT + np.arange(HIGH_BINS) * BIN_WIDTH
freq_axis_full = np.concatenate([freq_axis_low, freq_axis_high])

UIB_WINDOWS = {
    '3.3':  {'center_cm': 3030.0, 'half_width': 60.0, 'tolerance': 15.0},
    '6.2':  {'center_cm': 1614.0, 'half_width': 70.0, 'tolerance': 15.0},
    '7.7':  {'center_cm': 1299.0, 'half_width': 85.0, 'tolerance': 25.0},
    '8.6':  {'center_cm': 1163.0, 'half_width': 40.0, 'tolerance': 15.0},
    '11.2': {'center_cm': 893.0,  'half_width': 35.0, 'tolerance': 15.0},
    '12.7': {'center_cm': 787.0,  'half_width': 70.0, 'tolerance': 15.0},
}
LOW_UIB_BANDS = ['6.2', '7.7', '8.6', '11.2', '12.7']
HIGH_UIB_BANDS = ['3.3']
BAND_REGION = {b: 'low' for b in LOW_UIB_BANDS}
BAND_REGION['3.3'] = 'high'

CHARGE_MAP = {0: 'anion', 1: 'cation', 2: 'neutral', 3: 'dication'}
LOSSES_TO_SWEEP = ['EMD', 'JSD']

COLORS = {
    'EMD': '#377eb8', 'JSD': '#e41a1c',
    'correct_absence': '#009E73', 'no_true_no_pred': '#009E73',
    'missed_detection': '#D55E00', 'true_only': '#D55E00',
    'hallucination': '#E69F00', 'pred_only': '#E69F00',
    'both_have_peaks': '#0072B2', 'both': '#0072B2',
}
PEAK_CATEGORIES = ['correct_absence', 'missed_detection', 'hallucination', 'both_have_peaks']
NAN_CATEGORIES = ['no_true_no_pred', 'true_only', 'pred_only', 'both']
NAN_CATEGORY_LABELS = ['No peaks (correct)', 'True peak missed', 'Hallucinated', 'Both (normal)']


def apply_mnras_style():
    mpl.rcParams['font.family'] = 'serif'
    mpl.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
    mpl.rcParams['mathtext.fontset'] = 'stix'
    mpl.rcParams['font.size'] = 9
    mpl.rcParams['axes.labelsize'] = 10
    mpl.rcParams['axes.titlesize'] = 11
    mpl.rcParams['legend.fontsize'] = 8
    mpl.rcParams['xtick.labelsize'] = 8
    mpl.rcParams['ytick.labelsize'] = 8


def emd_loss(y_true, y_pred):
    """Earth Mover's Distance (1D CDF difference)."""
    cdf_true = tf.cumsum(y_true, axis=-1)
    cdf_pred = tf.cumsum(y_pred, axis=-1)
    return tf.reduce_mean(tf.reduce_sum(tf.abs(cdf_true - cdf_pred), axis=-1))


def jsd_loss(y_true, y_pred):
    """Jensen-Shannon Divergence (with clipping for numerical stability)."""
    eps = 1e-8
    y_true_c = tf.clip_by_value(y_true, eps, 1.0)
    y_pred_c = tf.clip_by_value(y_pred, eps, 1.0)
    m = 0.5 * (y_true_c + y_pred_c)
    kl_true = tf.reduce_sum(y_true_c * tf.math.log(y_true_c / (m + eps) + eps), axis=-1)
    kl_pred = tf.reduce_sum(y_pred_c * tf.math.log(y_pred_c / (m + eps) + eps), axis=-1)
    return 0.5 * tf.reduce_mean(kl_true + kl_pred)


def sinkhorn_loss(y_true, y_pred, epsilon=0.1, num_iterations=10):
    """Entropic-regularized Optimal Transport (Sinkhorn divergence)."""
    eps = 1e-8
    n = tf.shape(y_true)[1]
    idx = tf.range(n, dtype=tf.float32)
    cost = tf.cast(tf.abs(idx[:, None] - idx[None, :]), dtype=y_true.dtype)

    y_true_c = tf.clip_by_value(y_true, eps, 1.0)
    y_pred_c = tf.clip_by_value(y_pred, eps, 1.0)
    log_a = tf.math.log(y_true_c + eps)
    log_b = tf.math.log(y_pred_c + eps)
    log_K = -cost / epsilon

    log_u = tf.zeros_like(log_a)
    log_v = tf.zeros_like(log_b)
    for _ in range(num_iterations):
        log_Kv = tf.reduce_logsumexp(log_K[None, :, :] + log_v[:, None, :], axis=2)
        log_u = log_a - log_Kv
        log_KTu = tf.reduce_logsumexp(log_K[None, :, :] + log_u[:, :, None], axis=1)
        log_v = log_b - log_KTu

    log_P = log_u[:, :, None] + log_v[:, None, :] + log_K[None, :, :]
    log_P = log_P - tf.reduce_logsumexp(log_P, axis=[1, 2], keepdims=True)
    P = tf.exp(log_P)
    return tf.reduce_mean(tf.reduce_sum(cost[None, :, :] * P, axis=[1, 2]))


def sam_loss(y_true, y_pred):
    """Spectral Angle Mapper (arc-cosine of cosine similarity)."""
    dot = tf.reduce_sum(y_true * y_pred, axis=-1)
    norm_true = tf.sqrt(tf.reduce_sum(tf.square(y_true), axis=-1) + 1e-8)
    norm_pred = tf.sqrt(tf.reduce_sum(tf.square(y_pred), axis=-1) + 1e-8)
    cos_sim = tf.clip_by_value(dot / (norm_true * norm_pred + 1e-8), -1.0, 1.0)
    return tf.reduce_mean(tf.acos(cos_sim))


def cosine_loss(y_true, y_pred):
    """Cosine dissimilarity (1 - cosine similarity)."""
    dot = tf.reduce_sum(y_true * y_pred, axis=-1)
    norm_true = tf.sqrt(tf.reduce_sum(tf.square(y_true), axis=-1) + 1e-8)
    norm_pred = tf.sqrt(tf.reduce_sum(tf.square(y_pred), axis=-1) + 1e-8)
    cos_sim = dot / (norm_true * norm_pred + 1e-8)
    return tf.reduce_mean(1.0 - cos_sim)


def smoothness_loss(y_true, y_pred):
    """Second-derivative smoothness, normalized by sequence length^2."""
    diff = y_pred[:, 1:] - y_pred[:, :-1]
    diff2 = diff[:, 1:] - diff[:, :-1]
    seq_len = tf.cast(tf.shape(y_pred)[1], tf.float32)
    return tf.reduce_mean(tf.reduce_sum(tf.square(diff2), axis=-1)) / (seq_len ** 2)


def _find_peaks_soft(signal, temperature=0.1):
    """Differentiable soft peak indicator via sigmoid comparisons."""
    center = signal[:, 1:-1]
    left = signal[:, :-2]
    right = signal[:, 2:]
    return tf.sigmoid((center - left) / temperature) * tf.sigmoid((center - right) / temperature)


def peak_preservation_loss(y_true, y_pred, temperature=0.1):
    """Penalizes mismatched peak position and height between true/pred spectra."""
    peaks_true = _find_peaks_soft(y_true, temperature)
    peaks_pred = _find_peaks_soft(y_pred, temperature)

    position_loss = tf.reduce_mean(tf.reduce_sum(
        tf.abs(peaks_true - peaks_pred) * (y_true[:, 1:-1] + y_pred[:, 1:-1]) / 2.0, axis=-1))
    height_loss = tf.reduce_mean(tf.reduce_sum(
        (peaks_true + peaks_pred) * tf.square(y_true[:, 1:-1] - y_pred[:, 1:-1]), axis=-1))
    return position_loss + 0.5 * height_loss


ALPHA_LOSS_COMPONENTS = {
    'EMD_SAM':              (emd_loss, sam_loss),
    'EMD_Cosine':           (emd_loss, cosine_loss),
    'EMD_Smoothness':       (emd_loss, smoothness_loss),
    'EMD_PeakPreservation': (emd_loss, peak_preservation_loss),
    'JSD_SAM':              (jsd_loss, sam_loss),
    'JSD_Cosine':           (jsd_loss, cosine_loss),
    'JSD_Smoothness':       (jsd_loss, smoothness_loss),
    'JSD_PeakPreservation': (jsd_loss, peak_preservation_loss),
}

NO_ALPHA_LOSSES = {
    'EMD_Baseline':      ('pure', emd_loss),
    'JSD_Baseline':      ('pure', jsd_loss),
    'JSD_EMD':           ('fixed', jsd_loss, emd_loss, 0.5),
    'Sinkhorn_EMD':      ('pure', sinkhorn_loss),
    'Cosine_Smoothness': ('fixed', cosine_loss, smoothness_loss, 0.5),
}

ALL_LOSS_TYPES = list(ALPHA_LOSS_COMPONENTS) + list(NO_ALPHA_LOSSES)


def get_loss_fn(loss_type, alpha=None):
    """Build the Keras-compatible loss function for a given loss type.

    For the 8 ALPHA_LOSS_COMPONENTS losses, `alpha` is required and controls
    the primary/secondary weighting. For the 5 NO_ALPHA_LOSSES, `alpha` must
    not be supplied -- those losses are either pure or use a fixed internal
    weighting of 0.5 (Sinkhorn_EMD's own epsilon/num_iterations are likewise
    fixed at sinkhorn_loss's defaults, not user-configurable).
    """
    if loss_type in ALPHA_LOSS_COMPONENTS:
        if alpha is None:
            raise ValueError(f"'{loss_type}' requires an alpha value.")
        primary, secondary = ALPHA_LOSS_COMPONENTS[loss_type]
        a = float(alpha)

        def combined(y_true, y_pred):
            return (1 - a) * primary(y_true, y_pred) + a * secondary(y_true, y_pred)
        return combined

    if loss_type in NO_ALPHA_LOSSES:
        if alpha is not None:
            raise ValueError(f"'{loss_type}' does not take an alpha value.")
        spec = NO_ALPHA_LOSSES[loss_type]
        if spec[0] == 'pure':
            return spec[1]
        _, primary, secondary, fixed_alpha = spec

        def combined(y_true, y_pred):
            return (1 - fixed_alpha) * primary(y_true, y_pred) + fixed_alpha * secondary(y_true, y_pred)
        return combined

    raise ValueError(f"Unknown loss_type: '{loss_type}'. Choices: {ALL_LOSS_TYPES}")


def _normalize_output(x):
    return x / (tf.reduce_sum(x, axis=1, keepdims=True) + 2e-6)


def build_model(input_dim, output_dim):
    """4-layer MLP with softplus output, normalized to sum to 1 (a distribution)."""
    from tensorflow.keras.regularizers import l2
    return Sequential([
        Input(shape=(input_dim,)),
        Dense(1500, activation='relu', kernel_regularizer=l2(1e-5)),
        Dropout(0.15),
        Dense(1000, activation='relu', kernel_regularizer=l2(1e-5)),
        Dropout(0.15),
        Dense(600, activation='relu', kernel_regularizer=l2(1e-5)),
        Dropout(0.10),
        Dense(350, activation='relu', kernel_regularizer=l2(1e-4)),
        Dropout(0.10),
        Dense(output_dim, activation='softplus'),
        Lambda(_normalize_output, name='normalize_output'),
    ])


def register_custom_objects():
    """Make the output-normalization Lambda resolvable when loading saved models."""
    tf.keras.utils.get_custom_objects()['_normalize_output'] = _normalize_output


def load_model_for_inference(path):
    """Load a saved model for prediction only (no recompilation needed).

    Falls back to safe_mode=False for the Lambda normalization layer, which
    some Keras versions refuse to deserialize under strict safe mode. Used
    by every downstream loader (single-model or ensemble) in this module.
    """
    register_custom_objects()
    try:
        return load_model(path, compile=False)
    except Exception:
        return load_model(path, compile=False, safe_mode=False)


def compute_emd(y_true, y_pred):
    cdf_true = np.cumsum(y_true, axis=1)
    cdf_pred = np.cumsum(y_pred, axis=1)
    return float(np.mean(np.sum(np.abs(cdf_true - cdf_pred), axis=1)))


def compute_jsd(y_true, y_pred):
    eps = 1e-8
    y_true = np.clip(y_true, eps, 1.0)
    y_pred = np.clip(y_pred, eps, 1.0)
    m = 0.5 * (y_true + y_pred)
    kl_true = np.sum(y_true * np.log(y_true / (m + eps) + eps), axis=1)
    kl_pred = np.sum(y_pred * np.log(y_pred / (m + eps) + eps), axis=1)
    return float(np.mean(0.5 * (kl_true + kl_pred)))


def compute_hd(y_true, y_pred):
    sqrt_true = np.sqrt(np.clip(y_true, 0, 1))
    sqrt_pred = np.sqrt(np.clip(y_pred, 0, 1))
    hd = np.sqrt(0.5 * np.sum((sqrt_true - sqrt_pred) ** 2, axis=1))
    return float(np.mean(hd))


def compute_all_metrics(y_true, y_pred):
    return {'EMD': compute_emd(y_true, y_pred), 'JSD': compute_jsd(y_true, y_pred), 'HD': compute_hd(y_true, y_pred)}


def compute_emd_mean(y_true, y_pred):
    cdf_true = np.cumsum(y_true)
    cdf_pred = np.cumsum(y_pred)
    return float(np.mean(np.abs(cdf_true - cdf_pred)))


def compute_jsd_mean(y_true, y_pred):
    eps = 1e-8
    y_true = np.clip(y_true, eps, 1.0)
    y_pred = np.clip(y_pred, eps, 1.0)
    m = 0.5 * (y_true + y_pred)
    kl_true = np.sum(y_true * np.log(y_true / (m + eps) + eps))
    kl_pred = np.sum(y_pred * np.log(y_pred / (m + eps) + eps))
    return float(0.5 * (kl_true + kl_pred))


def compute_intensity_weighted_uib_metric(y_true, y_pred, freq_axis, windows, metric_func, band_subset=None):
    """Intensity-weighted average of metric_func across UIB bands."""
    if band_subset is None:
        band_subset = list(windows.keys())
    sum_true, sum_pred = np.sum(y_true), np.sum(y_pred)
    if sum_true == 0 or sum_pred == 0:
        return 0.0, {}
    y_true_norm, y_pred_norm = y_true / sum_true, y_pred / sum_pred

    band_metrics, weighted_metric, total_weight = {}, 0.0, 0.0
    for name in band_subset:
        win = windows[name]
        mask = (freq_axis >= win['center_cm'] - win['half_width']) & (freq_axis <= win['center_cm'] + win['half_width'])
        yt, yp = y_true_norm[mask], y_pred_norm[mask]
        weight = (np.sum(yt) + np.sum(yp)) / 2.0
        local_metric = 0.0 if (np.sum(yt) == 0 or np.sum(yp) == 0) else metric_func(yt / np.sum(yt), yp / np.sum(yp))
        band_metrics[name] = local_metric
        weighted_metric += local_metric * weight
        total_weight += weight
    if total_weight == 0:
        return 0.0, band_metrics
    return weighted_metric / total_weight, band_metrics


def compute_region_metric(y_true, y_pred, freq_axis, region_mask, metric_func):
    y_region, yp_region = y_true[region_mask], y_pred[region_mask]
    y_norm = y_region / (np.sum(y_region) + 1e-12)
    yp_norm = yp_region / (np.sum(yp_region) + 1e-12)
    return metric_func(y_norm, yp_norm)


def find_peaks_region(signal, region_max, prominence_ratio=0.1):
    """Per-molecule, region-max-relative prominence; independent of window size."""
    if len(signal) == 0 or np.max(signal) == 0:
        return np.array([])
    prominence = max(prominence_ratio * region_max, 1e-6)
    peaks, _ = find_peaks(signal, prominence=prominence)
    return peaks


def band_peak_positions(signal_slice, freq_slice, region_max, prominence_ratio=0.1):
    """Peak center-frequencies within an already-sliced (signal, freq) band pair."""
    peaks = find_peaks_region(signal_slice, region_max, prominence_ratio)
    return freq_slice[peaks] if len(peaks) > 0 else np.array([])


def compute_f1(true_pos, pred_pos, tolerance, conditional=True):
    """Peak-matching F1. conditional=True: no-peaks-either -> NaN (excluded from
    nanmean aggregation). conditional=False: no-peaks-either -> 1.0 (plain mean)."""
    n_true, n_pred = len(true_pos), len(pred_pos)
    if n_true == 0 and n_pred == 0:
        return np.nan if conditional else 1.0
    if n_true == 0 or n_pred == 0:
        return 0.0
    matches, matched_pred = 0, set()
    for t_peak in true_pos:
        distances = np.abs(pred_pos - t_peak)
        for idx in np.argsort(distances):
            if idx not in matched_pred and distances[idx] <= tolerance:
                matches += 1
                matched_pred.add(idx)
                break
    precision, recall = matches / n_pred, matches / n_true
    return 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0


def classify_peaks(true_pos, pred_pos):
    """4-way category: correct_absence / missed_detection / hallucination / both_have_peaks."""
    n_true, n_pred = len(true_pos), len(pred_pos)
    if n_true == 0 and n_pred == 0:
        return 'correct_absence'
    if n_true > 0 and n_pred == 0:
        return 'missed_detection'
    if n_true == 0 and n_pred > 0:
        return 'hallucination'
    return 'both_have_peaks'


_NAN_REASON_LABELS = {
    'correct_absence': 'no_true_no_pred', 'missed_detection': 'true_only',
    'hallucination': 'pred_only', 'both_have_peaks': 'both',
}


def nan_reason(n_true, n_pred):
    """Same 4-way category as classify_peaks, from raw counts, in the sweep
    scripts' own vocabulary (no_true_no_pred/true_only/pred_only/both)."""
    dummy_true = [None] * n_true
    dummy_pred = [None] * n_pred
    return _NAN_REASON_LABELS[classify_peaks(dummy_true, dummy_pred)]


def classify_8_6(true_pos, pred_pos):
    """3-way category used for the charge-stratified 8.6um analysis."""
    n_true, n_pred = len(true_pos), len(pred_pos)
    if n_true > 0 and n_pred == 0:
        return 'missed_detection'
    if n_true > 0 and n_pred > 0:
        return 'detected'
    return 'other'


def extract_charge(X, uids=None):
    """Charge name from the last 4 one-hot bits; all-zero -> 'trication (inferred)'."""
    charge_bits = X[:, -4:]
    names = []
    for bits in charge_bits:
        if np.sum(bits) == 0:
            names.append('trication (inferred)')
        else:
            names.append(CHARGE_MAP[int(np.argmax(bits))])
    return names


def ratio_bin(r):
    if r < 1.0:
        return 'low (<1)'
    if r < 10.0:
        return 'medium (1-10)'
    return 'high (>10)'


def integrate_band(spectrum, freq_axis, center, half_width):
    mask = (freq_axis >= center - half_width) & (freq_axis <= center + half_width)
    return np.sum(spectrum[mask])


def load_split_data(split_npz_path, val_split=0.15, random_state=42):
    """Load train/val/test arrays for both frequency resolutions (training).

    If no validation split is stored in the .npz, one is carved out of the
    training set (deterministically, via random_state).
    """
    data = np.load(split_npz_path, allow_pickle=True)

    def get(key):
        alt = key[0].upper() + key[1:]
        if key in data:
            return data[key]
        if alt in data:
            return data[alt]
        raise KeyError(f"'{key}' (or '{alt}') not found. Available: {list(data.keys())}")

    X_train = get('X_train')
    X_test = get('X_test')
    y_train_low = get('y_train_low')
    y_test_low = get('y_test_low')
    y_train_high = get('y_train_high')
    y_test_high = get('y_test_high')
    X_val = data['X_val'] if 'X_val' in data else None
    y_val_low = data.get('y_val_low', data.get('Y_val_low')) if X_val is not None else None
    y_val_high = data.get('y_val_high', data.get('Y_val_high')) if X_val is not None else None

    if X_val is None:
        X_train, X_val, y_train_low, y_val_low, y_train_high, y_val_high = train_test_split(
            X_train, y_train_low, y_train_high, test_size=val_split, random_state=random_state
        )

    return {
        'X_train': X_train, 'X_val': X_val, 'X_test': X_test,
        'y_train': {'low': y_train_low, 'high': y_train_high},
        'y_val': {'low': y_val_low, 'high': y_val_high},
        'y_test': {'low': y_test_low, 'high': y_test_high},
        'input_dim': X_train.shape[1],
        'output_dim': {'low': y_train_low.shape[1], 'high': y_train_high.shape[1]},
    }


def load_test_data(split_npz):
    """Load test-only arrays for both frequencies (evaluation + sweep pipelines),
    plus per-molecule region maxima used for prominence-based peak finding."""
    data = np.load(split_npz, allow_pickle=True)
    X_test = data.get('X_test')
    y_test_low = data.get('y_test_low', data.get('Y_test_low'))
    y_test_high = data.get('y_test_high', data.get('Y_test_high'))
    if X_test is None or y_test_low is None or y_test_high is None:
        raise ValueError(f"Test data missing required arrays in {split_npz}")
    y_test_full = np.concatenate([y_test_low, y_test_high], axis=1)
    uids_test = data.get('uids_test')
    low_maxima = np.array([np.max(y[:LOW_BINS]) for y in y_test_full])
    high_maxima = np.array([np.max(y[LOW_BINS:]) for y in y_test_full])
    return {
        'X_test': X_test, 'y_test_full': y_test_full, 'n_samples': X_test.shape[0],
        'uids_test': uids_test, 'low_maxima': low_maxima, 'high_maxima': high_maxima,
    }


def _format_alpha(alpha):
    return f"a{alpha}".replace('.', 'p')


def model_filename(loss_type, freq, seed, alpha=None):
    if loss_type in ALPHA_LOSS_COMPONENTS:
        if alpha is None:
            raise ValueError(f"'{loss_type}' requires an alpha value for its filename.")
        return f"{loss_type}_{_format_alpha(alpha)}_{freq}_seed{seed}.keras"
    if loss_type in NO_ALPHA_LOSSES:
        return f"{loss_type}_{freq}_seed{seed}.keras"
    raise ValueError(f"Unknown loss_type: '{loss_type}'.")


def parse_model_filename(filename):
    """Inverse of model_filename(). Returns dict with loss_type/alpha/freq/seed."""
    base = filename[:-6] if filename.endswith('.keras') else filename
    for loss_type in sorted(ALL_LOSS_TYPES, key=len, reverse=True):
        prefix = loss_type + "_"
        if not base.startswith(prefix):
            continue
        remainder = base[len(prefix):]
        parts = remainder.split('_')
        if loss_type in ALPHA_LOSS_COMPONENTS:
            if len(parts) != 3:
                continue
            alpha_tag, freq, seed_tag = parts
            if not (alpha_tag.startswith('a') and seed_tag.startswith('seed')):
                continue
            alpha = float(alpha_tag[1:].replace('p', '.'))
        else:
            if len(parts) != 2:
                continue
            freq, seed_tag = parts
            if not seed_tag.startswith('seed'):
                continue
            alpha = None
        if freq not in ('low', 'high'):
            continue
        return {'loss_type': loss_type, 'alpha': alpha, 'freq': freq, 'seed': int(seed_tag[4:])}
    raise ValueError(f"Could not parse model filename: '{filename}'")


def configure_cpu_threads(num_cores):
    """Optional: pin TensorFlow's intra/inter-op thread pools to num_cores."""
    os.environ["OMP_NUM_THREADS"] = str(num_cores)
    os.environ["TF_NUM_INTRAOP_THREADS"] = str(num_cores)
    os.environ["TF_NUM_INTEROP_THREADS"] = str(num_cores)


def discover_losses(models_dir):
    """Any loss with at least a `{loss}_low_seed0.keras` file present."""
    return sorted({f.split('_low_seed0')[0] for f in os.listdir(models_dir)
                   if f.endswith('.keras') and '_low_seed0' in f})


def load_ensemble_models(models_dir, loss, freq, max_seeds=3):
    """Load every `{loss}_{freq}_seedN.keras` (or `_base_` variant) found, N=0..max_seeds-1."""
    models = []
    for seed in range(max_seeds):
        for pat in (f"{loss}_{freq}_seed{seed}.keras", f"{loss}_base_{freq}_seed{seed}.keras"):
            path = os.path.join(models_dir, pat)
            if os.path.exists(path):
                models.append(load_model_for_inference(path))
                break
    return models


def ensemble_predict(models, X, batch_size=256):
    """Mean prediction across an ensemble for a single frequency resolution."""
    preds = [m.predict(X, batch_size=batch_size, verbose=0) for m in models]
    result = np.mean(preds, axis=0)
    del preds
    gc.collect()
    return result


def load_baseline_models(models_dir, loss):
    """Loads the 3-seed baseline models, named `{loss}_Baseline_{freq}_seedN.keras`,
    `{loss}_base_{freq}_seedN.keras` or, as in the evaluation folder, `{loss}_{freq}_seedN.keras`."""
    low_models, high_models = [], []
    for seed in range(3):
        for pat in (f"{loss}_Baseline_low_seed{seed}.keras", f"{loss}_base_low_seed{seed}.keras",
                    f"{loss}_low_seed{seed}.keras"):
            path = os.path.join(models_dir, pat)
            if os.path.exists(path):
                low_models.append(load_model_for_inference(path))
                break
        for pat in (f"{loss}_Baseline_high_seed{seed}.keras", f"{loss}_base_high_seed{seed}.keras",
                    f"{loss}_high_seed{seed}.keras"):
            path = os.path.join(models_dir, pat)
            if os.path.exists(path):
                high_models.append(load_model_for_inference(path))
                break
    return low_models, high_models


def load_all_models(models_dir, losses=LOSSES_TO_SWEEP):
    """{loss: {'low': [...], 'high': [...]}} for losses with all 3+3 seeds present."""
    models_dict = {}
    for loss in losses:
        low_models, high_models = load_baseline_models(models_dir, loss)
        if len(low_models) == 3 and len(high_models) == 3:
            models_dict[loss] = {'low': low_models, 'high': high_models}
            print(f"Loaded {loss} ({len(low_models)} low, {len(high_models)} high)")
        else:
            print(f"Warning: {loss} models not fully loaded ({len(low_models)} low, {len(high_models)} high). Skipping.")
    if not models_dict:
        raise RuntimeError("No models loaded. Check --models-dir and model naming.")
    return models_dict


def ensemble_predict_lowhigh(models, X_test):
    """Mean prediction across a {'low': [...], 'high': [...]} ensemble, concatenated."""
    low_preds = [m.predict(X_test, batch_size=256, verbose=0) for m in models['low']]
    high_preds = [m.predict(X_test, batch_size=256, verbose=0) for m in models['high']]
    y_pred_low = np.mean(low_preds, axis=0)
    y_pred_high = np.mean(high_preds, axis=0)
    y_pred_full = np.concatenate([y_pred_low, y_pred_high], axis=1)
    del low_preds, high_preds, y_pred_low, y_pred_high
    gc.collect()
    return y_pred_full
