"""Train one network of the paper with TensorFlow and save its weights and its predictions at chosen epochs.

The networks of the paper were trained with trainer/trainer.cpp, a compiled version of the same model that runs a few
times faster on a processor with AVX-512. This script is the portable reference: same architecture, losses, optimizer
and schedule, different random numbers. LOSSES lists each loss with a factor that brings the losses to a common size,
to which Adam is insensitive.

examples
    python train_networks.py --loss W1 --seed 0 --out runs/M_emd_s0
    python train_networks.py --loss MSE --seed 0 --out runs/M_mse_s0
    python train_networks.py --loss CRAMER --kappa 30 --seed 0 --out runs/B_k30_s0
    python train_networks.py --loss W1 --first TV --switch 175 --seed 0 --out runs/S_tv_emd_s0"""
import argparse
import os
import numpy as np
import tensorflow as tf
import core

EPS = 1e-8


def geometry_loss(s, kappa=0.0):
    """Sum over output modes of (mu_k ** s + kappa) times the squared error; s = 1 is the Cramer distance."""
    def loss(y, p):
        N = y.shape[1]
        basis = tf.constant(core.cosine_basis(N)[:, 1:], tf.float32)
        rate = tf.constant(core.mode_rates(N)[1:] ** s + kappa, tf.float32)
        return tf.reduce_sum(rate * tf.square(tf.matmul(p - y, basis)), axis=1)
    return loss


def w1_loss(y, p):
    return tf.reduce_sum(tf.abs(tf.cumsum(p - y, axis=1)), axis=1)


def tv_loss(y, p):
    return tf.reduce_sum(tf.abs(p - y), axis=1)


def kl_loss(y, p):
    return tf.reduce_sum(tf.where(y > 0, y * tf.math.log(tf.maximum(y, 1e-30) / (p + EPS)), 0.0), axis=1)


def jsd_loss(y, p):
    y, p = tf.clip_by_value(y, EPS, 1.0), tf.clip_by_value(p, EPS, 1.0)
    m = 0.5 * (y + p)
    return 0.5 * tf.reduce_sum(y * tf.math.log(y / m) + p * tf.math.log(p / m), axis=1)


LOSSES = {"W1": (w1_loss, 1.0), "CRAMER": (geometry_loss(1.0), 20.0), "HALF": (geometry_loss(0.5), 300.0),
          "MSE": (geometry_loss(0.0), 5000.0), "TV": (tv_loss, 100.0), "KL": (kl_loss, 50.0), "JSD": (jsd_loss, 100.0)}


def build(n_in, n_out):
    layers = tf.keras.layers
    x = inputs = tf.keras.Input((n_in,))
    for width, drop in ((1500, 0.15), (1000, 0.15), (600, 0.10), (350, 0.10)):
        x = layers.Dropout(drop)(layers.Dense(width, activation="relu")(x))
    x = layers.Dense(n_out, activation="softplus")(x)
    return tf.keras.Model(inputs, layers.Lambda(lambda z: z / (tf.reduce_sum(z, -1, keepdims=True) + 1e-6))(x))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--loss", choices=LOSSES, required=True)
    a.add_argument("--kappa", type=float, default=0.0, help="weight of the bin-by-bin term added to CRAMER")
    a.add_argument("--first", choices=LOSSES, help="loss used up to epoch --switch")
    a.add_argument("--switch", type=int, default=0)
    a.add_argument("--half", choices=("low", "high"), default="low")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--epochs", type=int, default=250)
    a.add_argument("--lr", type=float, default=2e-5)
    a.add_argument("--batch", type=int, default=256)
    a.add_argument("--save-at", type=int, nargs="*", default=[1, 2, 3, 4, 6, 8, 11, 16, 23, 32, 45, 64, 91, 128, 181, 250])
    a.add_argument("--out", required=True)
    a = a.parse_args()
    tf.keras.utils.set_random_seed(42 + a.seed)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    data = core.Data(a.half)
    X, Y = data.Xtr.astype(np.float32), data.Ytr.astype(np.float32)
    Xv, Yv, Xt = data.Xva.astype(np.float32), data.Yva.astype(np.float32), data.Xte.astype(np.float32)
    net, opt = build(X.shape[1], Y.shape[1]), tf.keras.optimizers.Adam(a.lr)
    fn, scale = LOSSES[a.loss]
    if a.kappa:
        fn, scale = geometry_loss(1.0, a.kappa), 12.0 / (0.45 + 0.035 * a.kappa)
    stages = {False: (fn, scale)}
    if a.first:
        stages[True] = LOSSES[a.first]

    def step_for(f, c):
        @tf.function
        def step(x, y):
            with tf.GradientTape() as tape:
                value = c * tf.reduce_mean(f(y, net(x, training=True)))
            opt.apply_gradients(zip(tape.gradient(value, net.trainable_variables), net.trainable_variables))
            return value
        return step

    steps = {k: step_for(*v) for k, v in stages.items()}
    rng, best, keep, best_epoch = np.random.default_rng(42 + a.seed), np.inf, None, 0
    history = open(a.out + ".hist", "w")
    for e in range(1, a.epochs + 1):
        first = bool(a.first) and e <= a.switch
        if a.first and e == a.switch + 1:
            best = np.inf
        order, total = rng.permutation(len(X)), 0.0
        for i in range(0, len(X), a.batch):
            j = order[i:i + a.batch]
            total += float(steps[first](X[j], Y[j])) * len(j)
        f, c = stages[first]
        val = c * float(tf.reduce_mean(f(Yv, net(Xv, training=False))))
        history.write(f"{e} {total / len(X):.8g} {val:.8g} 0\n")
        history.flush()
        if e in a.save_at:
            net.predict(Xt, verbose=0).astype(np.float32).tofile(f"{a.out}.snap{e}")
        if val < best:
            best, keep, best_epoch = val, net.get_weights(), e
    net.set_weights(keep)
    np.concatenate([net.predict(Xv, verbose=0), net.predict(Xt, verbose=0)]).astype(np.float32).tofile(a.out + ".pred")
    net.save_weights(a.out + ".weights.h5")
    open(a.out + ".meta", "w").write(f"best_epoch {best_epoch}\nlast_epoch {a.epochs}\nbest_monitor {best:.8g}\n")
    print(a.out, "best epoch", best_epoch, "validation loss", best)


if __name__ == "__main__":
    main()
