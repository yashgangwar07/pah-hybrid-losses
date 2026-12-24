"""Graph network for phonon densities of states, trained on one of the four losses. Needs TensorFlow.

Atoms start from an embedding of their element and its tabulated properties, exchange messages with their neighbors through
continuous filters of the distance, and each contributes to the spectrum. The output files have the format of the compiled
trainer, so phonon.py reads both.

usage: python graph_network.py OUT_FOLDER loss=emd seed=0 [epochs=200 batch=32 lr=0.0005 width=64 layers=3]"""
import os
import sys
import time
import numpy as np
import tensorflow as tf

HERE = os.path.dirname(os.path.abspath(__file__))
SNAPSHOTS = (1, 2, 3, 4, 6, 8, 11, 16, 23, 32, 45, 64, 91, 128, 181, 200, 256)


class Graphs:
    """Crystals of one data set, assembled into batches as one large graph."""

    def __init__(self, path=os.path.join(HERE, "phonon_graphs.npz"), spectra=os.path.join(HERE, "phonon.npz")):
        g, z = np.load(path), np.load(spectra)
        self.kind, self.atoms, self.edges = g["kind"].astype(np.int32), g["atoms"], g["edges"]
        self.first, self.second, self.distance = g["first"].astype(np.int32), g["second"].astype(np.int32), g["distance"]
        self.properties, self.Y = g["properties"], z["Y"]
        self.part = {k: z[k] for k in ("train", "valid", "test")}
        self.a0 = np.concatenate([[0], np.cumsum(self.atoms)])
        self.e0 = np.concatenate([[0], np.cumsum(self.edges)])

    def batch(self, index):
        shift = np.concatenate([[0], np.cumsum(self.atoms[index])[:-1]])
        at = np.concatenate([np.arange(self.a0[q], self.a0[q + 1]) for q in index])
        ed = np.concatenate([np.arange(self.e0[q], self.e0[q + 1]) for q in index])
        move = np.repeat(shift, self.edges[index])
        return (self.kind[at], np.repeat(np.arange(len(index)), self.atoms[index]).astype(np.int32),
                (self.first[ed] + move).astype(np.int32), (self.second[ed] + move).astype(np.int32), self.distance[ed]), self.Y[index]


def shifted_softplus(x):
    return tf.nn.softplus(x) - np.log(2.0)


class Network(tf.Module):
    def __init__(self, properties, bins, width, layers, seed, cutoff=6.0, filters=32):
        super().__init__()
        rng = tf.random.Generator.from_seed(seed)
        self.properties = tf.constant(properties)
        self.centers = tf.constant(np.linspace(0.8, cutoff, filters), tf.float32)
        self.gamma, self.cutoff, self.layers, self.parameters = 0.5 / (self.centers[1] - self.centers[0]) ** 2, cutoff, layers, []

        def dense(a, b):
            r = np.sqrt(6.0 / (a + b))
            w, c = tf.Variable(rng.uniform((a, b), -r, r)), tf.Variable(tf.zeros(b))
            self.parameters.extend([w, c])
            return lambda x: x @ w + c

        self.element = tf.Variable(rng.normal((len(properties), width)) * 0.5)
        self.parameters.append(self.element)
        self.start = dense(properties.shape[1], width)
        self.blocks = [dict(source=dense(width, width), radial=dense(filters, width), radial2=dense(width, width),
                            update=dense(width, width), update2=dense(width, width)) for _ in range(layers)]
        self.read1, self.read2 = dense(width, 2 * width), dense(2 * width, bins)

    def __call__(self, kind, owner, first, second, distance, crystals):
        v = tf.gather(self.element, kind) + self.start(tf.gather(self.properties, kind))
        basis = tf.exp(-self.gamma * (distance[:, None] - self.centers) ** 2)
        fade = 0.5 * (tf.cos(np.pi * tf.minimum(distance / self.cutoff, 1.0)) + 1.0)[:, None]
        atoms = tf.shape(kind)[0]
        for b in self.blocks:
            message = tf.gather(b["source"](v), second) * b["radial2"](shifted_softplus(b["radial"](basis))) * fade
            total = tf.math.unsorted_segment_sum(message, first, atoms) / 4.0
            v = v + b["update2"](shifted_softplus(b["update"](total)))
        z = tf.math.unsorted_segment_mean(self.read2(tf.nn.relu(self.read1(v))), owner, crystals)
        s = tf.nn.softplus(z)
        return s / tf.reduce_sum(s, 1, keepdims=True)


def loss_value(name, error):
    """Mean over the batch of one of the four losses, from predicted minus true spectra."""
    if name in ("emd", "cdfp2"):
        error = tf.cumsum(error, axis=1)
    per_crystal = tf.reduce_sum(tf.abs(error) if name in ("tv", "emd") else error * error, 1)
    return tf.reduce_mean(per_crystal) * (100.0 if name == "mse" else 1.0)


def main(out, loss="emd", seed=0, epochs=200, batch=32, lr=5e-4, width=64, layers=3):
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    g = Graphs()
    net = Network(g.properties, g.Y.shape[1], width, layers, seed)
    first, second = [tf.Variable(tf.zeros_like(p)) for p in net.parameters], [tf.Variable(tf.zeros_like(p)) for p in net.parameters]
    kinds = [tf.TensorSpec([None], tf.int32)] * 4 + [tf.TensorSpec([None], tf.float32)]

    @tf.function(input_signature=kinds + [tf.TensorSpec([None, None], tf.float32), tf.TensorSpec([], tf.float32)])
    def step(kind, owner, i, j, d, y, n):
        with tf.GradientTape() as tape:
            value = loss_value(loss, net(kind, owner, i, j, d, tf.shape(y)[0]) - y)
        rate = lr * tf.sqrt(1 - 0.999 ** n) / (1 - 0.9 ** n)
        for p, a, b, q in zip(net.parameters, first, second, tape.gradient(value, net.parameters)):
            q = tf.convert_to_tensor(q)
            a.assign(0.9 * a + 0.1 * q)
            b.assign(0.999 * b + 0.001 * q * q)
            p.assign_sub(rate * a / (tf.sqrt(b) + 1e-7))
        return value

    @tf.function(input_signature=kinds + [tf.TensorSpec([], tf.int32)])
    def forward(kind, owner, i, j, d, crystals):
        return net(kind, owner, i, j, d, crystals)

    def predict(index):
        out = []
        for a in range(0, len(index), 64):
            x, _ = g.batch(index[a:a + 64])
            out.append(forward(*x, len(index[a:a + 64])).numpy())
        return np.concatenate(out)

    rng = np.random.default_rng(1000 + seed)
    train, stem = g.part["train"], os.path.join(out, f"G_{loss}_s{seed}")
    best, n, start, history = (np.inf, 0, None), 0, time.time(), []
    for epoch in range(1, epochs + 1):
        order, total = rng.permutation(train), 0.0
        for a in range(0, len(order) - batch + 1, batch):
            x, y = g.batch(order[a:a + batch])
            n += 1
            total += float(step(*x, y, float(n)))
        valid = predict(g.part["valid"])
        value = float(loss_value(loss, tf.constant(valid - g.Y[g.part["valid"]])))
        history.append((epoch, total / (len(order) // batch), value))
        if epoch in SNAPSHOTS or epoch == epochs or value < best[0]:
            test = predict(g.part["test"])
            if epoch in SNAPSHOTS or epoch == epochs:
                test.astype(np.float32).tofile(f"{stem}.snap{epoch}")
            if value < best[0]:
                best = (value, epoch, np.concatenate([valid, test]))
    best[2].astype(np.float32).tofile(stem + ".pred")
    np.savetxt(stem + ".hist", history)
    open(stem + ".meta", "w").write(f"best_epoch {best[1]}\nlast_epoch {epochs}\n")
    print(stem, "best epoch", best[1], "validation", best[0], f"{time.time() - start:.0f} s", "parameters", sum(int(np.prod(p.shape)) for p in net.parameters), flush=True)


if __name__ == "__main__":
    options = dict(a.split("=") for a in sys.argv[2:])
    os.makedirs(sys.argv[1], exist_ok=True)
    main(sys.argv[1], **{k: v if k == "loss" else float(v) if k == "lr" else int(v) for k, v in options.items()})
