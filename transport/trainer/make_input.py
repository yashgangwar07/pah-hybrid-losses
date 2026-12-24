"""Write the trainer's input files low.bin, high.bin and phonon.bin. usage: python make_input.py OUT_FOLDER"""
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def write_sparse(path, sets):
    with open(path, "wb") as f:
        np.array([sets[0][0].shape[1], sets[0][1].shape[1]], np.int32).tofile(f)
        for X, Y in sets:
            r, c = np.nonzero(X)
            pointer = np.concatenate([[0], np.cumsum(np.bincount(r, minlength=len(X)))]).astype(np.int32)
            np.array([len(X), len(c)], np.int32).tofile(f)
            pointer.tofile(f)
            c.astype(np.int32).tofile(f)
            Y.astype(np.float32).tofile(f)


def write_dense(path, sets):
    with open(path, "wb") as f:
        np.array([sets[0][0].shape[1], sets[0][1].shape[1]], np.int32).tofile(f)
        for X, Y in sets:
            np.array([len(X), -1], np.int32).tofile(f)
            X.astype(np.float32).tofile(f)
            Y.astype(np.float32).tofile(f)


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    d = np.load(os.path.join(HERE, "..", "..", "data", "split.npz"), allow_pickle=True)
    for half in ("low", "high"):
        write_sparse(f"{out}/{half}.bin", [(d["X_" + p], d[f"Y_{p}_{half}"]) for p in ("train", "val", "test")])
    z = np.load(os.path.join(HERE, "..", "phonon.npz"))
    write_dense(f"{out}/phonon.bin", [(z["X"][z[p]], z["Y"][z[p]]) for p in ("train", "valid", "test")])
