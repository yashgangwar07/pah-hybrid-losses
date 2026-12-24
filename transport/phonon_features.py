"""Build phonon.npz: elemental and structural descriptors, unit-sum densities of states and the published split.

The input is the data folder of https://github.com/ninarina12/phononDoS_tutorial (MIT license), which holds the phonon
densities of states of Petretto et al., Sci. Data 5, 180065 (2018), on 51 points from 0 to 1000 cm-1.
Needs ase and mendeleev.

usage: python phonon_features.py path/to/phononDoS_tutorial/data phonon.npz"""
import ast
import sys
import numpy as np
import pandas as pd
from ase import Atoms
from ase.neighborlist import neighbor_list
from mendeleev import element

PROPERTIES = ["atomic_weight", "en_pauling", "covalent_radius_cordero", "atomic_volume", "electron_affinity",
              "dipole_polarizability", "melting_point", "density", "period", "group_id", "vdw_radius", "boiling_point"]


def element_table(numbers):
    rows = {}
    for z in numbers:
        e = element(int(z))
        r = []
        for p in PROPERTIES:
            try:
                r.append(float(getattr(e, p)))
            except (TypeError, ValueError, AttributeError):
                r.append(np.nan)
        try:
            r.append(float(e.ionenergies[1]))
        except (KeyError, TypeError):
            r.append(np.nan)
        r.append(float(e.nvalence()) if e.nvalence() else np.nan)
        rows[z] = r
    T = pd.DataFrame(rows, index=PROPERTIES + ["ionization_energy", "valence_electrons"]).T
    T = T.fillna(T.median())
    T["inverse_root_mass"] = T.atomic_weight ** -0.5
    return T


def descriptors(s, T):
    z = np.array(s["numbers"])
    atoms = Atoms(numbers=z, positions=s["positions"], cell=s["cell"], pbc=True)
    P, n, col = T.loc[z].values, len(z), list(T.columns)
    m, r = P[:, col.index("atomic_weight")], P[:, col.index("covalent_radius_cordero")] / 100.0
    i, j, d = neighbor_list("ijd", atoms, 6.0)
    strength = np.exp(-(d - r[i] - r[j]) / 0.37)
    pair = np.sqrt(10.0 * strength * (1 / m[i] + 1 / m[j]))
    single = np.sqrt(10.0 * np.bincount(i, weights=strength, minlength=n) / m)
    nearest = np.array([d[i == q].min() if (i == q).any() else 6.0 for q in range(n)])
    coordination = np.bincount(i, weights=1 / (1 + np.exp((d / (r[i] + r[j]) - 1.25) * 16)), minlength=n)
    volume = abs(np.linalg.det(np.array(s["cell"]))) / n
    return np.concatenate([
        P.mean(0), P.std(0), P.min(0), P.max(0),
        np.histogram(pair, bins=np.linspace(0, 1.0, 33), weights=strength)[0] / n,
        np.histogram(d, bins=np.linspace(1.5, 6.0, 24))[0] / n,
        np.histogram(single, bins=np.linspace(0, 2.0, 33))[0] / n,
        [single.mean(), single.std(), single.min(), single.max(), nearest.mean(), nearest.std(), nearest.min(),
         coordination.mean(), coordination.std(), coordination.min(), coordination.max(), volume, m.sum() / n / volume,
         n, len(set(z)), pair.max() if len(pair) else 0.0]])


if __name__ == "__main__":
    folder, out = sys.argv[1:3]
    df = pd.read_csv(folder + "/data.csv")
    S = [ast.literal_eval(s) for s in df.structure]
    Y = np.array([ast.literal_eval(s) for s in df.phdos], float)
    T = element_table(sorted({z for s in S for z in s["numbers"]}))
    F = np.array([descriptors(s, T) for s in S])
    composition = np.zeros((len(S), 101))
    for q, s in enumerate(S):
        for z in s["numbers"]:
            composition[q, z] += 1 / len(s["numbers"])
    X = np.concatenate([F, np.sqrt(composition[:, composition.sum(0) > 0])], 1)
    split = {k: np.loadtxt(f"{folder}/idx_{k}.txt", dtype=int) for k in ("train", "valid", "test")}
    a, b = X[split["train"]].mean(0), X[split["train"]].std(0)
    Z = np.clip((X - a) / np.where(b > 1e-9, b, 1), -5, 5) * (b > 1e-9)
    np.savez_compressed(out, X=Z.astype(np.float32), Y=(Y / Y.sum(1, keepdims=True)).astype(np.float32),
                        frequency=np.array(ast.literal_eval(df.phfreq[0])), material=df.mp_id.values.astype(str), **split)
    print(X.shape, {k: len(v) for k, v in split.items()})
