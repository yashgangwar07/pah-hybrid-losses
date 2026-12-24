"""Build phonon_graphs.npz: atoms, neighbor pairs and distances of every crystal, for graph_network.py. Needs ase and mendeleev.

usage: python phonon_graphs.py path/to/phononDoS_tutorial/data phonon_graphs.npz"""
import ast
import sys
import numpy as np
import pandas as pd
from ase import Atoms
from ase.neighborlist import neighbor_list
from phonon_features import element_table

CUTOFF, MOST = 6.0, 24


def pairs(s):
    """Central atom, neighbor and distance for the closest MOST neighbors of each atom within CUTOFF."""
    atoms = Atoms(numbers=s["numbers"], positions=s["positions"], cell=s["cell"], pbc=True)
    i, j, d = neighbor_list("ijd", atoms, CUTOFF)
    o = np.lexsort((d, i))
    i, j, d = i[o], j[o], d[o]
    rank = np.arange(len(i)) - np.searchsorted(i, i)
    keep = rank < MOST
    return i[keep], j[keep], d[keep]


if __name__ == "__main__":
    folder, out = sys.argv[1:3]
    S = [ast.literal_eval(s) for s in pd.read_csv(folder + "/data.csv").structure]
    elements = sorted({z for s in S for z in s["numbers"]})
    T = element_table(elements).values.astype(float)
    T = (T - T.mean(0)) / T.std(0)
    column = {z: q for q, z in enumerate(elements)}
    kind, atoms, first, second, distance, edges = [], [], [], [], [], []
    for s in S:
        i, j, d = pairs(s)
        kind.append([column[z] for z in s["numbers"]])
        atoms.append(len(s["numbers"]))
        first.append(i)
        second.append(j)
        distance.append(d)
        edges.append(len(i))
    np.savez_compressed(out, kind=np.concatenate(kind).astype(np.int16), atoms=np.array(atoms, np.int32), first=np.concatenate(first).astype(np.int16),
                        second=np.concatenate(second).astype(np.int16), distance=np.concatenate(distance).astype(np.float32),
                        edges=np.array(edges, np.int32), elements=np.array(elements, np.int16), properties=T.astype(np.float32))
    print(len(S), "crystals", sum(atoms), "atoms", sum(edges), "pairs")
