# Data

`split.npz` holds the fingerprints, charge codes and binned spectra of the 10,257 PAHdb spectra,
already divided into training, validation and test sets. Every script reads it from here.
Load it with `np.load('data/split.npz', allow_pickle=True)`, since the UID arrays are stored as
Python strings.

| Key | Shape | Contents |
|---|---|---|
| `X_train`, `X_val`, `X_test` | (n, 2052) | 2048-bit ECFP (radius 11) followed by the 4-bit charge code [Anion, Cation, Neutral, Dication]; the trication is all zeros |
| `Y_train_low`, `Y_val_low`, `Y_test_low` | (n, 166) | low-frequency half, 11.81 cm^-1 bins up to 1966.37 cm^-1, each row summing to one |
| `Y_train_high`, `Y_val_high`, `Y_test_high` | (n, 144) | high-frequency half from 1966.37 cm^-1, each row summing to one, or all zero for hydrogen-free species |
| `uids_train`, `uids_val`, `uids_test` | (n,) | PAHdb UID of each spectrum, written `UID_<number>`, so every row can be traced to its PAHdb entry |

The split is grouped by canonical SMILES, so every charge state of a molecular topology lies in
one set: 7,233 training, 1,509 validation and 1,515 test spectra. All arrays are float32.

## How the split was built

The spectra are the computed spectra of PAHdb, computational version 4.00. For each species the
harmonic line list was binned into 11.81 cm^-1 bins (bin width from Knuth's rule), and the two
halves either side of 1966.37 cm^-1 were each normalized to unit sum. The input is a 2048-bit
ECFP of radius 11, computed with RDKit from the species' structure, followed by the 4-bit charge
code. Species were assigned to the three sets with scikit-learn's `GroupShuffleSplit`, grouped by
canonical SMILES, so that all charge states of one molecule share a set. Section 2.1 of the
paper gives the dataset's composition.
