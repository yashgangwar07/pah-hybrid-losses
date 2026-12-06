# Data

The scripts read one file, `split.npz`, which holds the fingerprints, charge codes and binned
spectra of the 10,257 PAHdb spectra, already divided into training, validation and test sets.
It is archived with the trained models on Zenodo (see the main README) and should be placed
here as `data/split.npz`.

| Key | Shape | Contents |
|---|---|---|
| `X_train`, `X_val`, `X_test` | (n, 2052) | 2048-bit ECFP (radius 11) followed by the 4-bit charge code [Anion, Cation, Neutral, Dication]; the trication is all zeros |
| `y_train_low`, `y_val_low`, `y_test_low` | (n, 166) | low-frequency half, 11.81 cm^-1 bins up to 1966.37 cm^-1, each row summing to one |
| `y_train_high`, `y_val_high`, `y_test_high` | (n, 144) | high-frequency half from 1966.37 cm^-1, each row summing to one, or all zero for hydrogen-free species |
| `uids_train`, `uids_val`, `uids_test` | (n,) | PAHdb UIDs |

The split is grouped by canonical SMILES, so every charge state of a molecular topology lies in
one set: 7,233 training, 1,509 validation and 1,515 test spectra.
