# pah-hybrid-losses

Code for the paper **"Hybrid loss functions for charge-aware PAH/PANH spectral prediction:
performance on the unidentified infrared bands"** (Y. Gangwar, submitted to *RAS Techniques and
Instruments*).

A fully connected network predicts the infrared spectrum of a polycyclic aromatic hydrocarbon
(PAH), or of its nitrogen-containing analogue (PANH), in one of five charge states, from a
molecular fingerprint and a charge label. The code trains this network with thirteen loss
functions and compares them three ways: on error over each whole half of the spectrum, on error
inside the windows of the unidentified infrared bands (UIBs) at 3.3, 6.2, 7.7, 8.6, 11.2 and
12.7 µm, and on whether each band is detected at all.

| Family | Losses |
|---|---|
| Earth Mover's Distance (EMD) | `EMD`, `EMD_SAM`, `EMD_Cosine`, `EMD_PeakPreservation`, `EMD_Smoothness`, `Sinkhorn_EMD` |
| Jensen–Shannon divergence (JSD) | `JSD`, `JSD_SAM`, `JSD_Cosine`, `JSD_PeakPreservation`, `JSD_Smoothness` |
| Other | `JSD_EMD`, `Cosine_Smoothness` |

A hybrid is `(1 - alpha) * primary + alpha * auxiliary`. The paper uses alpha = 0.7 for the EMD
hybrids, 0.3 for `JSD_SAM`, `JSD_Cosine` and `JSD_PeakPreservation`, 0.5 for `JSD_Smoothness`,
and a fixed 0.5 for `JSD_EMD` and `Cosine_Smoothness`.

## Repository layout

```
pah_losses/        training, evaluation and analysis scripts; common.py holds every shared definition
paper_figures/     scripts that draw Figs 1-4 of the paper
results/paper/     the result tables behind the paper's figures and statistics
data/              place split.npz here (see data/README.md)
```

## Installation

```
git clone https://github.com/yashgangwar07/pah-hybrid-losses.git
cd pah-hybrid-losses
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10 or later. The models were trained with TensorFlow 2; `common.py` registers the
output-normalization layer so that the saved models also load under Keras 3. `inspect_split.py`
needs RDKit (`pip install rdkit`) only when it is given a structure table.

## Data and trained models

The data split and every trained model are archived on Zenodo:

- Split and models: DOI to be added
- This code: DOI to be added (created automatically for each GitHub release)

Unpack the archive so that the repository looks like this:

```
data/split.npz
models/sweep/          {loss}_a<alpha>_{freq}_seed{N}.keras   every alpha-sweep run
models/best_seed/      {loss}_{freq}_seed{N}.keras            the three models per loss that are evaluated, at the adopted alpha
models/baselines/      {loss}_Baseline_{freq}_seed{N}.keras   EMD and JSD baselines used by the window sweeps
```

`freq` is `low` or `high`; alpha is written with `p` for the decimal point, e.g.
`EMD_SAM_a0p7_low_seed0.keras`. The files in `models/best_seed/` are copies of the adopted
configurations with the alpha tag and the `_Baseline` suffix dropped, e.g. `EMD_SAM_low_seed0.keras`
and `JSD_low_seed0.keras`.

## Reproducing the paper

The figures and the statistics of Tables 5-7 need only the tables in `results/paper/`:

```
python paper_figures/make_bars.py
python paper_figures/make_heatmap.py
python paper_figures/make_fig4.py
python pah_losses/reproduce_new_analyses.py results/paper results/derived
```

Everything else needs the split and the models:

| Step | Script | Output |
|---|---|---|
| Dataset composition | `inspect_split.py` | charge, PANH, carbon-count and empty-band breakdowns |
| Alpha sweep | `sweep_alpha.py` | sweep models and the alpha chosen for each hybrid |
| Training at a chosen alpha | `train.py` | `{loss}_a<alpha>_{freq}_seed{N}.keras` |
| Whole-region metrics | `evaluate.py` | per-seed and ensemble metrics |
| UIB, band and detection metrics | `evaluate_metrics.py` | UIB-window error, per-band error, F1, hit/miss counts |
| Hydrogen-free check | `zero_high_check.py` | detection and high-region metrics with and without hydrogen-free species |
| Window and tolerance sweeps | `halfwidth_sweep.py`, `tolerance_sweep.py` | Appendix C |
| Charge-resolved analysis | `charge_analysis.py`, `charge_breakdown.py` | detection and band ratios per charge state |
| Gradient share of each term | `loss_component_scale.py` | Appendix D |
| Alpha re-selection on validation data | `select_alpha_on_validation.py` | alpha chosen on validation vs test |
| Example spectra | `spectra_figure.py` | figure and per-spectrum table |

```
python pah_losses/inspect_split.py          --split-npz data/split.npz --output-dir results/reports
python pah_losses/evaluate.py               --split-npz data/split.npz --models-dir models/sweep     --output-dir results/reports
python pah_losses/evaluate_metrics.py       --split-npz data/split.npz --models-dir models/best_seed --output-dir results/reports
python pah_losses/zero_high_check.py        --split-npz data/split.npz --models-dir models/best_seed --output-dir results/zero_high_check
python pah_losses/halfwidth_sweep.py        --split-npz data/split.npz --models-dir models/baselines --output-dir results/reports
python pah_losses/tolerance_sweep.py        --split-npz data/split.npz --models-dir models/baselines --output-dir results/reports
python pah_losses/charge_breakdown.py       --split-npz data/split.npz --models-dir models/best_seed --output-dir results/reports
python pah_losses/loss_component_scale.py   --split-npz data/split.npz --models-dir models/best_seed --output-dir results/reports
python pah_losses/select_alpha_on_validation.py --split-npz data/split.npz --models-dir models/sweep --output-dir results/reports
python pah_losses/spectra_figure.py         --split-npz data/split.npz --models-dir models/best_seed --output-dir results/figures
```

Every script prints its options with `--help`. Training from scratch:

```
python pah_losses/train.py --loss EMD_SAM --alpha 0.7 --seeds 0 1 2 --split-npz data/split.npz --models-dir models/sweep
python pah_losses/train.py --loss JSD_Baseline --seeds 0 1 2 --split-npz data/split.npz --models-dir models/baselines
```

## Conventions that matter for the numbers

- Each half of every spectrum sums to one: 166 low-frequency bins and 144 high-frequency bins of
  width 11.81 cm^-1, split at 1966.37 cm^-1. The 810 hydrogen-free species (124 in the test set)
  have an all-zero high half.
- `evaluate.py` and the sweep tables report the EMD summed over bins; the UIB, region and band
  metrics report it averaged over bins.
- Peak detection divides each spectrum by its total over both halves and takes the prominence
  threshold from the half as stored, so the effective threshold is 20 per cent of the true half's
  maximum. The window sweeps detect on the spectra as stored (10 per cent); add
  `--detection-normalization two_half_total` to run them at the main threshold.
- Every reported value is the average prediction of three models (seeds 0-2, i.e. random seeds
  42-44). `EMD_PeakPreservation` has two further sweep runs, which enter only the alpha selection.

## Citation

Please cite the paper and this code; `CITATION.cff` holds the software citation, and GitHub's
"Cite this repository" button formats it.

## Licence

MIT; see `LICENSE`. The spectra come from the NASA Ames PAH IR Spectroscopic Database (PAHdb,
computational version 4.00); please also cite and acknowledge PAHdb as its website requests.
