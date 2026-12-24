# pah-hybrid-losses

[![Code DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24886448.svg)](https://doi.org/10.5281/zenodo.24886448)
[![Models DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24889804.svg)](https://doi.org/10.5281/zenodo.24889804)

Code for the paper **"Why networks trained with optimal transport lose spectral lines"** (Y. Gangwar).
This page describes the paper's benchmark of thirteen loss functions (Sec. II). The tests that explain it
(Secs. III to VI) are described in [transport/README.md](transport/README.md).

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
paper_figures/     overview figures of the benchmark
results/paper/     the result tables of the benchmark
transport/         the tests that explain the benchmark, and every figure of the paper
results/transport/ their numbers, learning curves and predictions
data/              split.npz, the training, validation and test data (see data/README.md)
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

The data split is in this repository as `data/split.npz`. The trained models are archived on
Zenodo:

- Evaluated models: [doi:10.5281/zenodo.24889804](https://doi.org/10.5281/zenodo.24889804)
- This code: [doi:10.5281/zenodo.24886448](https://doi.org/10.5281/zenodo.24886448) (always
  resolves to the latest release; each release also has its own version DOI)

The models record holds the 78 evaluated models: three seeds for each of the thirteen losses and
both halves of the spectrum, at the adopted alpha. Download `models.zip` and unzip it in the
repository root, so that the models sit in

```
models/evaluated/       {loss}_{freq}_seed{N}.keras
```

The record also holds `new_models.zip`, twelve of the networks of the study in `transport/`, and
`network_outputs.zip`, the raw predictions of all of them. Each comes with its own README.

In the names of the evaluated models, `freq` is `low` or `high`, e.g. `EMD_SAM_low_seed0.keras` or `JSD_high_seed2.keras`. The
models of the alpha sweep are not archived; the whole-region metrics of every sweep run are in
`results/paper/all_seed_results.csv` and `results/paper/ensemble_results.csv`, from which the alpha
selection and the matched-control tests are computed. The sweep models are available from the
author on request.

## Reproducing the paper

The overview figures and the statistics of Tables V and S4 need only the tables in `results/paper/`:

```
python paper_figures/make_bars.py
python paper_figures/make_heatmap.py
python paper_figures/make_fig4.py
python pah_losses/reproduce_new_analyses.py results/paper results/derived
python pah_losses/synthetic_checks.py
```

`synthetic_checks.py` reproduces the synthetic-spectrum and Sinkhorn checks at the end of
Sec. S5 of the Supplemental Material and needs neither the data nor the models.

Everything else needs the split and the models:

| Step | Script | Output |
|---|---|---|
| Dataset composition | `inspect_split.py` | charge, PANH, carbon-count and empty-band breakdowns |
| Alpha sweep (trains the sweep models) | `sweep_alpha.py` | sweep models and the alpha chosen for each hybrid |
| Training at a chosen alpha | `train.py` | `{loss}_a<alpha>_{freq}_seed{N}.keras` |
| Whole-region metrics of sweep models | `evaluate.py` | per-seed and ensemble metrics |
| UIB, band and detection metrics | `evaluate_metrics.py` | UIB-window error, per-band error, F1, hit/miss counts |
| Hydrogen-free check | `zero_high_check.py` | detection and high-region metrics with and without hydrogen-free species |
| Window and tolerance sweeps | `halfwidth_sweep.py`, `tolerance_sweep.py` | Supplemental Material, Sec. S2 |
| Charge-resolved analysis | `charge_analysis.py`, `charge_breakdown.py` | detection and band ratios per charge state |
| Gradient share of each term | `loss_component_scale.py` | Supplemental Material, Sec. S5 |
| Alpha re-selection on validation data (needs sweep models) | `select_alpha_on_validation.py` | alpha chosen on validation vs test |
| Example spectra | `spectra_figure.py` | figure and per-spectrum table |

```
python pah_losses/inspect_split.py          --split-npz data/split.npz --output-dir results/reports
python pah_losses/evaluate_metrics.py       --split-npz data/split.npz --models-dir models/evaluated --output-dir results/reports
python pah_losses/zero_high_check.py        --split-npz data/split.npz --models-dir models/evaluated --output-dir results/zero_high_check
python pah_losses/halfwidth_sweep.py        --split-npz data/split.npz --models-dir models/evaluated --output-dir results/reports
python pah_losses/tolerance_sweep.py        --split-npz data/split.npz --models-dir models/evaluated --output-dir results/reports
python pah_losses/charge_breakdown.py       --split-npz data/split.npz --models-dir models/evaluated --output-dir results/reports
python pah_losses/loss_component_scale.py   --split-npz data/split.npz --models-dir models/evaluated --output-dir results/reports
python pah_losses/spectra_figure.py         --split-npz data/split.npz --models-dir models/evaluated --output-dir results/figures
```

`sweep_alpha.py`, `evaluate.py` and `select_alpha_on_validation.py` work on the sweep models, which you
can retrain with the commands below. Every script prints its options with `--help`. Training from
scratch:

```
python pah_losses/train.py --loss EMD_SAM --alpha 0.7 --seeds 0 1 2 --split-npz data/split.npz --models-dir models/sweep
python pah_losses/train.py --loss JSD_Baseline --seeds 0 1 2 --split-npz data/split.npz --models-dir models/baselines
```

## Why transport losses lose lines

The folder `transport/` holds the main part of the paper. It asks why networks trained on the EMD miss narrow
bands and finds that the optimum of the loss is not to blame: the EMD-optimal prediction, built from similar training
molecules without a network, keeps the bands. The networks miss them because a transport loss teaches fine structure
at a rate that falls as the inverse square of its wave number. `transport/README.md` explains the files and how to
remake every number and figure.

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

Please cite the paper, this code (doi:10.5281/zenodo.24886448) and, if you use the trained
models, the models record (doi:10.5281/zenodo.24889804). `CITATION.cff` holds the software
citation, and GitHub's "Cite this repository" button formats it.

## Licence

MIT; see `LICENSE`. The spectra come from the NASA Ames PAH IR Spectroscopic Database (PAHdb,
computational version 4.00); please also cite and acknowledge PAHdb as its website requests.
