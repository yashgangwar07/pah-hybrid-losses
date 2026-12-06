# Result tables behind the paper

These are the tables from which the paper's figures and statistics were computed. The figure
scripts in `paper_figures/` and `pah_losses/reproduce_new_analyses.py` read them directly, so the
figures, the decomposition and the matched-control tests can be regenerated without the models.

| File | Contents | Used for |
|---|---|---|
| `global_low_high_metrics.csv` | whole-region EMD and JSD per loss and half, with standard deviations and standard errors | Section 3.1 |
| `uib_region_emd_raw.csv`, `uib_region_jsd_raw.csv` | UIB-window and whole-region error per loss and half, with standard errors | Figs 1 and 2 |
| `real_conditional_F1.csv` | conditional F1 per loss and band | Fig. 3, Tables 2-5 |
| `random_conditional_F1.csv` | conditional F1 after shuffling true and predicted spectra | Fig. 3 |
| `nan_breakdown_all_losses.csv` | hits, misses, hallucinations and correct absences per loss and band | Tables 2, 4 and 5, Section 3.3 |
| `all_seed_results.csv` | whole-region metrics of every sweep run (loss, alpha, seed, half) | Tables 6 and B1, seed scatter |
| `ensemble_results.csv` | the same for the ensemble of each sweep configuration | Table B1 |
| `zero_high_detection_summary.csv` | per-band detection on all test spectra and on the 1,391 hydrogen-bearing ones | Tables 3, 4 and 7 |

Conditional F1 leaves out spectra where the band is absent from both the truth and the
prediction. EMD values in `all_seed_results.csv` and `ensemble_results.csv` are sums over bins;
all other files give means over bins.

With the evaluated models, the scripts in `pah_losses/` regenerate these tables under the
following names:

| File here | Script | Its output |
|---|---|---|
| `global_low_high_metrics.csv`, `uib_region_emd_raw.csv`, `uib_region_jsd_raw.csv` | `evaluate_metrics.py` | `uib_region_metrics.csv` |
| `real_conditional_F1.csv`, `random_conditional_F1.csv` | `evaluate_metrics.py` | `f1_results.csv` |
| `nan_breakdown_all_losses.csv` | `evaluate_metrics.py` | `peak_categories.csv` |
| `all_seed_results.csv`, `ensemble_results.csv` | `evaluate.py` (on the sweep models) | `per_seed_results.csv`, `ensemble_results.csv` |
| `zero_high_detection_summary.csv` | `zero_high_check.py` | `detection_summary.csv` |
