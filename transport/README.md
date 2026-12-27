# Why networks trained with optimal transport lose spectral lines

Code and results for the study of transport losses (Wasserstein-1, squared transport, Wasserstein-2) against
bin-by-bin losses (total variation, mean squared error, Kullback-Leibler, Jensen-Shannon) on two data sets:
the 10,257 infrared spectra of this repository and 1,522 phonon densities of states. The benchmark of thirteen
losses that opens the paper is in `../pah_losses` and `../results/paper`.

In short: the prediction that a transport loss asks for contains the narrow lines, but a transport loss teaches
output wave number `k` at a rate proportional to `1/k^2`, so a trained network stops before it reaches them.

## Files

| File | What it does |
|---|---|
| `core.py` | data loading, output modes, and every measure used in the paper |
| `kernel_model.py` | kernel regression for any training time, ridge or mixture of the two geometries, in closed form |
| `kernel_w1.py` | kernel regression with the Wasserstein-1 loss, solved to its global optimum |
| `check_theory.py` | verifies the identities of the paper numerically, in a second |
| `optimal_predictions.py` | the prediction each loss asks for, from similar training molecules and without a network |
| `trainer/` | the compiled trainer used for all fully connected networks, its input writer, and the settings of every run (`jobs.txt`) |
| `train_networks.py` | the same trainings in plain TensorFlow, slower and easier to read; also saves the weights |
| `compare_rerun.py` | compares a network trained with `train_networks.py` with the stored results |
| `phonon_features.py`, `phonon_graphs.py` | build `phonon.npz` and `phonon_graphs.npz` from the published phonon data |
| `graph_network.py` | graph network for the phonon data |
| `benchmark.py` | summarizes the thirteen-loss benchmark from `../results/paper` for Fig. 1 and Table IV |
| `penalty.py` | effect of the weight penalty, of averaging networks, and of retraining (Table II) |
| `charge_ratio.py` | the ionized share of a PAH population read from a band ratio with predicted libraries |
| `threshold_check.py` | how the band counts of single networks depend on the detection threshold (Sec. II C) |
| `collect.py` | condenses the trainer's raw output into `../results/transport` |
| `make_results.py`, `phonon.py` | compute every number and table |
| `make_figures.py` | draws the figures |

## From the stored results

The measures and learning curves of every network, and the test predictions of one network of each kind, are in
`../results/transport`, so the numbers and figures can be remade without training anything:

```
pip install -r ../requirements.txt
python make_results.py kernel_cache.npz     # about ten minutes; needs about 3 GB of memory
python benchmark.py
python charge_ratio.py
python make_figures.py figures
```

The files `fig1.pdf` to `fig8.pdf` carry the numbers of the figures in the paper.

`phonon.py` needs the raw output of the phonon trainings, which take about twenty minutes on two cores.

## From scratch

```
cd trainer
./build.sh                                   # needs g++, Intel MKL and a processor with AVX-512
python make_input.py inputs
./run_jobs.sh 2                              # every network of the paper on two cores: about four hours
cd ..
for l in mse cdfp2 tv emd; do for s in 0 1; do python graph_network.py trainer/runs loss=$l seed=$s; done; done
python collect.py trainer/runs ../results/transport
python make_results.py kernel_cache.npz
python kernel_w1.py kernel_cache.npz
python phonon.py trainer/runs
python penalty.py trainer/runs
python make_figures.py figures
```

Without such a processor, `train_networks.py` trains the main networks with TensorFlow and writes files in the
same format. To repeat two of them and compare them with the stored values:

```
python train_networks.py --loss W1 --seed 0 --out runs/my_W1
python train_networks.py --loss TV --seed 0 --out runs/my_TV
python compare_rerun.py runs/my_W1 W1 runs/my_TV TV
```

The settings in `jobs.txt` include `bf16=1`: the compiled trainer uses 16-bit (bfloat16) matrix products with 32-bit
weights.

## Names of the runs

`M_` main comparison, `H_` five times the learning rate, `B_k30` squared transport loss plus 30 times the mean
squared error, `T_k30` Wasserstein-1 plus 30 times the total variation, `S_`/`S2_` total variation first and
Wasserstein-1 last (half and full length), `P_` weight penalty of the benchmark, `Q3_` and `Q10_` 3.33 and 10 times that penalty, `U_` high-frequency half,
`X_` phonon networks on descriptors, `G_` phonon graph networks, `L_` phonon networks at other learning rates.
Losses: `emd` Wasserstein-1, `cdfp2` squared transport, `w2` Wasserstein-2, `tv`, `mse`, `kl`, `jsd`, and `sob05`
with rates `mu_k^(1/2)`.

## Phonon data

`phonon.npz` and `phonon_graphs.npz` are derived from the data folder of
[phononDoS_tutorial](https://github.com/ninarina12/phononDoS_tutorial) (MIT licence), which holds the densities of
states of Petretto et al., *Sci. Data* 5, 180065 (2018), with the split of Chen et al., *Adv. Sci.* 8, 2004214 (2021).
Please cite both if you use them.
