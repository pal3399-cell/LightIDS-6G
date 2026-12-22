# LightIDS-6G

Code for the paper:

> Priyanshu, Praneet Saurabh and Pallavi Pallavi, "LightIDS-6G: Compact-by-Construction Boosted Trees for Lightweight Intrusion Detection at the 6G-Aligned IoT Edge," submitted to *IEEE Access*, 2026.

LightIDS-6G is an intrusion detector for IoT edge nodes that is compact by construction. The inputs are mapped to an 8-bit grid before training, so every split threshold is an exact one-byte level. A class-weighted, multi-class gradient-boosted ensemble of shallow trees is trained on this grid, its leaf values can be re-optimized jointly by a global leaf refinement, and the leaves are stored as 8-bit integers in a compact binary format. A stand-alone interpreter that needs only Python and NumPy runs the stored models.

## Contents

All files are in the main folder: the Python scripts, the selected settings (`settings_*.json`), the seed-0 compact models (`model_*.bin`) and `results_rerun.csv`. The scripts create the output folder `runs/`. The datasets are not included; see [`DATASETS.md`](DATASETS.md).

## Installation

Python 3.13 was used for the paper.

```
pip install -r requirements.txt
```

Then download the datasets as described in [`DATASETS.md`](DATASETS.md).

All commands below are run from the main folder. Seeds 0 to 4 are the five paired runs of the paper.

## Main components

| File | Content |
|---|---|
| `datasets.py` | Loaders for NSL-KDD and IoT-23 |
| `boost.py` | **LightIDS-6G**: 8-bit input grid, class-weighted boosting, int8 leaves, compact binary format |
| `refine.py` | Global leaf refinement (L-BFGS, same structure and size) |
| `lightids.py` | Train-then-compress baseline (bagged CART, pruning, threshold quantization, leaf refit) |
| `bench_v2.py` | Stand-alone interpreter and single-flow benchmark (Python + NumPy only) |
| `bench.py` | Interpreter and benchmark for the train-then-compress baseline format |
| `lstm_baseline.py` | LSTM baseline |

## Reproducing the experiments

Replace `<ds>` by `nslkdd` or `iot23`, and `<seed>` by 0, 1, 2, 3 and 4.

**1. Budget selection on the validation split** (Section IV-B, Tables 5 and 6)

```
python val_grid2.py <ds> data/<ds> runs/v2/val2_<ds>.jsonl
python tune_baselines.py <ds> data/<ds> runs/v2/tune_bl_<ds>.jsonl
python val_refine.py <ds> data/<ds> settings_v2_<ds>.json
```

The selected settings are already stored in `settings_v2_<ds>.json` (proposed model) and `settings_<ds>.json` (train-then-compress baseline).

**2. Main results over the five paired runs** (Tables 7, 8, 11, 12 and 13; Figs. 5 to 8 and 10 to 13)

```
python run_v2.py <ds> data/<ds> settings_v2_<ds>.json runs/v2 <seed>
python run_A2.py <ds> data/<ds> <seed>
python run_tuned_bl.py <ds> random <seed>
python run_final.py <ds> data/<ds> settings_<ds>.json runs/final <seed> core
python lstm_baseline.py <ds> data/<ds> settings_<ds>.json runs/final <seed>
python run_refined.py random <seed>
```

**3. Statistics** (paired t-tests, Holm correction and effect sizes; Table 9)

```
python agg_v2.py <ds>
python holm.py <ds>
```

**4. Efficiency: size, latency and memory** (Table 10, Fig. 9)

```
python bench_v2_all.py <ds> data/<ds> runs/bench_<ds>.json
```

Run this on an otherwise idle machine; every model is timed in a fresh single-threaded process.

**5. Unseen attack categories** (leave-one-category-out; Table 14, Fig. 14)

```
python loco_v2.py <ds> data/<ds> settings_v2_<ds>.json runs/loco <seed>
```

**6. Additional NSL-KDD conditions** (official KDDTest+ split and SMOTE; Table 15, Fig. 15)

```
python val_novel.py runs/cond/val_novel.jsonl
python val_smote.py runs/cond/val_smote.jsonl
python run_cond.py official <seed> runs/cond
python run_cond.py smote <seed> runs/cond
python run_official_R.py <seed>
python run_cond_tuned.py <seed>
python run_refined.py official <seed>
python run_refined.py smote <seed>
python run_tuned_bl.py nslkdd official <seed>
python run_tuned_bl.py nslkdd smote <seed>
```

**7. Empirical check of Propositions 1 to 3** (Table 16, Fig. 16)

```
python stab_v2.py <ds> data/<ds> settings_v2_<ds>.json runs/stab_<ds>.json
```

The other scripts (`explore_*.py`, `val_grid.py`, `val_ens.py`, `tune_a.py`, `tune_bc.py`, `bench_all.py`) are the exploratory and tuning runs that led to the final settings.

## Method names in the output

`v2` is LightIDS-6G-S, `v2-A` is LightIDS-6G-A, `v2-A2` is LightIDS-6G-A+, `v2 -grid`, `v2 -cw`, `v2 -int8leaf` and `v2 +FS` are the ablation variants, `XGB-float-small` is the float boosting model with the S budget, `FS+P+Q+KD` is the train-then-compress baseline BCB, and `XGBoost-T`, `LightGBM-T` and `RF-T` are the tuned reference models. `XGBoost`, `LightGBM` and `RF` without the suffix are untuned and are not the values shown in Tables 7 and 8.

## Re-run check

`results_rerun.csv` holds a re-run of `run_v2.py` with the packages in `requirements.txt` (NSL-KDD: seeds 0 to 4; IoT-23: seed 0). On NSL-KDD it gives 99.665 +/- 0.036 % at 170.6 KB for LightIDS-6G-A and 99.603 +/- 0.033 % at 38.8 KB for LightIDS-6G-S, as in Table 7. The other steps were not part of this re-run.

A stored model can be run without XGBoost, on the 8-bit test inputs that `run_v2.py` writes for seed 0:

```
python bench_v2.py model_nslkdd_S.bin runs/v2/models/nslkdd_test_grid.npy
```

## Citation

If you use this code, please cite the paper (see `CITATION.cff`).

## Contact

Pallavi Pallavi (corresponding author), Department of Computer Science and Engineering, Manipal University Jaipur, Jaipur, India. E-mail: pallavi@jaipur.manipal.edu
