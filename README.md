# Compression vs. group robustness (Waterbirds, ResNet-18)

Phase 1: baseline pipeline (data, eval harness, ERM ResNet-18).

## Kaggle
Open `notebooks/phase1_kaggle.ipynb`, set GPU, and either attach Waterbirds as an
input dataset or turn Internet on (the notebook downloads it). It verifies the
data, trains 3 seeds and summarizes test results.

## Kaggle (automated)
```
notebooks/push_to_kaggle.sh      # upload + start a private GPU run (needs ~/.kaggle/kaggle.json)
notebooks/fetch_from_kaggle.sh   # when finished: copy results/ and checkpoints/ back
```
`results/` (CSVs, plots) is committed to the repo. Checkpoints (~45 MB each) are
normally kept out of Git. The Phase 3 handoff includes three Group-DRO
checkpoints on the experiment branch.

## Phase 3 handoff

Use the `phase3-robust-compression` branch. The notebook is
`notebooks/phase3_kaggle.ipynb`. The exported metrics, frozen validation
split, and size and latency scatter plot are in `results/phase3/`.
The CSV also includes earlier runs. The four plots named `erm_group_acc.png`
and `phase2_*.png` came from earlier phases.

The three `checkpoints/gdro_seed*.pt` files are the Group-DRO starting points.
With the Waterbirds data available at `data/waterbirds`, these commands
reproduce the FP32 and randomly calibrated INT8 DFR evaluations using the
saved validation split. Run them from the repository root.

```bash
python -m src.dfr --data_root data/waterbirds --method gdro --comp none --val_split_path results/phase3/val_split.json --results_csv results/phase3_recheck.csv
python -m src.dfr --data_root data/waterbirds --method gdro --comp int8_random --val_split_path results/phase3/val_split.json --results_csv results/phase3_recheck.csv
```

The original three-seed mean test worst-group accuracy was 87.38% for FP32
and 86.99% for INT8. The logged size and latency omit the DFR ensemble.

Run the end-to-end comparison with:

```bash
python -m src.benchmark_dfr --data_root data/waterbirds
```

It packages the 20 fitted DFR heads with each backbone into one ONNX file,
checks the probabilities against scikit-learn on `val_a`, and records test
accuracy and the difference from the original Phase 3 WGA in
`results/phase3/dfr_benchmark.csv`. Both models are timed with the same ONNX
Runtime CPU provider and one thread. Latency covers complete inference from a
preprocessed batch of one through the DFR probabilities. The benchmark
saves the ONNX files under `checkpoints/dfr_benchmark/`.

## Data
```
# download (~492 MB) from the Hugging Face mirror grodino/waterbirds (a 1:1
# conversion of the official release) + verify split/group counts and files
python -m src.prepare_data --data_root data --download
# -> dataset root is data/waterbirds
# (--source stanford uses the original tarball URL, which is often unreachable)
# or verify an existing copy
python -m src.prepare_data --data_root /path/to/waterbird_complete95_forest2water2
```
Expected train group counts: 3498 / 184 / 56 / 1057 (val 467/466/133/133,
test 2255/2255/642/642).

## Run (local)
```
pip install -r requirements.txt
python -m src.train_erm --data_root /path/to/waterbirds_v1.0 --seed 0
python -m src.train_erm --data_root /path/to/waterbirds_v1.0 --seed 1
python -m src.train_erm --data_root /path/to/waterbirds_v1.0 --seed 2
pytest tests
```
Results append to `results/results.csv`
(`model,seed,split,overall,g0..g3,wga,size_mb,latency_ms`).

Groups: `g = 2*y + place` -> g0 landbird/land, g1 landbird/water,
g2 waterbird/land, g3 waterbird/water. Rare: g1 and g2.

Rules: select checkpoints by val WGA; test only for final eval; latency always
measured on CPU, 1 thread, batch 1 (INT8 is CPU-only).
