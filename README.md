# Model compression and group robustness

This project studies how model compression affects worst-group accuracy, the
lowest accuracy across groups of images. The original Waterbirds experiments
used ResNet-18 to compare weight pruning, channel pruning, and INT8 quantization.
The paper-stage follow-up extended the evaluation to CelebA and SpuCo Animals,
with additional Waterbirds experiments on ResNet-50 and MobileViTv3-XS. It
compared dense and channel-pruned models under equal recovery budgets and
measured how classifier refitting and parent weight decay changed the gap.

## Project presentation

The 23-slide presentation covers the original experiments and the paper-stage
follow-up. It ends before the EAAI experiments.
[PDF](output/pdf/ANNDL_23_final.pdf) · [PowerPoint](output/pdf/ANNDL_23_final.pptx)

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

## Journal pilot

The [research implementation plan](JOURNAL_RESEARCH_IMPLEMENTATION_PLAN.md) specifies the studies,
the [journal roadmap](JOURNAL_ROADMAP.md) summarizes the experimental order, and
the [submission review](JOURNAL_IMPROVEMENTS_REVIEW.md) records the results to date.
Run all study training and benchmarks through **Kaggle GPU notebooks**. The
[Waterbirds recovery study](notebooks/journal_01_waterbirds_recovery_kaggle.ipynb)
and the [distillation controls study](notebooks/journal_02_waterbirds_recovery_controls_kaggle.ipynb)
are complete, along with the [matched Waterbirds and tuned DFR study](notebooks/journal_04_waterbirds_matched_dfr_kaggle.ipynb).
The [CelebA development study](notebooks/journal_03_celeba_classifier_replication_kaggle.ipynb)
and the [matched CelebA follow-up](notebooks/journal_05_celeba_matched_dfr_kaggle.ipynb)
are complete. To reproduce the matched follow-up, attach the private Study 03
notebook output to reuse its teachers and return
`journal_study_05.zip`. If CelebA is absent from the mounted inputs, Study 05
downloads the version 2 ZIP directly from Kaggle's public dataset endpoint and
verifies the task metadata before training. It uses Kaggle temporary storage
for the download and extracted images.

The [Waterbirds factorial](notebooks/journal_06_waterbirds_factorial_kaggle.ipynb)
is complete. It used five fresh parent seeds and tested four pruning levels with
matched ERM and Group-DRO recovery. The next phase uses its saved diagnostic
outputs and private feature caches. [Verified results](JOURNAL_IMPROVEMENTS_REVIEW.md#waterbirds-pruning-and-recovery-factorial)

The [Waterbirds classifier mechanism study](notebooks/journal_07_waterbirds_mechanisms_kaggle.ipynb)
is complete for both cohorts. To reproduce it on Kaggle CPU, attach the saved
private Study 04 and Study 06 outputs. If the historical output becomes
unavailable, use the [Study 04 cache recovery notebook](notebooks/journal_04_waterbirds_cache_recovery_kaggle.ipynb).
[Verified Study 07 results](JOURNAL_IMPROVEMENTS_REVIEW.md#waterbirds-threshold-and-classifier-direction-diagnostics)

The [Waterbirds representation probe study](notebooks/journal_08_waterbirds_representation_probes_kaggle.ipynb)
is complete. To reproduce it, use Kaggle CPU and the same Study 04 and Study 06
inputs. [Verified Study 08 results](JOURNAL_IMPROVEMENTS_REVIEW.md#waterbirds-representation-probes)

The [MobileViTv3-XS Waterbirds pilot](notebooks/journal_09_mobilevitv3_waterbirds_kaggle.ipynb)
verified physical pruning on Kaggle GPU. Its retained heads collapsed to a single
predicted class. Preserve the saved parents and recovered models for diagnosis.
[Verified Study 09 results](JOURNAL_IMPROVEMENTS_REVIEW.md#mobilevitv3-xs-waterbirds-pilot)

The [Study 09 repair](notebooks/journal_09_mobilevitv3_waterbirds_kaggle.ipynb)
completed on Kaggle GPU. The lower parent weight decay resolved the one-class
collapse across all five seeds at the original 30-epoch budget.
[Verified repaired results](JOURNAL_IMPROVEMENTS_REVIEW.md#repaired-mobilevitv3-training-baseline)

The 60-epoch duration check is complete. To reproduce, use the same Study 09
notebook in `duration` mode on Kaggle T4 with Internet. It embeds the 30-epoch
reference. [Verified duration results](JOURNAL_IMPROVEMENTS_REVIEW.md#mobilevitv3-parent-training-duration-sensitivity)

The [Study 11 SpuCo Animals notebook](notebooks/journal_11_spuco_animals_kaggle.ipynb)
completed all five matched seeds. It uses the official bird and dog archives,
with the official test split reserved. [Verified Study 11 results](JOURNAL_IMPROVEMENTS_REVIEW.md#spuco-animals-multiclass-replication)

The [Study 12 held-out evaluation](AUDIT.md) completed for all 36 frozen models.
To reproduce it, use the [Study 12 notebook](notebooks/journal_12_locked_heldout_evaluation_kaggle.ipynb)
in receipt-gated test mode with the private Study 05, Study 06, repaired 30-epoch
Study 09, and Study 11 outputs attached.

For Study 01 reproduction, use the original notebook.
Import it on Kaggle and enable the GPU accelerator and Internet. It can download
the saved Phase 3 checkpoints, frozen validation split, and shared files from a
pinned GitHub commit. It fetches Waterbirds images from a pinned dataset mirror
if no matching Kaggle input is attached. It contains the current experiment
source snapshot, runs the three existing seeds, and saves
`journal_study_01.zip` with metrics, paired predictions, a run manifest, and logs.
The primary validation comparison is ISGP versus minimax Taylor under identical
Group-DRO recovery and DFR fitting. The test split is reserved for the finalized
protocol. The following command is the notebook runner's CLI entry point:

```bash
python -m src.journal_pilot --data_root data/waterbirds --val_split_path results/phase3/val_split.json --results_csv results/journal/waterbirds_pilot.csv
```

The pilot compares L1, pooled Taylor, group-minimax Taylor, and balanced-probe
Taylor with and without a background-probe penalty. The score uses Taylor
importance from the gradient of each mean calibration objective. The background
direction is orthogonalized against the task-probe direction in the original
feature coordinates. Orthogonalization is a modeling choice whose value the
penalty ablation tests. Matched recovery arms include ordinary and balanced
BatchNorm (equal calibration sizes), Group-DRO, logit distillation, and projected
distillation with a training-only scalar projection from student features.

The runner uses `val_b` for fixed-regularization probe fitting and `val_a` for
pilot evaluation. It writes per-group accuracy, parameter counts, and convolution
and linear MACs for a preprocessed 224 × 224 input, and prints
the run configuration and training calibration indices. Save stdout with the CSV
to reproduce the run. `--validation_per_group`, `--recovery_samples`, and smaller
`--epochs` can check the pipeline quickly. Use complete validation halves and
the same training budget across arms for research comparisons. Each run requires
a new CSV path.

### CelebA replication

The Kaggle notebook uses KaggleHub to attach version 2 of [CelebFaces Attributes (CelebA) Dataset](https://www.kaggle.com/datasets/jessicali9530/celeba-dataset)
by Jessica Li if no compatible input is already mounted. The notebook checks the image IDs,
`Blond_Hair` and `Male` labels, and partition assignments against a fingerprint of
the official task metadata. This skips the Google Drive download. Keep the data
in your research environment under the official agreement. [CelebA terms](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html)

Use the [official aligned and cropped images, attributes, and partitions](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html).
Place `img_align_celeba/`, `list_attr_celeba.txt`, and `list_eval_partition.txt`
under `data/celeba/`. The loader predicts `Blond_Hair` and forms four groups using
the dataset's `Male` attribute. Keep the files in your research environment
under the source agreement. Share the official download link alongside your code.

```bash
python -m src.train_gdro --dataset celeba --data_root data/celeba --seeds 0 1 2 --augment --train_only
python -m src.journal_pilot --dataset celeba --data_root data/celeba --ckpt_dir checkpoints/celeba --val_split_path results/celeba_val_split.json --augment --results_csv results/journal/celeba_pilot.csv
```

Training creates a separate frozen CelebA validation split and saves checkpoints
under `checkpoints/celeba`. `--train_only` reserves the held-out test evaluation
for the finalized protocol. The ERM trainer also accepts `--dataset celeba` and
`--augment`.

For the backbone replication, pass `--architecture mobilenet_v3_large` to both
commands and use `--ckpt_dir checkpoints/celeba/mobilenet_v3_large` for the pilot.
Compare pruning criteria within each architecture at matched parameter and MAC budgets.

### Folded ONNX DFR

```bash
python -m src.fold_dfr --source checkpoints/dfr_benchmark/gdro_int8_dfr_seed0.onnx --data_root data/waterbirds --out_dir checkpoints/dfr_folded --results_csv results/journal/dfr_folded_seed0.csv
```

This compares the original FP64 head, an FP32 affine-folded multi-head
ensemble, and an approximate mean-logit single head. The CSV records validation
WGA, worst-group ECE with 10 equal-width confidence bins, prediction changes,
artifact size, and interleaved one-thread latency.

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
