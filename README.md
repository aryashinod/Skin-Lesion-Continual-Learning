# Class-Incremental Continual Learning for Skin Lesion Classification

Joint project by Arya Shinod and Sreeksha.

A skin lesion classifier that learns 8 lesion types in 4 steps (2 new
types per step) instead of all at once. The problem with learning in steps
is catastrophic forgetting: training on new classes overwrites what the
network knew about the old ones. This repo compares ways of reducing that.

- Data: HAM10000 + ISIC 2019, 8 classes (AKIEC, BCC, BKL, DF, MEL, NV, SCC, VASC)
- Network: DenseNet201 pretrained on ImageNet, with a small classifier on top
- Methods compared: plain fine-tuning, EWC, exemplar replay (herding),
  replay + knowledge distillation, all three, all three plus fixes
  (lower backbone learning rate, weight aligning, class-balanced sampling),
  and training on all classes at once as the upper limit

## Tasks

| Task | Classes |
|---|---|
| 0 | AKIEC, BCC |
| 1 | BKL, DF |
| 2 | MEL, NV |
| 3 | SCC, VASC |

The classes are very unbalanced (NV alone is about half the data), so
balanced accuracy and macro F1 are reported next to plain accuracy.

## Data handling

- ISIC 2019's training set already includes all of HAM10000. The two are
  merged on the image id, so each image is used once.
- HAM10000 has several photos of the same lesion. The split is done by
  lesion, so no lesion appears in both training and test.
- Split per class: 70% train, 10% validation, 20% test. The split is saved
  in `cache/splits.csv` and reused by every run.
- Images are resized once to 256 px (shorter side) and cached, which makes
  each epoch much faster than decoding the original 1024 px files.

## How each run works

For each task, the model trains for a fixed number of epochs (no picking
the best epoch on the test data). After each task it is tested on the test
images of every task so far, giving a table:

    acc[i][j] = test accuracy on task j after learning task i

From it:

- **Average accuracy** = mean of the last row
- **Average forgetting** = for each old task, its best accuracy minus its
  final accuracy, averaged (Chaudhry et al., 2018)

Methods:

- **Replay**: a fixed memory of 2000 training images shared by all seen
  classes, chosen by herding (images whose average feature stays closest
  to the class average). Memory images are mixed into each new task's
  training set.
- **EWC**: after each task, the average squared gradient per weight
  (Fisher information) estimates how important it is. A penalty then
  discourages moving important weights. Online version: one anchor, Fisher
  added up across tasks.
- **Knowledge distillation**: a frozen copy of the model from the end of
  the previous task. The new model is pushed to give the same output
  distribution on the old classes (temperature 2).
- **Weight aligning** (Zhao et al., CVPR 2020): after each task, the last
  layer's weights for the new classes are scaled down to the average size
  of the old classes' weights, so the newest classes do not win every
  prediction.
- Outputs for classes not yet taught are masked out, both in training and
  testing.

## Running it

Easiest is Kaggle: open `notebooks/kaggle_all_runs.ipynb`, turn on GPU T4
and internet, add the two datasets listed at the top, then Save & Run All.

Locally (needs a GPU for real runs):

```bash
pip install -r requirements.txt
export HAM10000_DIR=/path/to/ham10000 ISIC2019_DIR=/path/to/isic2019
python data_preprocessing.py
python train.py --run improved
python train.py --run finetune
python compare.py          # results/summary.md and results/summary.png
```

Runs: `finetune`, `ewc`, `replay`, `replay_kd`, `replay_kd_ewc`,
`improved`, `joint`, `improved_noewc`, `improved_la` (logit adjustment
instead of balanced sampling), `joint_fixed`. Backbones: `densenet201`
(default), `convnext_tiny`, `efficientnet_v2_s`, `dinov2_vitb14`
(`--freeze-blocks N` keeps its first N blocks fixed).

Bigger images: make a second cache and point the run at it, e.g.

```bash
CACHE_DIR=cache384 CACHE_SIZE=440 python data_preprocessing.py
CACHE_DIR=cache384 CACHE_SIZE=440 INPUT_SIZE=384 python train.py --run improved_noewc --backbone convnext_tiny --batch-size 16 --tag 384
```

Frozen pretrained model (the image model is never trained, only a small
classifier on top):

```bash
python frozen_cil.py --backbone dinov2_vitb14
```

This runs three versions: nearest class average (`frozen_ncm`), a linear
head trained task by task with replay of stored feature vectors
(`frozen_head`), and the same head trained on all classes at once
(`frozen_joint`). Options such as `--epochs`, `--memory`,
`--ewc-lambda`, `--lr-backbone` and `--seed` can be changed per run.

Quick check on CPU with fake images:

```bash
python tests/make_fake_data.py /tmp/fake
HAM10000_DIR=/tmp/fake/ham ISIC2019_DIR=/tmp/fake/isic CACHE_DIR=/tmp/fake_cache \
RESULTS_DIR=/tmp/fake_results NUM_WORKERS=0 sh -c '
  python data_preprocessing.py &&
  python train.py --run improved --backbone tiny --no-pretrained --epochs 2 --memory 40'
```

## Results

Version 2 results: see `results/summary.md` after running the notebook.

## Version 1 and what was wrong with it

The first version (Nov 2025) is kept in `results/v1/`. Its training log
showed heavy forgetting. Accuracy on each task's validation images,
after each task:

| After task | Task 0 | Task 1 | Task 2 | Task 3 |
|---|---|---|---|---|
| 0 | 85.4 | | | |
| 1 | 72.5 | 0.0 | | |
| 2 | 31.9 | 11.5 | 50.7 | |
| 3 | 19.1 | 2.6 | 47.0 | 61.0 |

Problems found when going back over it:

1. The forgetting measure in `train.py` never ran: it looked up the
   current task in a record that only held earlier tasks.
2. HAM10000 was loaded twice (it is already inside ISIC 2019), so about
   10,000 images were duplicated and could land in both train and
   validation.
3. "Best epoch" saving used a shallow copy, so the saved model was always
   the last epoch. The reported per-task accuracies were best-epoch
   values of models that were not the ones kept.
4. Knowledge distillation was switched off in the run.
5. Herding chose from only 50 random images per class, so it kept all 50.
   Replay images could also be validation images.
6. Task 1 never learned: validation accuracy dropped to about 0% after its
   first epoch while training accuracy rose. Between the task 0 and task 1
   checkpoints the weights changed by more than their own size (median
   about 140%), so the pretrained features were largely overwritten. The
   likely reason is Adam at 1e-3 on the whole network with EWC too weak to
   hold the weights, but that is not proven. `tools/check_v1_task1.py`
   tests whether a BatchNorm train/eval mismatch caused the 0%.
7. Accuracy alone hid the class imbalance: always guessing the largest
   class would already score 76% on task 0 and 91% on task 1.

## Files

```
config.py                 settings and paths
data_preprocessing.py     merge, de-duplicate, split by lesion, cache images
train.py                  one run (choose with --run)
frozen_cil.py             runs with a frozen pretrained model (DINOv2 etc.)
compare.py                table and plot over all finished runs
models/cicl_model.py      network, replay memory, EWC, distillation, weight aligning
notebooks/                Kaggle notebook that runs everything
tests/make_fake_data.py   tiny fake dataset for checking the code on CPU
tools/check_v1_task1.py   diagnostic for the v1 task 1 collapse
results/v1/               results and Kaggle log of version 1
```
