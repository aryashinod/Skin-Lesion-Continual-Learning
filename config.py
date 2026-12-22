"""
Settings for class-incremental continual learning on skin lesion images.

Paths can be set with environment variables, so the same code runs on
Kaggle and on a local machine. Training options can also be changed from
the command line in train.py.
"""

import os

# Where the raw datasets are (Kaggle input paths by default)
HAM10000_DIR = os.environ.get("HAM10000_DIR", "/kaggle/input/skin-cancer-mnist-ham10000")
ISIC2019_DIR = os.environ.get(
    "ISIC2019_DIR", "/kaggle/input/isic-2019-skin-lesion-images-for-classification"
)

# Resized copies of the images and the fixed train/val/test split
CACHE_DIR = os.environ.get("CACHE_DIR", "cache")
SPLIT_FILE = os.path.join(CACHE_DIR, "splits.csv")

RESULTS_DIR = os.environ.get("RESULTS_DIR", "results")
MODEL_SAVE_DIR = os.environ.get("MODEL_SAVE_DIR", "models/checkpoints")

# Classes. HAM10000 has no SCC; ISIC 2019 calls actinic keratosis "AK".
CLASSES = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "SCC", "VASC"]
NUM_CLASSES = len(CLASSES)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

HAM_TO_CLASS = {
    "akiec": "AKIEC", "bcc": "BCC", "bkl": "BKL", "df": "DF",
    "mel": "MEL", "nv": "NV", "vasc": "VASC",
}
ISIC_FOLDER_TO_CLASS = {
    "AK": "AKIEC", "BCC": "BCC", "BKL": "BKL", "DF": "DF",
    "MEL": "MEL", "NV": "NV", "SCC": "SCC", "VASC": "VASC",
}

# Tasks: classes are added two at a time, in this order
NUM_TASKS = 4
CLASS_ORDER = [0, 1, 2, 3, 4, 5, 6, 7]

# Split (done per class, keeping all images of one lesion on the same side)
TEST_FRACTION = 0.2
VAL_FRACTION = 0.1
SPLIT_SEED = 42

# Images
CACHE_SIZE = int(os.environ.get("CACHE_SIZE", 256))  # shorter side of the cached copy
INPUT_SIZE = int(os.environ.get("INPUT_SIZE", 224))  # size the network sees
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# Training
BATCH_SIZE = 32
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", 4))
EPOCHS_PER_TASK = 10
LR_HEAD = 1e-3
LR_BACKBONE = 1e-3
WEIGHT_DECAY = 1e-4
SEED = 0

# Replay: one fixed memory budget shared by all classes seen so far
MEMORY_SIZE = 2000
HERDING_POOL = 3000   # most images per class looked at when picking exemplars

# EWC
EWC_LAMBDA = 1000.0
FISHER_SAMPLES = 500  # images used to estimate how important each weight is

# Knowledge distillation (on the old classes only)
KD_LAMBDA = 1.0
KD_TEMPERATURE = 2.0


def task_classes(task_id, class_order=CLASS_ORDER, num_tasks=NUM_TASKS):
    """Class indices that are new in a given task."""
    per_task = len(class_order) // num_tasks
    return class_order[task_id * per_task:(task_id + 1) * per_task]
