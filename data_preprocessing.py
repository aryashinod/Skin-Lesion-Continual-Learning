"""
Data preparation for HAM10000 + ISIC 2019.

ISIC 2019's training set already contains every HAM10000 image (same
ISIC_xxxxxxx file names). Joining the two lists naively counts those
images twice, so here they are merged on the image id. HAM10000 is still
useful because its metadata gives a lesion id for each image, and several
images can show the same lesion. All images of one lesion are kept on the
same side of the train/val/test split, so the model is never tested on a
lesion it has already seen in training.

Run this once before training:
    python data_preprocessing.py
It writes cache/splits.csv and resized copies of the images to cache/images.
"""

import os
import glob
import argparse
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

import config


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def image_id_from_path(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    return stem.replace("_downsampled", "")


def find_images(root):
    """Map image id -> path for every image file under root."""
    found = {}
    for dirpath, _, files in os.walk(root):
        for name in files:
            if name.lower().endswith(IMAGE_EXTENSIONS):
                found.setdefault(image_id_from_path(name), os.path.join(dirpath, name))
    return found


def load_ham10000(data_dir):
    """HAM10000 rows: image_id, label, lesion_id, path."""
    csvs = glob.glob(os.path.join(data_dir, "**", "HAM10000_metadata.csv"), recursive=True)
    if not csvs:
        print(f"HAM10000 metadata not found under {data_dir}")
        return pd.DataFrame(columns=["image_id", "label", "lesion_id", "path"])

    meta = pd.read_csv(csvs[0])
    images = find_images(data_dir)
    rows = []
    for _, r in meta.iterrows():
        cls = config.HAM_TO_CLASS.get(str(r["dx"]).lower())
        path = images.get(r["image_id"])
        if cls is None or path is None:
            continue
        rows.append({
            "image_id": r["image_id"],
            "label": config.CLASS_TO_IDX[cls],
            "lesion_id": r["lesion_id"],
            "path": path,
        })
    return pd.DataFrame(rows)


def load_isic2019(data_dir):
    """ISIC 2019 rows from the class folders (AK, BCC, ...)."""
    rows = []
    for folder, cls in config.ISIC_FOLDER_TO_CLASS.items():
        class_dir = os.path.join(data_dir, folder)
        if not os.path.isdir(class_dir):
            continue
        for name in sorted(os.listdir(class_dir)):
            if name.lower().endswith(IMAGE_EXTENSIONS):
                rows.append({
                    "image_id": image_id_from_path(name),
                    "label": config.CLASS_TO_IDX[cls],
                    "path": os.path.join(class_dir, name),
                })
    df = pd.DataFrame(rows, columns=["image_id", "label", "path"])

    # If the official metadata file is there, it has lesion ids for most images
    df["lesion_id"] = pd.Series([None] * len(df), dtype=object)
    for csv_path in glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True):
        meta = pd.read_csv(csv_path, nrows=5)
        if {"image", "lesion_id"}.issubset(meta.columns):
            meta = pd.read_csv(csv_path)[["image", "lesion_id"]]
            meta["image"] = meta["image"].map(lambda s: s.replace("_downsampled", ""))
            lookup = dict(zip(meta["image"], meta["lesion_id"]))
            df["lesion_id"] = df["image_id"].map(lookup).astype(object)
            print(f"Lesion ids for ISIC 2019 taken from {csv_path}")
            break
    return df


def build_index():
    """Merge both datasets into one table with one row per unique image."""
    ham = load_ham10000(config.HAM10000_DIR)
    isic = load_isic2019(config.ISIC2019_DIR)
    print(f"HAM10000 images: {len(ham)}")
    print(f"ISIC 2019 images: {len(isic)}")

    ham = ham.drop_duplicates("image_id").set_index("image_id")
    isic = isic.drop_duplicates("image_id").set_index("image_id")
    overlap = ham.index.intersection(isic.index)
    print(f"Images found in both: {len(overlap)}")

    disagree = (ham.loc[overlap, "label"] != isic.loc[overlap, "label"]).sum()
    if disagree:
        print(f"WARNING: {disagree} shared images have different labels; keeping the ISIC label")

    # Keep the ISIC copy of shared images, but take the HAM lesion id
    merged = isic.copy()
    merged["source"] = "ISIC2019"
    merged.loc[overlap, "source"] = "both"
    merged.loc[overlap, "lesion_id"] = ham.loc[overlap, "lesion_id"]
    ham_only = ham.drop(index=overlap)
    ham_only["source"] = "HAM10000"
    merged = pd.concat([merged, ham_only]).reset_index()

    # Images with no known lesion id form their own group
    merged["group"] = merged["lesion_id"].fillna(merged["image_id"]).astype(str)
    print(f"Unique images after merging: {len(merged)}")
    return merged


def split_by_lesion(df, test_fraction, val_fraction, seed):
    """Per class, assign whole lesion groups to test, then val, then train."""
    rng = np.random.RandomState(seed)
    df = df.copy()
    df["split"] = "train"
    for label in sorted(df["label"].unique()):
        rows = df[df["label"] == label]
        sizes = rows.groupby("group").size()
        # shuffle a copy: shuffling sizes.index in place would scramble the counts
        groups = rng.permutation(sizes.index.to_numpy())

        n = len(rows)
        test_target, val_target = test_fraction * n, val_fraction * n
        test_count = val_count = 0
        test_groups, val_groups = [], []
        for g in groups:
            if test_count < test_target:
                test_groups.append(g)
                test_count += sizes[g]
            elif val_count < val_target:
                val_groups.append(g)
                val_count += sizes[g]
            else:
                break
        in_class = df["label"] == label
        df.loc[in_class & df["group"].isin(test_groups), "split"] = "test"
        df.loc[in_class & df["group"].isin(val_groups), "split"] = "val"
    return df


def _resize_one(args):
    src, dst, size = args
    if os.path.exists(dst):
        return
    try:
        img = Image.open(src).convert("RGB")
        scale = size / min(img.size)
        if scale < 1:
            img = img.resize((round(img.width * scale), round(img.height * scale)), Image.BILINEAR)
        img.save(dst, quality=95)
    except Exception as e:
        print(f"Could not read {src}: {e}")


def build_cache(df, size, workers):
    """Save smaller copies of every image. Decoding the 1024px ISIC images
    every epoch is slow, so this is done once."""
    out_dir = os.path.join(config.CACHE_DIR, "images")
    os.makedirs(out_dir, exist_ok=True)
    df = df.copy()
    df["cached_path"] = [os.path.join(out_dir, f"{i}.jpg") for i in df["image_id"]]
    jobs = [(s, d, size) for s, d in zip(df["path"], df["cached_path"])]
    with Pool(workers) as pool:
        for k, _ in enumerate(pool.imap_unordered(_resize_one, jobs, chunksize=64)):
            if k % 5000 == 0:
                print(f"  cached {k}/{len(jobs)}")
    return df


def print_summary(df):
    print("\nImages per class and split:")
    table = df.pivot_table(index="label", columns="split", values="image_id", aggfunc="count", fill_value=0)
    table.index = [config.CLASSES[i] for i in table.index]
    table = table[["train", "val", "test"]]
    shares = table.div(table.sum(axis=1), axis=0).mul(100).round(1)
    shares.columns = [f"{c} %" for c in shares.columns]
    print(pd.concat([table, shares], axis=1).to_string())
    print(f"Total: {len(df)}")


def load_splits():
    """Read the saved split table (made by running this file)."""
    if not os.path.exists(config.SPLIT_FILE):
        raise FileNotFoundError(f"{config.SPLIT_FILE} not found. Run: python data_preprocessing.py")
    return pd.read_csv(config.SPLIT_FILE)


# ---------------------------------------------------------------- datasets

class SkinLesionDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths = list(paths)
        self.labels = [int(l) for l in labels]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img), self.labels[idx]


def get_transforms(train):
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(config.INPUT_SIZE, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(config.MEAN, config.STD),
        ])
    return transforms.Compose([
        transforms.Resize(config.CACHE_SIZE),
        transforms.CenterCrop(config.INPUT_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(config.MEAN, config.STD),
    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-cache", action="store_true", help="skip making resized copies")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)))
    args = parser.parse_args()

    os.makedirs(config.CACHE_DIR, exist_ok=True)
    df = build_index()
    df = split_by_lesion(df, config.TEST_FRACTION, config.VAL_FRACTION, config.SPLIT_SEED)

    # Sanity check: no lesion group may appear in two splits
    leaks = df.groupby("group")["split"].nunique()
    assert (leaks == 1).all(), "a lesion ended up in more than one split"

    if args.no_cache:
        df["cached_path"] = df["path"]
    else:
        print("\nResizing images...")
        df = build_cache(df, config.CACHE_SIZE, args.workers)

    df.to_csv(config.SPLIT_FILE, index=False)
    print_summary(df)
    print(f"\nSaved {config.SPLIT_FILE}")


if __name__ == "__main__":
    main()
