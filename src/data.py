"""Data utilities for the Intel Image Classification dataset.
One fixed train/validation/test split, saved as CSV so that every model is trained and evaluated on exactly the same images."""

import os

import pandas as pd
from sklearn.model_selection import train_test_split

from src.audit import CLASSES, split_dir

def list_labelled_images(data_dir, split):
    """Return a DataFrame with one row per image: relative path and class name."""
    rows = []
    for class_name in CLASSES:
        folder = os.path.join(split_dir(data_dir, split), class_name)
        for name in sorted(os.listdir(folder)):
            if name.lower().endswith(".jpg"):
                # Paths are relative to data_dir, so the CSV works on any machine
                rel_path = os.path.relpath(os.path.join(folder, name), data_dir)
                rows.append({"path": rel_path, "label": class_name})
    return pd.DataFrame(rows)

def make_splits(data_dir, val_fraction=0.15, seed=42):
    """Split seg_train into train/val and keep seg_test as test."""
    train_val = list_labelled_images(data_dir, "seg_train")
    test = list_labelled_images(data_dir, "seg_test")

    train, val = train_test_split(
        train_val,
        test_size=val_fraction,
        stratify=train_val["label"],
        random_state=seed
    )

    train = train.copy()
    val = val.copy()
    test = test.copy()
    train["split"] = "train"
    val["split"] = "val"
    test["split"] = "test"

    return pd.concat([train, val, test]).sort_values("path").reset_index(drop=True)