"""Data utilities for the Intel Image Classification dataset.
One fixed train/validation/test split, saved as CSV so that every model is trained and evaluated on exactly the same images."""

import os

import pandas as pd
from sklearn.model_selection import train_test_split

from src.audit import CLASSES, split_dir
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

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

# Standard ImageNet statistics: used for all models for simplicity
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def get_transforms(image_size, augment):
    if augment:
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

class SceneDataset(Dataset):
    """Images of one split, read from splits.csv"""

    def __init__(self, splits_df, data_dir, split, transform):
        rows = splits_df[splits_df["split"] == split]
        self.paths = [os.path.join(data_dir, p) for p in rows["path"]]
        self.labels = [CLASSES.index(label) for label in rows["label"]]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        image = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(image), self.labels[idx]

def make_loaders(data_dir, splits_csv, image_size, batch_size=64, augment=True, num_workers=2):
    """Build the train, val and test DataLoaders. Val and test are never augmented."""
    splits_df = pd.read_csv(splits_csv)

    train_ds = SceneDataset(splits_df, data_dir, "train", get_transforms(image_size, augment))
    val_ds = SceneDataset(splits_df, data_dir, "val", get_transforms(image_size, augment=False))
    test_ds = SceneDataset(splits_df, data_dir, "test", get_transforms(image_size, augment=False))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader