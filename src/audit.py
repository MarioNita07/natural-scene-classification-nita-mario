"""Dataset audit for the Intel Image Classification dataset
Checks image counts per class, corrput files, image sizes and color modes so that data problems are found before any training."""

import os
import hashlib
from collections import Counter

from PIL import Image

CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]

def split_dir(data_dir, split):
    "Return the folder that holds the images of a split because the zip nests every split twice"
    return os.path.join(data_dir, split, split)

def has_class_folders(data_dir, split):
    """True if the split has one subfolder per class"""
    folder = split_dir(data_dir, split)
    for name in os.listdir(folder):
        if os.path.isdir(os.path.join(folder, name)):
            return True
    return False

def count_per_class(data_dir, split):
    """Count .jpg images in each class folder of a labelled split."""
    counts = {}
    for class_name in CLASSES:
        folder = os.path.join(split_dir(data_dir, split), class_name)
        jpgs = [f for f in os.listdir(folder) if f.lower().endswith(".jpg")]
        counts[class_name] = len(jpgs)
    return counts

def all_image_paths(data_dir, split):
    """Return all .jpg paths of a split, with/without class subfolders."""
    paths = []
    for root, dirs, files in os.walk(split_dir(data_dir, split)):
        for name in files:
            if name.lower().endswith(".jpg"):
                paths.append(os.path.join(root, name))
    return sorted(paths)

def check_images(paths):
    """Open every image and collect problems. 
    Returns "corrupt" for paths that cannot be read, "size_counts" for (width, length) for an image, and "mode_counts" for color mode."""
    corrupt = []
    size_counts = Counter()
    mode_counts = Counter()
    for path in paths:
        try:
            with Image.open(path) as img:
                # open() reads the header so broken files fail here
                img.load()
                size_counts[img.size] += 1
                mode_counts[img.mode] += 1
        except Exception:
            corrupt.append(path)
    return corrupt, size_counts, mode_counts

def file_md5(path):
    """Equal hashes mean byte-identical files."""
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()

def exact_duplicates(paths_a, paths_b):
    """Return pairs whose files are byte-identical."""
    md5_to_path = {}
    for path in paths_a:
        md5_to_path[file_md5(path)] = path

    pairs = []
    for path in paths_b:
        h = file_md5(path)
        if h in md5_to_path:
            pairs.append((md5_to_path[h], path))

    return pairs