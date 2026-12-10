"""Learned representations of the final models: feature vectors, UMAP map and silhouette score."""

import numpy as np
import torch
import torch.nn as nn
import umap
from sklearn.metrics import silhouette_score

from src import data
from src.experiment import build_model, load_experiment_config

def remove_last_layer(model, model_type):
    """Replace the last 6-class layer with nn.Identity, which passes its input through unchanged,
    so the model returns its feature vector instead of the class scores."""
    if model_type in ["scene_cnn", "vit", "efficientnet_b0"]:
        model.classifier = nn.Identity()
    elif model_type == "vit_tiny_pretrained":
        model.head = nn.Identity() # in timm las layer = head
    else:
        raise ValueError(f"No feature extraction defined for {model_type}")

def extract_features(model, loader, device):
    """Feature vector and true label of every image in the loader, as numpy arrays."""
    model.eval()
    all_features = []
    all_labels = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            batch_features = model(images) # (B, F) instead of (B, 6)
            all_features.append(batch_features.cpu().numpy())
            all_labels.append(labels.numpy())
    # Join the list of batches into one array: (N, F) and (N,)
    features = np.concatenate(all_features)
    labels = np.concatenate(all_labels)
    return features, labels

def analyze_representations(config_path, data_dir, splits_csv, runs_root, device, seed=42):
    """Test-set feature vectors of a final modek, their 2D UMAP map and silhouette score"""
    config = load_experiment_config(config_path)

    model = build_model(config)
    best_weights = torch.load(f"{runs_root}/{config['name']}/best.pt", map_location=device)
    # Load weights before removing last layer because saved file includes that layer
    model.load_state_dict(best_weights)
    remove_last_layer(model, config["model_type"])
    model = model.to(device)

    _, _, test_loader = data.make_loaders(
        data_dir,
        splits_csv,
        image_size=config["image_size"],
        batch_size=config["batch_size"],
        augment=False,
    )
    features, labels = extract_features(model, test_loader, device)

    # UMAP with default parameters
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=seed)
    embedding = reducer.fit_transform(features) # (N, F) -> (N, 2)

    # Silhouette on the original features, not on the distorted 2D map produced by UMAP
    # a class is well separated when score closer to 1, classes overlap when score is closer to 0
    silhouette = silhouette_score(features, labels)

    result = {
        "model": config["name"],
        "feature_dim": features.shape[1],
        "embedding": embedding,
        "labels": labels,
        "silhouette": silhouette,
    }
    return result