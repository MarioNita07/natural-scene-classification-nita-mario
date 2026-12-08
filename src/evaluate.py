"""Final evaluation of a trained model
Computes per-class precision, recall and F1 and the confusion matrix,
and saves them as CSV files and a figure for the report."""

import os
import matplotlib.pyplot as plt
import pandas as pd
import torch
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from src.audit import CLASSES

def get_predictions(model, loader, device):
    """Return two lists: true labels and predicted labels of all images."""
    model.eval()
    all_labels = []
    all_preds = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)         # y_hat: (B, 6) class scores
            preds = outputs.argmax(dim=1)   # predicted class = highest score
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.tolist())
    return all_labels, all_preds

def save_metrics(labels, preds, out_dir, name):
    """Save per-class metrics and the confusion matrix as CSV files.
    Returns both tables as DataFrames, so they can also be printed."""
    os.makedirs(out_dir, exist_ok=True)

    report = classification_report(
        labels, preds, target_names=CLASSES, output_dict=True, zero_division=0
    )
    metrics_df = pd.DataFrame(report).transpose()
    metrics_path = os.path.join(out_dir, f"{name}_metrics.csv")
    metrics_df.to_csv(metrics_path)

    matrix = confusion_matrix(labels, preds, labels=list(range(len(CLASSES))))
    matrix_df = pd.DataFrame(matrix, index=CLASSES, columns=CLASSES)
    matrix_path = os.path.join(out_dir, f"{name}_confusion.csv")
    matrix_df.to_csv(matrix_path)

    return metrics_df, matrix_df

def plot_confusion_matrix(matrix_df, out_path, title):
    """Confusion matrix with no. of images in every cell."""
    matrix = matrix_df.values
    class_positions = range(len(CLASSES))

    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)

    ax.set_xticks(class_positions)
    ax.set_xticklabels(CLASSES, rotation=45, ha="right")
    ax.set_yticks(class_positions)
    ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)

    max_value = matrix.max()
    for row in class_positions:
        for col in class_positions:
            value = matrix[row, col]
            text_color = "white" if value > max_value / 2 else "black"
            ax.text(col, row, str(value), ha="center", va="center", color=text_color)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.show()

def summarize_runs(runs_root, model_names, seeds, split="test"):
    """Mean and standard deviation of accuracy and macro-F1 over seeds, one row per model.
    split: "test" or "val", i.e. which saved metrics file to read"""
    rows = []
    for name in model_names:
        accuracies = []
        macro_f1s = []
        for seed in seeds:
            # Same folder rule as load_experiment_config: seed 42 has no suffix
            run_name = name if seed == 42 else f"{name}_seed{seed}"
            metrics_path = f"{runs_root}/{run_name}/{split}_metrics.csv"
            metrics = pd.read_csv(metrics_path, index_col=0)
            accuracies.append(metrics.loc["accuracy", "f1-score"])
            macro_f1s.append(metrics.loc["macro avg", "f1-score"])

        row = {
            "model": name,
            "accuracy_mean": np.mean(accuracies),
            # ddof = 1: sample standard deviation
            "accuracy_std": np.std(accuracies, ddof=1),
            "macro_f1_mean": np.mean(macro_f1s),
            "macro_f1_std": np.std(macro_f1s, ddof=1),
        }
        rows.append(row)
    return pd.DataFrame(rows)