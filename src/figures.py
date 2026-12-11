"""Figures for the report.
One shared style for all figures plus plots used in other areas."""

import os

import matplotlib.pyplot as plt
import pandas as pd
import random
from PIL import Image

from src.audit import CLASSES

def set_style():
    """One style to every figure, so they look the same in the report."""
    style = {
        "figure.dpi": 100,
        "savefig.dpi": 200,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
    plt.rcParams.update(style)

def plot_examples(splits_df, data_dir, out_path, per_class=4, seed=42):
    """A few random training images of every class"""
    train_rows = splits_df[splits_df["split"] == "train"]
    n_rows = len(CLASSES)
    fig, axes = plt.subplots(n_rows, per_class, figsize=(1.8 * per_class, 1.8 * n_rows))

    for row, class_name in enumerate(CLASSES):
        class_rows = train_rows[train_rows["label"] == class_name]
        examples = class_rows.sample(n=per_class, random_state=seed)

        for col, rel_path in enumerate(examples["path"]):
            ax = axes[row][col]
            image_path = os.path.join(data_dir, rel_path)
            with Image.open(image_path) as img:
                ax.imshow(img)

            # ticks and frame are hidden, but the axis is kept so the class name can be shown
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if col == 0:
                ax.set_ylabel(class_name) # class name at the start of each row

    fig.tight_layout()
    fig.savefig(out_path)
    plt.show()

def plot_history(history_csv, out_path, title):
    """Training curves of one run: loss and accuracy / macro-F1"""
    history = pd.read_csv(history_csv)
    epochs = history["epoch"]
    fig, (ax_loss, ax_score) = plt.subplots(1, 2, figsize=(10, 4))

    ax_loss.plot(epochs, history["train_loss"], label="train")
    ax_loss.plot(epochs, history["val_loss"], label="validation")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss L (cross-entropy)")
    ax_loss.legend()
    ax_loss.grid(alpha=0.3)

    ax_score.plot(epochs, history["train_acc"], label="train accuracy")
    ax_score.plot(epochs, history["val_acc"], label="validation accuracy")
    ax_score.plot(epochs, history["val_f1"], label="validation macro-F1", linestyle="--")
    ax_score.set_xlabel("Epoch")
    ax_score.set_ylabel("Score")
    ax_score.legend()
    ax_score.grid(alpha=0.3)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.show()

def plot_errors(paths, labels, preds, out_path, n=12, seed=42):
    """Show n random misclassified images, with their true and predicted class."""
    error_indices = []
    for i in range(len(labels)):
        if labels[i] != preds[i]:
            error_indices.append(i)

    # Fixed seed: the figure shows the same errors every time it is generated
    random_generator = random.Random(seed)
    n_shown = min(n, len(error_indices))
    chosen = random_generator.sample(error_indices, n_shown)

    columns = 4
    rows = (n_shown + columns - 1) // columns # divide and round up
    fig, axes = plt.subplots(rows, columns, figsize=(2.6 * columns, 2.9 * rows), squeeze=False)

    # axes.flat goes through all subplots one by one, row after row
    for k, ax in enumerate(axes.flat):
        ax.axis("off")
        if k>= n_shown:
            continue # empty cell in the last row
        i = chosen[k]
        with Image.open(paths[i]) as img:
            ax.imshow(img)
        true_class = CLASSES[labels[i]]
        predicted_class = CLASSES[preds[i]]
        ax.set_title(f"true: {true_class}\npredicted: {predicted_class}", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.show()

def plot_performance_vs_cost(summary_df, cost_df, out_path):
    """Test macro-F1 (mean +/- std over seeds) against the no of parameters."""
    # One table with both the scores and the costs, matched on the model name
    merged = summary_df.merge(cost_df, on="model")

    fig, ax = plt.subplots(figsize=(6.5, 4))

    # One point per mode, each with its own color and a legend entry
    for _, row in merged.iterrows():
        params_millions = row["parameters"] / 1_000_000
        ax.errorbar(
            params_millions,
            row["macro_f1_mean"],
            yerr=row["macro_f1_std"], # error bar = std deviation over the 3 seeds
            fmt="o",
            markersize=7,
            capsize=4,
            label=row["model"],
        )

    # Log scale: models range from 0.4 to 5.5 mil parameters
    ax.set_xscale("log")
    ax.minorticks_off()
    ticks = [0.5, 1, 2, 5, 10]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(tick) for tick in ticks])
    ax.set_xlim(0.3, 10)
    ax.set_xlabel("Parameters (millions, log scale)")
    ax.set_ylabel("Test macro-F1")
    ax.set_title("Performance vs. model size")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.show()

def plot_umap_panel(results, out_path):
    """2x2 panel with the UMAP map of each final model, colored by true class"""
    fig, axes = plt.subplots(2, 2, figsize=(10,9))

    for ax, result in zip(axes.flat, results):
        for class_index, class_name in enumerate(CLASSES):
            # True for the images of this class, False for the others
            is_this_class = result["labels"] == class_index
            points = result["embedding"][is_this_class]
            ax.scatter(points[:, 0], points[:, 1], s=3, alpha=0.6, label=class_name)

        ax.set_title(f"{result['model']}\nsilhouette = {result['silhouette']:.3f}")
        # The UMAP axes have no meaning, so no ticks
        ax.set_xticks([])
        ax.set_yticks([])

    # One legend for the whole figure
    handles, class_names = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, class_names, loc="lower center", ncol=6, markerscale=5)
    fig.tight_layout(rect=(0, 0.05, 1, 1)) # leaves room at the bottom for the legend
    fig.savefig(out_path)
    plt.show()