"""Run one experiment from its YAML config: data, model, training, validation results."""

import torch

from src import data, evaluate, figures, train, utils
from src.models import cnn

def build_model(config):
    """Create the model described by config["model_type"]."""
    model_type = config["model_type"]
    if model_type == "tutorial_cnn":
        return cnn.TutorialCNN()
    if model_type == "scene_cnn":
        return cnn.SceneCNN(channels=config["channels"], dropout=config["dropout"])
    raise ValueError(f"Unknown model_type: {model_type}")

def run_expermiment(config_path, data_dir, splits_csv, runs_root, device):
    """Train one model and save its curves and validation results in runs_root/<name>."""
    config = utils.load_config(config_path)
    utils.set_seed(config["seed"])

    train_loader, val_loader, _ = data.make_loaders(
        data_dir,
        splits_csv,
        image_size=config["image_size"],
        batch_size=config["batch_size"],
        augment=config["augment"],
    )

    model = build_model(config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"=== {config['name']}: {n_params} parameters ===")

    run_dir = f"{runs_root}/{config['name']}"
    train.fit(model, train_loader, val_loader, config, device, run_dir)

    curves_path = f"{run_dir}/curves.png"
    figures.plot_history(f"{run_dir}/history.csv", curves_path, config["name"])

    # Validation results of the best epoch, not of the last one
    best_weights = torch.load(f"{run_dir}/best.pt", map_location=device)
    model.load_state_dict(best_weights)

    labels, preds = evaluate.get_predictions(model, val_loader, device)
    metrics_df, matrix_df = evaluate.save_metrics(labels, preds, run_dir, "val")
    print(metrics_df.round(3))

    confusion_path = f"{run_dir}/val_confusion.png"
    evaluate.plot_confusion_matrix(matrix_df, confusion_path, f"{config['name']} - validation")
    return model, metrics_df