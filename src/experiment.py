"""Run one experiment from its YAML config: data, model, training, validation results."""

import torch

from src import data, evaluate, figures, train, utils
from src.models import cnn, pretrained, vit

def build_model(config):
    """Create the model described by config["model_type"]."""
    model_type = config["model_type"]
    if model_type == "tutorial_cnn":
        return cnn.TutorialCNN()
    if model_type == "scene_cnn":
        return cnn.SceneCNN(channels=config["channels"], dropout=config["dropout"])
    if model_type == "resnet18":
        return pretrained.build_resnet18(freeze_backbone=config["freeze_backbone"])
    if model_type == "efficientnet_b0":
        return pretrained.build_efficientnet_b0(freeze_backbone=config["freeze_backbone"])
    if model_type == "vit":
        return vit.VisionTransformer(
            image_size=config["image_size"],
            patch_size=config["patch_size"],
            embed_dim=config["embed_dim"],
            depth=config["depth"],
            num_heads=config["num_heads"],
            mlp_ratio=config["mlp_ratio"],
            dropout=config["dropout"],
        )
    if model_type == "vit_tiny_pretrained":
        return pretrained.build_vit_tiny()
    raise ValueError(f"Unknown model_type: {model_type}")


def load_experiment_config(config_path, seed=None):
    """Read a config; with another seed, rename the run so every seed gets its own folder.
    The seed from the YAML file (42) keeps the original folder nae, any other seed gets a suffix."""
    config = utils.load_config(config_path)
    if seed is not None and seed != config["seed"]:
        config["seed"] = seed
        config["name"] = f"{config['name']}_seed{seed}"
    return config
def run_experiment(config_path, data_dir, splits_csv, runs_root, device, seed=None):
    """Train one model and save its curves and validation results in runs_root/<name>.
    seed: optional; runs the same config with another seed, in its own folder.
    Without it, the seed from the YAML file is used (42)."""

    config = load_experiment_config(config_path, seed)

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
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"=== {config['name']}: {n_params} parameters ({n_trainable} trainable) ===")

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

def evaluate_on_test(config_path, data_dir, splits_csv, runs_root, device, seed=None):
    """Evaluate the best saved model of a finished run on the test set.
    Only for the final models; saves test_metrics.csv, test_confusion.csv and test_confusion.png in the run folder"""

    config = load_experiment_config(config_path, seed)

    _, _, test_loader = data.make_loaders(
        data_dir,
        splits_csv,
        image_size=config["image_size"],
        batch_size=config["batch_size"],
        augment=False,
    )

    model = build_model(config).to(device)
    run_dir = f"{runs_root}/{config['name']}"
    best_weights = torch.load(f"{run_dir}/best.pt", map_location=device)
    model.load_state_dict(best_weights)

    labels, preds = evaluate.get_predictions(model, test_loader, device)
    metrics_df, matrix_df = evaluate.save_metrics(labels, preds, run_dir, "test")

    confusion_path = f"{run_dir}/test_confusion.png"
    evaluate.plot_confusion_matrix(matrix_df, confusion_path, f"{config['name']} - test")

    # The image paths are returned too, in the same order as the predictions
    # so misclassified images can be shown (shuffle = off for test loader)
    test_paths = test_loader.dataset.paths
    return labels, preds, metrics_df, test_paths