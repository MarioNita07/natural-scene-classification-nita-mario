import random

import numpy as np
import torch
import yaml
import os
import shutil

def set_seed(seed):
    """Fix all random number generators, so a run can be repeated"""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def load_config(path):
    """Read a YAML experiment config into a dict."""
    with open(path) as f:
        config = yaml.safe_load(f)
    return config

def collect_results(runs_root, out_dir, all_experiments, final_models):
    """Copy the results used in the report from the run folders into one folder
    (later copied to results/ in the repository), renamed so every file says
    which experiment it belongs to. Only seed 42; the other seeds stay in Drive.
    """
    metrics_dir = os.path.join(out_dir, "metrics")
    figures_dir = os.path.join(out_dir, "figures")
    os.makedirs(metrics_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    # Training history, curves and validation metrics of every experiment
    for name in all_experiments:
        run_dir = os.path.join(runs_root, name)
        shutil.copy(os.path.join(run_dir, "history.csv"), os.path.join(metrics_dir, f"history_{name}.csv"))
        shutil.copy(os.path.join(run_dir, "val_metrics.csv"), os.path.join(metrics_dir, f"val_metrics_{name}.csv"))
        shutil.copy(os.path.join(run_dir, "curves.png"), os.path.join(figures_dir, f"curves_{name}.png"))

    # Test results of the final models only
    for name in final_models:
        run_dir = os.path.join(runs_root, name)
        shutil.copy(os.path.join(run_dir, "test_metrics.csv"), os.path.join(metrics_dir, f"test_metrics_{name}.csv"))
        shutil.copy(os.path.join(run_dir, "test_confusion.png"), os.path.join(figures_dir, f"test_confusion_{name}.png"))