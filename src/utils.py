import random

import numpy as np
import torch
import yaml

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