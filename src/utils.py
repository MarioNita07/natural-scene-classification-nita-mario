import random

import numpy as np
import torch

def set_seed(seed):
    """Fix all random number generators, so a run can be repeated"""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)