"""
Training utility functions.

This module provides essential training utilities for deep learning models,
including random seed management and learning rate control.

Key Functions:
1. set_seed: Ensures reproducibility across different libraries
2. adjust_learning_rate: Prevents learning rate from falling below minimum threshold
"""

import torch
import random
import numpy as np
from torch.optim import Optimizer

def set_seed(seed: int) -> None:
    """
    Sets random seeds for reproducibility across different libraries.

    Args:
        seed (int): Integer value to initialize random number generators.

    Returns:
        None

    Note:
        - Sets seeds for Python's random, NumPy, and PyTorch (CPU/GPU)
        - Enables CUDA benchmarking for performance optimization
        - This function should be called at the start of experiments
    """
    # Sets the seed for Python's built-in random number generator
    random.seed(seed)
    # Sets the seed for NumPy's random number generator
    np.random.seed(seed)
    # Sets the seed for PyTorch's random number generator for CPU operations
    torch.manual_seed(seed)

    # Sets the seed for CUDA operations on GPU if available
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # Enable CUDA benchmarking for performance optimization
    torch.backends.cudnn.benchmark = True

    return

def adjust_learning_rate(optimizer: Optimizer, min_lr: float = 1e-6) -> None:
    """
    Prevents learning rate from falling below minimum threshold.

    Args:
        optimizer (Optimizer): PyTorch optimizer instance.
        min_lr (float): Minimum learning rate threshold (default: 1e-6).

    Returns:
        None

    Note:
        - This function is typically used with learning rate schedulers
        - Prevents numerical instability during training
    """
    # Iterate through each parameter group in the optimizer
    for param_group in optimizer.param_groups:
        if param_group['lr'] < min_lr:
            param_group['lr'] = min_lr

    return
