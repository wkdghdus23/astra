# utils/__init__.py

"""
Utility functions.

This module provides essential utility functions that support various aspects.

Key Components:
1. Argument Handling
    - str2bool: Converts string arguments to boolean values
    - validate_arguments: Validates command line arguments

2. Path Management
    - get_savepath: Generates structured save paths
    - save_pretrained_path: Saves pretrained model paths

3. Training Utilities
    - set_seed: Ensures reproducibility across different libraries
    - adjust_learning_rate: Prevents learning rate from falling below minimum threshold

4. Model Loading Utilities
    - load_pretrained_reg_model: Loads pretrained regression models
    - load_pretrained_gen_model: Loads pretrained generative models

5. Geometry Utilities
    - smiles2structures: Generates optimized 3D structures from SMILES

Note:
    - All functions are exported through __all__ for easy import
    - Functions are organized by their primary purpose
    - Each utility is designed to be independent and reusable
"""

from .arguments_utils import validate_arguments, str2bool
from .path_utils import get_savepath, save_pretrained_path
from .train_utils import set_seed, adjust_learning_rate
from .model_load_utils import load_pretrained_reg_model, load_pretrained_gen_model
from .geometry_utils import smiles2structures

__all__ = [
    # Argument handling utilities
    'validate_arguments',
    'str2bool',

    # Path management utilities
    'get_savepath',
    'save_pretrained_path',

    # Training utilities
    'set_seed',
    'adjust_learning_rate',

    # Model loading utilities
    'load_pretrained_reg_model',
    'load_pretrained_gen_model',

    # Geometry utilities
    'smiles2structures'
]
