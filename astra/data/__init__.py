# data/__init__.py
"""
Data processing modules.

This module provides essential data handling functionalities:

Key Components:

1. Dataset Management
   - MyDataset: Custom PyTorch Dataset for various tasks:
     * Masked Language Modeling (MLM)
     * Downstream Regression
     * Embedding Fine-tuning
     * Prediction
     * Causal Language Modeling (CausalLM)
   - MyDataLoader: Custom DataLoader with parallel processing support


2. Data Augmentation
   - permute_smiles: Generates multiple permutations of SMILES strings
     * Uses RDKit for molecule manipulation
     * Preserves chemical validity
     * Handles sanitization errors
   - permuted_df: Creates augmented datasets with permuted SMILES
     * Preserves target values
   - multiprocess_permutation: Parallel processing for SMILES permutation
     * Uses multiprocessing.Pool
     * Efficient chunk processing

Note:
    - All functions are exported through __all__ for easy import using `from hybert.data import *`
    - The module supports both single and multi-processing operations
    - Functions are designed to work with the ASTRA tokenizer and model components
    - Maintains chemical validity throughout data processing
"""

from .data import MyDataset, MyDataLoader
from .permutation import permute_smiles, permuted_df, multiprocess_permutation

__all__ = [
    # Dataset utilities
    'MyDataset',
    'MyDataLoader',
    
    # SMILES permutations
    'permute_smiles',
    'permuted_df',
    'multiprocess_permutation'
]
