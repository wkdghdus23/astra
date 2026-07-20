"""
Optimization module.

This module provides essential functions for reinforcement learning (RL) data collection
and active learning optimization processes. It handles the generation, filtering,
selection, and persistence of high-quality molecular candidates.

Key Components:
1. Data Collection
    - collect_SMILES: Generates and filters SMILES strings for training data augmentation

2. Active Learning Sampling
    - sampling_SMILES: Selects best candidates balancing reward and diversity
    - calculate_external_diversity_rewards: Computes similarity-based penalties
      to encourage exploration

3. Pipeline Execution
    - save_generated_molecules: Executes the full inference pipeline including 
      generation, sampling, and 3D structure saving.

Note:
    - Designed to support the active learning loop in molecular generation
    - Combines generative models with property prediction and diversity checks
"""

from .collector import collect_SMILES
from .sampler import sampling_SMILES, calculate_external_diversity_rewards, save_generated_molecules

__all__ = [
    # Data Collection
    'collect_SMILES',

    # Active Learning Sampling
    'sampling_SMILES',
    'calculate_external_diversity_rewards',
    
    # Pipeline Execution
    'save_generated_molecules'
]
