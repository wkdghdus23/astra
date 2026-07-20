"""
Task-specific modules.

This module exports high-level functions for performing various molecular tasks,
providing a unified interface for training, prediction, and generation.

Key Functions:
1. Training
    - train: Main training loop for MLM, Downstream, and EmbTuning tasks
    - evaluate: Evaluation function for model performance

2. Prediction
    - predict: Inference function for property prediction using trained models

3. Generation
    - generate: Generates new SMILES strings using Causal LM
    - sort_generated_smiles: Validates and filters generated molecules
"""

# tasks/__init__.py

from .trainer import train, evaluate
from .predictor import predict
from .generator import generate, sort_generated_smiles
from .evaluator import evaluate_reward

__all__ = [
    # Training model task
    'train', 'evaluate',

    # Prediction task
    'predict',

    # Generation task
    'generate', 'sort_generated_smiles',

    # Reward evaluation task
    'evaluate_reward'
]
