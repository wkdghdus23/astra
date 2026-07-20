"""
Neural Network Models for molecular tasks.

This module exports the core model architectures used for training, prediction,
and generation of molecules (SMILES).

Key Components:
1. Transformer Models
    - BertForMLM: BERT model for Masked Language Modeling (Pre-training)
    - BertForDownstream: BERT model for regression/classification (Property Prediction)
    - GPTForCausalLM: GPT model for Causal Language Modeling (Generation)
    - EmbeddingTunedModel: Wrapper for fine-tuning embedding layers

2. Reward Models
    - Property_Rewards: Computes rewards based on chemical properties (HOMO/LUMO/Eb)
    - SMILES_Rewards: Computes rewards based on structural validity and diversity

3. Factory
    - create_model: Utility to instantiate models based on configuration arguments
"""

from .mlm import BertForMLM
from .downstream import BertForDownstream
from .embtuner import EmbeddingTunedModel
from .causallm import GPTForCausalLM
from .reward import Property_Rewards, SMILES_Rewards
from .factory import create_model

__all__ = [
    # Transformer Models
    'BertForMLM',
    'BertForDownstream',
    'GPTForCausalLM',
    'EmbeddingTunedModel',

    # Reward Models
    'Property_Rewards',
    'SMILES_Rewards',

    # Factory
    'create_model'
]
