"""
Argument validation utilities.

This module provides functions for validating command line arguments and
converting string arguments to appropriate types.

Key Functions:
1. str2bool: Converts string arguments to boolean values
2. validate_arguments: Validates model configuration parameters for different tasks
"""

import os
import argparse
from typing import Union

def str2bool(v: Union[str, bool]) -> bool:
    """
    Converts string arguments to boolean values.

    Args:
        v: Value to convert. Can be string or boolean.

    Returns:
        bool: True for 'yes', 'true', 't', 'y', '1'
             False for 'no', 'false', 'f', 'n', '0'

    Note:
        - Case-insensitive comparison
        - Accepts both string and boolean inputs
        - Useful for command line argument parsing
    """
    if isinstance(v, bool):
        return v

    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True

    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False

    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def _validate_general_args(args: argparse.Namespace) -> None:
    """Validates basic arguments common to all tasks."""
    # Numeric arguments that must be positive
    positive_args = {
        'epochs': args.epochs,
        'max_len': args.max_len,
        'lr': args.lr,
        'min_lr': args.min_lr,
    }
    for name, value in positive_args.items():
        if not isinstance(value, (int, float)) or value <= 0:
            raise ValueError(f"Argument '{name}' must be a positive number: {value}")

    if args.lr < args.min_lr:
        raise ValueError("lr must be greater than or equal to min_lr.")
    
    if not 0 <= args.masking <= 1:
        raise ValueError("masking ratio must be between 0 and 1.")

def _validate_training_common_args(args: argparse.Namespace) -> None:
    """Validates common arguments for training-related tasks like 'mlm' and 'downstream'."""
    if args.batchsize <= 0:
        raise ValueError(f"batch_size must be greater than 0 for the '{args.task}' task.")
    
    if not 0 < args.trainsize <= 1:
        raise ValueError("train_size must be between 0 (exclusive) and 1 (inclusive).")
    
    if not 0 <= args.testsize < 1:
        raise ValueError("test_size must be between 0 (inclusive) and 1 (exclusive).")
    
    if not 0 < args.trainsize + args.testsize <= 1:
        raise ValueError("The sum of train_size and test_size must be between 0 (exclusive) and 1 (inclusive).")

def _validate_mlm_args(args: argparse.Namespace) -> None:
    """Validates arguments specific to the MLM task."""
    _validate_training_common_args(args)
    if args.masking == 0.0:
        raise ValueError(f"masking ratio must be greater than 0 for the '{args.task}' task.")

def _validate_causallm_args(args: argparse.Namespace) -> None:
    """Validates arguments specific to the CausalLM task."""
    _validate_training_common_args(args)

def _validate_downstream_args(args: argparse.Namespace) -> None:
    """Validates arguments specific to the downstream task."""
    _validate_training_common_args(args)
    if args.target is None:
        raise ValueError(f"Target properties must be provided for the '{args.task}' task.")

def _validate_prediction_like_args(args: argparse.Namespace) -> None:
    """Validates common arguments for tasks like 'predict' and 'embtuning'."""
    if args.target is None:
        raise ValueError(f"Target properties must be provided for the '{args.task}' task.")
    if args.pretrained is None:
        raise ValueError(f"A pre-trained model path is required for the '{args.task}' task.")

def _validate_generation_args(args: argparse.Namespace) -> None:
    """Validates arguments specific to the generation task."""
    _validate_training_common_args(args)

    positive_args = {
        'generation_size': args.generation_size,
        'max_length_of_smiles': args.max_length_of_smiles,
        'temperature': args.temperature,
        'top_k': args.top_k,
        'top_p': args.top_p
    }

    for name, value in positive_args.items():
        if not isinstance(value, (int, float)) or value <= 0:
            raise ValueError(f"Argument '{name}' must be a positive number: {value}")

def _validate_evaluation_args(args: argparse.Namespace) -> None:
    """Validates arguments specific to the evaluation task."""
    _validate_training_common_args(args)

    required_args = {
        'valid_smiles_path': args.valid_smiles_path,
        'novel_smiles_path': args.novel_smiles_path,
        'lumo_pred_path': args.lumo_pred_path,
        'eb_pred_path': args.eb_pred_path,
        'target_lumo_val': args.target_lumo_val,
        'target_eb_val': args.target_eb_val,
        'target_lumo_val_add': args.target_lumo_val_add,
        'target_eb_val_add': args.target_eb_val_add,
        'target_num_atoms': args.target_num_atoms,
        'target_sascore': args.target_sascore
    }

    for name, value in required_args.items():
        if value is None:
            raise ValueError(f"Argument '{name}' must be defined: {value}")

def _validate_cross_dependencies(args: argparse.Namespace) -> None:
    """Validates dependencies between different arguments."""
    if args.pretrained is None and args.trainedFC:
        raise ValueError("A pretrained BERT model is required when loading a pretrained fully connected layer.")

def validate_arguments(args: argparse.Namespace) -> None:
    """
    Validates command line arguments for model training and prediction tasks.

    Args:
        args (argparse): Parsed command line arguments containing model configuration parameters.

    Note:
        - This function validates all task-specific requirements:
          * MLM: masking ratio, batch size, epochs, etc.
          * Downstream, Embedding tuning: target properties, train/test sizes, etc.
          * Prediction: pretrained model path, batch size, etc.
          * Generation: generation_size, max_length_of_smiles, temperature, etc.
        - All numeric values are checked for positivity and valid ranges.
        - Task-specific validations ensure proper configuration for each use case.
    """
    # 1. Perform general validation common to all tasks
    _validate_general_args(args)

    # 2. Map task names to their specific validation functions
    task_validators = {
        'mlm': _validate_mlm_args,
        'downstream': _validate_downstream_args,
        'embtuning': _validate_prediction_like_args,
        'predict': _validate_prediction_like_args,
        'causallm': _validate_causallm_args,
        'generate': _validate_generation_args,
        'evaluate': _validate_evaluation_args
    }

    # 3. Find and execute the validator for the current task
    validator = task_validators.get(args.task)
    if validator:
        validator(args)
    else:
        # In case an unknown task is provided
        raise ValueError(f"Unknown task: {args.task}")

    # 4. Validate cross-dependencies between arguments
    _validate_cross_dependencies(args)

    # All validations passed
    return
