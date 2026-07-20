"""
Path utility functions.

This module provides functions for managing file paths and directories,
including structured save path generation and pretrained model path management.

Key Functions:
1. get_savepath: Generates structured save paths based on task configuration
2. save_pretrained_path: Saves pretrained model paths to specified directories
"""

import os
import argparse
from typing import List

def _build_training_config_string(args: argparse.Namespace) -> str:
    """Builds the detailed configuration string for training-related tasks."""
    
    # Start with base components
    components = [
        f"seed{args.seed}",
        f"train{args.trainsize}",
        f"test{args.testsize}",
        f"maxlen{args.max_len}",
        f"batch{args.batchsize}",
        f"epochs{args.epochs}",
        f"lr{args.lr}"
    ]

    # Permutation is always included, but the tag differs based on context
    components.append(f"perm{args.num_permutation}")

    if args.amp:
        components.append("amp")
    
    return "_".join(components)


def _get_training_savepath(args: argparse.Namespace, dataset_name: str) -> str:
    """Generates the save path for training tasks (mlm, downstream, embtuning)."""
    
    config_string = _build_training_config_string(args)
    base_filename = f"{args.task}_{dataset_name}_{config_string}"
    
    # Add task-specific suffixes to the filename
    if args.task == 'mlm':
        base_filename += f"_masking{args.masking}"
    elif args.task == 'downstream':
        base_filename += f"_{''.join(args.target)}"
    
    if args.pretrained and args.pretrained.lower() != 'none':
        # Add a subdirectory for fine-tuned models
        base_filename += "_finetuned"

    if args.trainedFC:
        # Append to the directory name itself
        base_filename += "_trainedFC"
    
    # Handle flags that modify the directory structure or filename
    dir_components = [args.savepath, base_filename]

    return os.path.join(*dir_components)

def _get_predict_savepath(dataset_name: str, target: List[str]) -> str:
    """Generates the save path for prediction results."""
    return f"{dataset_name}_{''.join(target)}_prediction.csv"


def get_savepath(args: argparse.Namespace) -> str:
    """
    Generates a structured save path for model outputs based on task type and configuration.
    
    Args:
        args (argparse.Namespace): Parsed command line arguments containing task type, dataset name, and other configuration parameters.
        
    Returns:
        str: The generated save path string.
        
    Raises:
        ValueError: If an unsupported task type is provided.
    """
    basename = os.path.basename(args.dataset)
    dataset_name = os.path.splitext(basename)[0]

    # Map tasks to their dedicated path generation functions
    path_generators = {
        'mlm': _get_training_savepath,
        'downstream': _get_training_savepath,
        'embtuning': _get_training_savepath,
        'causallm': _get_training_savepath,
        'predict': lambda a, d: _get_predict_savepath(d, a.target),
    }

    generator = path_generators.get(args.task)

    if generator:
        return generator(args, dataset_name)
    else:
        raise ValueError(f"Invalid task type: {args.task}")

def save_pretrained_path(savepath: str, pretrained: str) -> None:
    """
    Save the path of the pretrained model to a specified directory.

    Args:
        savepath (str): The directory where the path file should be saved.
        pretrained (str): The path of the pretrained model to save.

    Returns:
        None

    Note:
        - Creates the save directory if it doesn't exist
        - File is named 'pretrained_path.txt'
        - Useful for tracking pretrained model lineage
    """
    # Define the filename for saving the pretrained path
    filepath = os.path.join(savepath, "pretrained_path.txt")

    try:
        # Write the pretrained path to the file
        with open(filepath, 'w') as f:
            f.write(pretrained)

    except OSError as e:
        raise OSError(f"Failed to write pretrained path to {filepath}: {str(e)}")
    
    return
