"""
Prediction module.

This module provides functions for property predictions using pre-trained models.

Key Features:
1. Support for both DataFrame and list input formats
2. Batch processing for efficient prediction
3. Memory management for GPU usage
4. Chemical sequence validation
5. Multiple target property prediction
"""

import torch
import pandas as pd
import torch.nn as nn
from tqdm.auto import tqdm
from typing import Union, List, Dict
from torch.utils.data import DataLoader
from transformers import BertTokenizer
from astra.tokenizer import SMItokenizer
from astra.data import MyDataLoader
from astra.model import BertForDownstream, EmbeddingTunedModel

def predict(model: Union[BertForDownstream, EmbeddingTunedModel],
            input_df: Union[pd.DataFrame, List[str]],
            vocab_file: str,
            tokenizer: BertTokenizer,
            max_len: int,
            batch_size: int,
            target_name: List[str],
            num_workers: int,
            device: torch.device) -> Dict[str, torch.Tensor]:
    """
    Generate predictions using a pre-trained BERT model.

    Args:
        model (Union[BertForDownstream, EmbeddingTunedModel]): Pre-trained BERT model for predictions.
        input_df (Union[pd.DataFrame, List[str]]): Input data:
            - DataFrame: Must contain 'input' column with SMILES strings
            - List[str]: List of SMILES strings
        vocab_file (str): Path to the vocabulary file for tokenization.
        tokenizer (BertTokenizer): Pre-trained tokenizer instance.
        max_len (int): Maximum sequence length for tokenization.
        batch_size (int): Number of samples per batch.
        target_name (List[str]): List of target column names for predictions.
        num_workers (int): Number of CPU cores for data loading.
        device (torch.device): Device for inference ('cpu' or 'cuda').

    Returns:
        Dict[str, torch.Tensor]: Dictionary mapping target names to their prediction tensors of shape (num_samples,)

    Example:
        >>> # Using DataFrame input
        >>> df = pd.DataFrame({'input': ['CCO', 'COC']})
        >>> predictions = predict(
        ...     model=model,
        ...     input_df=df,
        ...     vocab_file='vocab.txt',
        ...     tokenizer=tokenizer,
        ...     max_len=128,
        ...     batch_size=32,
        ...     target_name=['HOMO', 'LUMO'],
        ...     num_workers=4,
        ...     device='cuda'
        ... )

        >>> # Using list input
        >>> smiles_list = ['CCO', 'COC']
        >>> predictions = predict(
        ...     model=model,
        ...     input_df=smiles_list,
        ...     vocab_file='vocab.txt',
        ...     tokenizer=tokenizer,
        ...     max_len=128,
        ...     batch_size=32,
        ...     target_name=['HOMO', 'LUMO'],
        ...     num_workers=4,
        ...     device='cuda'
        ... )
    """
    # Input validation
    if isinstance(input_df, list):
        input_df = pd.DataFrame(input_df, columns=['input'])

    # Move model to the specified device and set to evaluation mode
    model.to(device)
    model.eval()

    for param in model.parameters():
        param.requires_grad = False

    # Initialize dictionary to store predictions for each target
    all_predictions = {name: [] for name in target_name}

    # Create DataLoader for prediction inputs
    _, _, dataloader = MyDataLoader(task_type='predict',
                                    vocab_file=vocab_file,
                                    tokenizer=tokenizer,
                                    max_len=max_len,
                                    batch_size=batch_size,
                                    mask_ratio=0.0,
                                    target_name=target_name,
                                    df_train=None,
                                    df_val=None,
                                    df_test=input_df,
                                    num_workers=num_workers)

    # Disable gradient calculation for prediction to save memory
    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"Predicting {target_name}"):
            # Move input data to the appropriate device
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)

            # Forward pass through the model
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            # Inverse-transform to original target scale if scaler is fitted
            if hasattr(model, 'inverse_transform_y'):
                outputs = model.inverse_transform_y(outputs)

            # Collect model predictions for each target
            for i, name in enumerate(target_name):
                all_predictions[name].append(outputs.cpu()[:,i])

    # Concatenate predictions along the batch dimension
    for name in target_name:
        all_predictions[name] = torch.cat(all_predictions[name], dim=0)

    # Clean up GPU memory
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    return all_predictions
