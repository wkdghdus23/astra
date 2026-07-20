"""
Data handling modules.

This module provides custom Dataset and DataLoader implementations for handling SMILES strings.

Key Components:
1. MyDataset: Custom PyTorch Dataset for SMILES strings
2. MyDataLoader: Utility function for creating DataLoaders
"""

import torch
import pandas as pd
from torch import Tensor
from typing import List, Tuple, Optional, Union, Dict
from transformers import BertTokenizer, GPT2Tokenizer, BatchEncoding
from torch.utils.data import Dataset, DataLoader, random_split
from astra.tokenizer import SMItokenizer

class MyDataset(Dataset):
    """
    Custom PyTorch Dataset for handling various tasks with SMILES strings.

    Args:
        task_type (str): Type of task to perform:
            - 'mlm': Masked Language Modeling
            - 'downstream': Downstream regression
            - 'embtuning': Embedding fine-tuning
            - 'predict': Prediction
            - 'causallm': Causal Language Modeling
        input_df (pd.DataFrame): Input DataFrame containing:
            - 'input': Column with SMILES strings
            - target columns (if applicable)
        vocab_file (str): Path to the vocabulary file for SMILES tokenization.
        tokenizer (Union[BertTokenizer, GPT2Tokenizer]): Pre-trained BERT or GPT2 tokenizer instance.
        max_len (int): Maximum sequence length for tokenization.
        mask_ratio (float): Token masking ratio for MLM task (0.0 to 1.0).
        target_name (Optional[List[str]]): List of target column names for downstream tasks.

    Example:
        >>> df = pd.DataFrame({
        ...     'input': ['CCO', 'COC'],
        ...     'HOMO': [-0.5, -0.6],
        ...     'LUMO': [-1.0, -1.1]
        ... })
        >>> # For MLM task
        >>> dataset = MyDataset(
        ...     task_type='mlm',
        ...     input_df=df,
        ...     vocab_file='vocab.txt',
        ...     tokenizer=tokenizer,
        ...     max_len=128,
        ...     mask_ratio=0.15,
        ... )
        >>> # For Downstream task
        >>> dataset = MyDataset(
        ...     task_type='downstream',
        ...     input_df=df,
        ...     vocab_file='vocab.txt',
        ...     tokenizer=tokenizer,
        ...     max_len=128,
        ...     target_name=['HOMO', 'LUMO']
        ... )

    Note:
        - Supports multiple task types with different label handling
    """
    def __init__(self, 
                 task_type: str,
                 input_df: pd.DataFrame, 
                 vocab_file: str,
                 tokenizer: Union[BertTokenizer, GPT2Tokenizer],
                 max_len: int,
                 mask_ratio: float,
                 target_name: Optional[List[str]]):
        self.task_type = task_type
        self.input_df = input_df
        self.vocab_file = vocab_file
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.mask_ratio = mask_ratio
        self.target_name = target_name

    def __len__(self) -> int:
        """
        Get the total number of samples in the dataset.

        Returns:
            int: Number of input strings in the dataset.
        """
        return len(self.input_df)

    def __getitem__(self, idx: int) -> Dict[str, Tensor]:
        """
        Get a single data sample from the dataset.

        Args:
            idx (int): Index of the sample to retrieve.

        Returns:
            Dict[str, Tensor]: A dictionary containing:
                - 'input_ids' (Tensor): Token IDs for the input string
                - 'attention_mask' (Tensor): Attention mask for the tokenized input
                - 'labels' (Tensor): Task-specific labels:
                    - MLM: Masked token IDs
                    - Downstream: Target values
                    - Predict: Placeholder (-1)
                    - Embedding: Target values or placeholder
                    - CausalLM: Same as input_ids

        Example:
            >>> dataset = MyDataset(...)
            >>> sample = dataset.__getitem__(0)

        Note:
            - Handles different label types based on task
            - Uses unified SMItokenizer for tokenization
        """
        # Get the input string at the specified index
        text = self.input_df['input'].iloc[idx]

        inputs: BatchEncoding = SMItokenizer(smiles=text, 
                                             vocab_file=self.vocab_file, 
                                             tokenizer=self.tokenizer, 
                                             max_len=self.max_len)
        
        # Convert the encoded input_ids and attention mask to tensors
        input_ids = torch.tensor(inputs['input_ids'], dtype=torch.long).squeeze(0)
        attention_mask = torch.tensor(inputs['attention_mask'], dtype=torch.long).squeeze(0)

        # Task-specific label processing
        if self.task_type == 'mlm':
            # For Masked Language Modeling (BERT)
            labels = input_ids.clone()
            rand = torch.rand(input_ids.shape)
            mask_arr = (rand < self.mask_ratio) & (input_ids != self.tokenizer.cls_token_id) & \
                       (input_ids != self.tokenizer.sep_token_id) & (input_ids != self.tokenizer.pad_token_id)

            input_ids[mask_arr] = self.tokenizer.mask_token_id

        elif self.task_type in ['downstream', 'embtuning']:
            # For downstream regression/classification tasks
            target_list = self.input_df[self.target_name].values
            labels = torch.tensor(target_list[idx], dtype=torch.float32)

        elif self.task_type == 'predict':
            # For prediction tasks (placeholder label)
            labels = torch.tensor(-1, dtype=torch.float32)

        elif self.task_type == 'causallm':
            # For Causal Language Modeling (GPT)
            labels = input_ids.clone()
            labels[input_ids == self.tokenizer.pad_token_id] = -100
        
        else:
            raise ValueError(f"Unsupported task type: {self.task_type}")

        return {'input_ids': input_ids,
                'labels': labels,
                'attention_mask': attention_mask}

def MyDataLoader(task_type: str, 
                 vocab_file: str, 
                 tokenizer: Union[BertTokenizer, GPT2Tokenizer], 
                 max_len: int, 
                 batch_size: int, 
                 mask_ratio: float, 
                 target_name: Optional[List[str]], 
                 df_train: pd.DataFrame, 
                 df_val: pd.DataFrame, 
                 df_test: pd.DataFrame,
                 num_workers: int) -> Tuple[Optional[DataLoader], Optional[DataLoader], Optional[DataLoader]]:
    """
    Create DataLoaders for training, validation, and testing datasets.

    Args:
        task_type (str): Type of task to perform:
            - 'mlm': Masked Language Modeling
            - 'downstream': Downstream regression/classification
            - 'embtuning': Embedding fine-tuning
            - 'predict': Prediction
            - 'causallm': Causal Language Modeling

        vocab_file (str): Path to the vocabulary file for SMILES tokenization.
        tokenizer (Union[BertTokenizer, GPT2Tokenizer]): Pre-trained BERT or GPT2 tokenizer instance.
        max_len (int): Maximum sequence length for tokenization.
        batch_size (int): Number of samples per batch.
        mask_ratio (float): Token masking ratio for MLM task (0.0 to 1.0).
        target_name (Optional[List[str]]): List of target column names.
        df_train (pd.DataFrame): Training dataset (None if not used).
        df_val (pd.DataFrame): Validation dataset (None if not used).
        df_test (pd.DataFrame): Testing dataset (None if not used).
        num_workers (int): Number of CPU cores for data loading.

    Returns:
        Tuple[Optional[DataLoader], Optional[DataLoader], Optional[DataLoader]]:
            - Training DataLoader (None if df_train is None)
            - Validation DataLoader (None if df_val is None)
            - Testing DataLoader (None if df_test is None)

    Example:
        >>> # For MLM task
        >>> train_loader, val_loader, test_loader = MyDataLoader(
        ...     task_type='mlm',
        ...     vocab_file='vocab.txt',
        ...     tokenizer=tokenizer,
        ...     max_len=128,
        ...     batch_size=32,
        ...     mask_ratio=0.15,
        ...     df_train=train_df,
        ...     df_val=val_df,
        ...     df_test=test_df,
        ...     num_workers=8
        ... )
        >>> # For Downstream task
        >>> train_loader, val_loader, test_loader = MyDataLoader(
        ...     task_type='downstream',
        ...     vocab_file='vocab.txt',
        ...     tokenizer=tokenizer,
        ...     max_len=128,
        ...     batch_size=32,
        ...     target_name=['HOMO', 'LUMO'],
        ...     df_train=train_df,
        ...     df_val=val_df,
        ...     df_test=test_df,
        ...     num_workers=4
        ... )

    """
    def create_loader(df: pd.DataFrame, is_train: bool) -> DataLoader:
        """
        Create a DataLoader from a DataFrame.

        Args:
            df (pd.DataFrame): Input DataFrame containing:
                - 'input': SMILES strings
                - target columns (if applicable)
            is_train (bool): Whether to shuffle the data (True for training).

        Returns:
            DataLoader: A PyTorch DataLoader with:
                - Shuffling enabled for training
                - Number of workers specified by num_workers
                - Batch size specified by batch_size
        """
        # Instantiate the MyDataset class
        dataset = MyDataset(task_type=task_type, 
                            input_df=df,
                            vocab_file=vocab_file,
                            tokenizer=tokenizer,
                            max_len=max_len,
                            mask_ratio=mask_ratio,
                            target_name=target_name
                            )

        # Return a DataLoader with optional shuffling for training
        return DataLoader(dataset, batch_size=batch_size, shuffle=is_train, num_workers=num_workers)

    # Create DataLoaders for training, validation, and testing datasets
    train_loader = create_loader(df_train, is_train=True) if df_train is not None else None
    val_loader = create_loader(df_val, is_train=False) if df_val is not None else None
    test_loader = create_loader(df_test, is_train=False) if df_test is not None else None

    return train_loader, val_loader, test_loader
