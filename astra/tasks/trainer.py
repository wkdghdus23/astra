"""
Training model for specified task.

This module provides training and evaluation functions for various tasks:
1. MLM (Masked Language Modeling) pretraining
2. Downstream regression for molecular property prediction
3. Embedding finetuning
4. CausalLM (Causal Language Modeling) for generation

Key Features:
1. Mixed precision training for improved efficiency
2. Learning rate scheduling with warmup
3. Model checkpointing and saving
4. Comprehensive metrics tracking
5. Support for multiple transformer architectures
"""

import torch
import pandas as pd
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch import Tensor
from tqdm.auto import tqdm
from typing import Union, List, Tuple, Optional
from torch.nn import HuberLoss, L1Loss
from torch.utils.data import DataLoader, random_split
from transformers import (BertTokenizer, BertForMaskedLM, BertModel, 
                        GPT2Tokenizer, GPT2LMHeadModel,
                        get_cosine_schedule_with_warmup)
from astra.utils import adjust_learning_rate
from astra.data import MyDataLoader, permuted_df, multiprocess_permutation
from astra.model import GPTForCausalLM

def train(task_type: str,
          model: Union[BertForMaskedLM, BertModel, GPTForCausalLM],
          batch_size: int,
          epochs: int,
          vocab_file: str,
          tokenizer: Union[BertTokenizer, GPT2Tokenizer],
          max_len: int,
          lr: float,
          num_permutation: int,
          min_lr: float,
          mask_ratio: float,
          target_name: List[str],
          modelsavepath: str,
          df: pd.DataFrame,
          trainsize: float,
          testsize: float,
          num_workers: int,
          device: torch.device,
          amp: bool) -> None:
    """
    Train a transformer model for various tasks.

    Args:
        task_type (str): Type of training task:
            - 'mlm': Masked Language Modeling pretraining
            - 'downstream': Full model training for property prediction
            - 'embtuning': Fine-tuning only the embedding tuning block
            - 'causallm': Causal Language Modeling for generation
        model (Union[BertForMaskedLM, BertModel, GPTForCausalLM]): BERT-based or GPT2-based model to be trained.
        batch_size (int): Number of samples per batch.
        epochs (int): Number of training epochs.
        vocab_file (str): Path to the vocabulary file for tokenization.
        tokenizer (Union[BertTokenizer, GPT2Tokenizer]): Tokenizer instance for input processing.
        max_len (int): Maximum sequence length for tokenization.
        lr (float): Initial learning rate.
        num_permutation (int): Number of SMILES permutations per molecule.
        min_lr (float): Minimum learning rate for the scheduler.
        mask_ratio (float): Ratio of tokens to mask (for MLM task).
        target_name (List[str]): List of target column names for downstream and embedding tuning tasks.
        modelsavepath (str): Path to save the trained model.
        df (pd.DataFrame): Input DataFrame for training.
        trainsize (float): Proportion of data for training (e.g., 0.8 for 80%).
        testsize (float): Proportion of data for testing (e.g., 0.1 for 10%).
        num_workers (int): Number of CPU cores for data loading.
        device (torch.device): Device for training ('cpu' or 'cuda').
        amp (bool): Whether to use Automatic Mixed Precision.

    Returns:
        None

    Example:
        >>> tokenizer = initial_tokenizer_with_vocabulary("vocab.txt", ["HOMO", "LUMO"])
        >>> model = BertForDownstream(
        ...     tokenizer=tokenizer,
        ...     target_name=['HOMO', 'LUMO'],
        ...     hidden_size=768,
        ...     num_attention_heads=12,
        ...     num_hidden_layers=12
        ... )
        >>> train(
        ...     task_type='downstream',
        ...     model=model,
        ...     batch_size=32,
        ...     epochs=10,
        ...     vocab_file='vocab.txt',
        ...     tokenizer=tokenizer,
        ...     max_len=128,
        ...     lr=2e-5,
        ...     num_permutation=4,
        ...     min_lr=1e-6,
        ...     mask_ratio=0.00,
        ...     target_name=['HOMO', 'LUMO'],
        ...     modelsavepath='saved_models/mlm_model',
        ...     df=df,
        ...     trainsize=0.8,
        ...     testsize=0.1,
        ...     num_workers=4,
        ...     device='cuda',
        ...     amp=True
        ... )

    Note:
        - Supports both training and evaluation modes
        - Mixed precision improves training efficiency
        - Learning rate scheduling with warmup phase
    """
    # Move model to the specified device
    model.to(device)

    # Calculate the number of samples for training, validation, and testing.
    train_size = int(trainsize * len(df))
    test_size = int(testsize * len(df))
    val_size = len(df) - train_size - test_size
        
    # Randomly split the dataset into a combined training/validation set and a separate test set.
    train_subset, val_subset, test_subset = random_split(df, [train_size, val_size, test_size])

    # Extract DataFrames for training/validation and test subsets.
    df_train0 = df.iloc[train_subset.indices].reset_index(drop=True)
    df_val = df.iloc[val_subset.indices].reset_index(drop=True)
    df_test = df.iloc[test_subset.indices].reset_index(drop=True) if not testsize == 0.0 else None

    # Fit target scaler once on remain set (train+val pool) for downstream/embtuning
    if task_type in ['downstream', 'embtuning'] and hasattr(model, 'y_scaler_fitted'):
        y_train = torch.tensor(df_train0[target_name].values, dtype=torch.float32, device=device)
        model.fit_target_scaler(y_train)

    total_steps = int((train_size / batch_size) * epochs)

    # Define optimizer and learning rate scheduler
    optimizer = optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=0.05)
    scaler = torch.amp.GradScaler(device.type) if amp else None

    # Define loss functions
    loss_fn = HuberLoss(reduction='mean', delta=1.0)
    loss_mae = nn.L1Loss()

    # Scheduler for warming-up and cool-down of training
    warmup_steps = int(total_steps * 0.1)
    scheduler = get_cosine_schedule_with_warmup(optimizer,
                                                num_warmup_steps=warmup_steps,
                                                num_training_steps=total_steps,
                                                num_cycles=0.5)
    # Training loop
    for epoch in range(epochs):
        print(f"Original training data length: {len(df_train0)}")

        # Apply permutation to the dynamically generated training set.
        if num_workers == 0:
            df_train = permuted_df(df=df_train0, num_permutation=num_permutation, target_name=target_name)
        elif num_workers > 0:
            df_train = multiprocess_permutation(df=df_train0, num_permutation=num_permutation, target_name=target_name, num_workers=num_workers)

        print(f"Permuted training data length: {len(df_train)}")

        # Create new DataLoaders for the dynamically updated training, validation, and test sets.
        train_dataloader, val_dataloader, test_dataloader = MyDataLoader(task_type=task_type,
                                                                         vocab_file=vocab_file,
                                                                         tokenizer=tokenizer,
                                                                         max_len=max_len,
                                                                         batch_size=batch_size,
                                                                         mask_ratio=mask_ratio,
                                                                         target_name=target_name,
                                                                         df_train=df_train,
                                                                         df_val=df_val,
                                                                         df_test=df_test,
                                                                         num_workers=num_workers)
        
        # Training step
        model.train()

        # Embedding tuning task
        if task_type == 'embtuning':
            # Switch BERT encoder and FC layer to evaluation mode
            # (Disable dropout, fix LayerNorm statistics, ensure stable inference behavior)
            model.bert.eval()
            model.fc.eval()

            # Freeze BERT encoder and FC layer parameters to prevent weight updates during training
            for param_bert, param_fc in zip(model.bert.parameters(), model.fc.parameters()):
                param_bert.requires_grad = False
                param_fc.requires_grad = False

        # Initialize total loss and MAE
        total_loss = 0
        total_mae = 0.0 if task_type in ['downstream', 'embtuning'] else None

        # Iterate over each batch of training data
        for batch in tqdm(train_dataloader, desc=f"Training Epoch {epoch + 1}/{epochs}"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            # Zero the gradients
            optimizer.zero_grad()

            # Forward pass
            with torch.amp.autocast(device.type, enabled=amp):
                if task_type in ['mlm', 'causallm']:
                    outputs = model(input_ids=input_ids, labels=labels, attention_mask=attention_mask)
                    loss = outputs.loss

                elif task_type in ['downstream', 'embtuning']:
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                    scaled_labels = model.transform_y(labels)
                    loss = loss_fn(outputs, scaled_labels)
                    mae_loss = loss_mae(model.inverse_transform_y(outputs), labels)
                    total_mae += mae_loss.item() * labels.shape[0]

            # Backward pass and optimization
            if scaler:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.shape[0]

            # Update learning rate with scheduler
            scheduler.step()
            adjust_learning_rate(optimizer, min_lr=min_lr)

        # Print average training loss for the epoch
        avg_train_loss = total_loss / len(train_dataloader.dataset)
        avg_train_mae = total_mae / len(train_dataloader.dataset) if task_type in ['downstream', 'embtuning'] else None
        print(f"Epoch {epoch + 1}/{epochs}, Training Loss: {avg_train_loss:.5f}, MAE: {avg_train_mae}")

        # Validation step
        avg_val_loss, avg_val_mae = evaluate(task_type, model, val_dataloader, device, loss_fn if task_type in ['downstream', 'embtuning'] else None)
        print(f"Epoch {epoch + 1}/{epochs}, Validation Loss: {avg_val_loss:.5f}, MAE: {avg_val_mae}")

    # Test step
    if test_dataloader is not None:
        avg_test_loss, avg_test_mae = evaluate(task_type, model, test_dataloader, device, loss_fn if task_type in ['downstream', 'embtuning'] else None)
        print(f"Test Loss: {avg_test_loss:.5f}, MAE: {avg_test_mae}")

    # Save the trained model
    if task_type == 'causallm':
        model.save_pretrained(modelsavepath)

    elif task_type == 'mlm':
        model.model.save_pretrained(modelsavepath)

    else:
        model.bert.save_pretrained(modelsavepath)
        torch.save(model.state_dict(), f"{modelsavepath}/DownstreamModel.pt")
        df_test.to_csv(f"{modelsavepath}/Testset.csv")
    
    return

def evaluate(task_type: str,
             model: Union[BertForMaskedLM, BertModel, GPTForCausalLM],
             dataloader: DataLoader,
             device: torch.device,
             loss_fn: nn.Module) -> Tuple[float, Optional[float]]:
    """
    Evaluate the model on a given dataset.

    Args:
        task_type (str): Type of evaluation task:
            - 'mlm': Masked Language Modeling
            - 'downstream': Property prediction
            - 'embtuning': Bias-corrected embedding evaluation
            - 'causallm': Causal Language Modeling for generation
        model (Union[BertForMaskedLM, BertModel, GPTForCausalLM]): BERT-based model to evaluate.
        dataloader (DataLoader): DataLoader for evaluation data.
        device (torch.device): Device for evaluation ('cpu' or 'cuda').
        loss_fn (nn.Module): Loss function for evaluation.

    Returns:
        Tuple[float, Optional[float]]: 
            - average_loss: Mean evaluation loss across all batches
            - average_mae: Mean Absolute Error (or None if not applicable)

    Example:
        >>> # MLM Evaluation
        >>> model = BertForMLM.from_pretrained(...)
        >>> dataloader = DataLoader(...)
        >>> loss, maes = evaluate(
        ...     task_type='mlm',
        ...     model=model,
        ...     dataloader=dataloader,
        ...     device='cuda',
        ...     loss_fn=nn.CrossEntropyLoss()
        ... )

        >>> # Downstream Evaluation
        >>> model = BertForDownstream.from_pretrained(...)
        >>> dataloader = DataLoader(...)
        >>> loss, maes = evaluate(
        ...     task_type='downstream',
        ...     model=model,
        ...     dataloader=dataloader,
        ...     device='cuda',
        ...     loss_fn=nn.HuberLoss()
        ... )

    Note:
        - Evaluates model in inference mode (model.eval())
        - Tracks both loss and MAE metrics
        - Uses torch.no_grad() for efficient evaluation
    """
    # Set the model to evaluation mode (disables dropout, etc.)
    model.eval()
    total_loss = 0.0
    total_mae = 0.0 if task_type in ['downstream', 'embtuning'] else None
    total_samples = 0
    loss_mae = nn.L1Loss()

    # Disable gradient calculation for evaluation to save memory
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            # Move inputs and labels to the appropriate device
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            total_samples += labels.shape[0]

            # Forward pass through the model
            if task_type in ['mlm', 'causallm']:
                outputs = model(input_ids=input_ids, labels=labels, attention_mask=attention_mask)
                loss = outputs.loss
            elif task_type in ['downstream', 'embtuning']:
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                scaled_labels = model.transform_y(labels)
                loss = loss_fn(outputs, scaled_labels)
                mae_loss = loss_mae(model.inverse_transform_y(outputs), labels)
                total_mae += mae_loss.item() * labels.shape[0]

            total_loss += loss.item() * labels.shape[0]

    # Normalize loss and MAE by dataset size
    dataset_size = len(dataloader.dataset) if total_samples > 0 else 1
    average_loss = total_loss / dataset_size
    average_mae = total_mae / dataset_size if task_type in ['downstream', 'embtuning'] else None

    return average_loss, average_mae
