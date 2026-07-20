"""
BERT-based model with embedding finetuning tasks.

This module implements a specialized architecture for refineing embeddings of prediction model
through a embedding tuning block, enhancing prediction performance.

Key Features:
1. Lightweight embedding tuning block
2. Frozen BERT encoder and regression head for efficient training
3. Support for multiple target properties
"""

import os
import torch
import torch.nn as nn
from typing import List
from transformers import BertModel, BertTokenizer
from astra.model import BertForDownstream

class EmbeddingTunedModel(nn.Module):
    """
    BERT-based model with embedding fine-tuning for downstream regression.

    This model fine-tunes pre-trained BERT embeddings by introducing a lightweight
    embedding tuning block (MLP structure) before the final regression head.
    The BERT encoder and final FC layers are frozen during training, allowing only the embedding tuning block to be updated.

    Args:
        pretrained_model (BertForDownstream): Pre-trained BERT + FC model.

    Example:
        >>> tokenizer = initial_tokenizer_with_vocabulary("vocab.txt", ["HOMO", "LUMO"])
        >>> pretrained_model = BertForDownstream.from_pretrained_model(
        ...     pretrained_path='pretrained_model_dir',
        ...     tokenizer=tokenizer,
        ...     target_name=['HOMO', 'LUMO']
        ... )
        >>> model = EmbeddingTunedModel(pretrained_model)

    Note:
        - Uses mean pooling with attention mask for sequence representation
        - Only the embedding tuning block is updated during training
        - Enhances pre-trained models performance
    """
    def __init__(self, pretrained_model: BertForDownstream) -> None:
        super().__init__()

        # Validate inputs
        if not isinstance(pretrained_model, BertForDownstream):
            raise ValueError("pretrained_model must be a BertForDownstream instance")
        if pretrained_model.bert is None:
            raise ValueError("pretrained_model must have a valid BERT encoder")
        if pretrained_model.fc is None:
            raise ValueError("pretrained_model must have a valid regression head")

        # Load the pretrained BERT encoder
        self.bert = pretrained_model.bert
        self.embedding_size = self.bert.config.hidden_size
        self.target_name = pretrained_model.target_name

        # Define the embedding tuning block (MLP) to tune mean pooled embeddings
        self.embtune_block = nn.Sequential(
            nn.Linear(self.embedding_size, self.embedding_size),
            nn.GELU(),
            nn.Linear(self.embedding_size, self.embedding_size)
        )

        # Load the pretrained FC layer (regression head)
        self.fc = pretrained_model.fc

        # Add dropout layer for regularization
        self.dropout = nn.Dropout(0.3)

        # Target scaler buffers (initialized and copied from base model if present)
        self.register_buffer('y_mean', torch.zeros(len(self.target_name)))
        self.register_buffer('y_scale', torch.ones(len(self.target_name)))
        self.register_buffer('y_scaler_fitted', torch.tensor(0, dtype=torch.int64))

        # If base model has scaler fitted, copy values
        if hasattr(pretrained_model, 'y_scaler_fitted') and pretrained_model.y_scaler_fitted.item() == 1:
            self.y_mean.copy_(pretrained_model.y_mean.detach())
            self.y_scale.copy_(pretrained_model.y_scale.detach())
            self.y_scaler_fitted.fill_(1)

    @property
    def num_targets(self) -> int:
        return len(self.target_name)

    def fit_target_scaler(self, y: torch.Tensor) -> None:
        if y.dim() == 1:
            y = y.unsqueeze(0)
        mean = y.float().mean(dim=0)
        std = y.float().std(dim=0, unbiased=False)
        std = torch.where(std == 0, torch.ones_like(std), std)
        self.y_mean.copy_(mean.detach().to(self.y_mean.device))
        self.y_scale.copy_(std.detach().to(self.y_scale.device))
        self.y_scaler_fitted.fill_(1)

    def transform_y(self, y: torch.Tensor) -> torch.Tensor:
        if self.y_scaler_fitted.item() == 0:
            return y
        return (y - self.y_mean) / self.y_scale

    def inverse_transform_y(self, y_pred: torch.Tensor) -> torch.Tensor:
        if self.y_scaler_fitted.item() == 0:
            return y_pred
        return y_pred * self.y_scale + self.y_mean

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the embedding-tuned model.

        Args:
            input_ids (torch.Tensor): Input token IDs tensor of shape (batch_size, sequence_length).
            attention_mask (torch.Tensor): Attention mask tensor of shape (batch_size, sequence_length).

        Returns:
            torch.Tensor: Predicted target values tensor of shape (batch_size, num_targets).
                Each value represents the predicted property for each target.

        Example:
            >>> input_ids = torch.tensor([[8, 7, 5, 0, 0]])
            >>> attention_mask = torch.tensor([[1, 1, 1, 0, 0]])
            >>> predictions = model(input_ids, attention_mask)
            >>> predictions.shape
            torch.Size([1, 2])  # Assuming 2 target columns
        """
        # Pass inputs through frozen BERT encoder
        outputs = self.bert(
                input_ids=input_ids, 
                attention_mask=attention_mask
                )
        last_hidden = outputs.last_hidden_state

        # Apply mean pooling considering the attention mask
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden.size())
        sum_embeddings = torch.sum(last_hidden * input_mask_expanded, dim=1)
        sum_mask = input_mask_expanded.sum(1).clamp(min=1e-9)
        mean_output = sum_embeddings / sum_mask

        # Pass pooled embedding through embedding tuning block
        mean_output = self.dropout(mean_output)
        tuned_emb = self.embtune_block(mean_output) + mean_output

        # Final prediction through frozen FC layer
        prediction = self.fc(tuned_emb)
        return prediction

    @classmethod
    def from_pretrained_embtune_model(cls, pretrained_path: str, tokenizer: BertTokenizer, target_name: List[str]) -> "EmbeddingTunedModel":
        """
        Load a pre-trained BERT model with embedding tuning block.

        Args:
            pretrained_path (str): Path to the directory containing pre-trained model weights.
                Directory must contain:
                - pytorch_model.bin: Model weights
                - config.json: Model configuration
                - vocab.txt: Vocabulary file
                - *.pt: State dictionary for embedding tuning block
            tokenizer (BertTokenizer): Pre-trained tokenizer instance.
            target_name (List[str]): List of target column names for prediction.

        Returns:
            EmbeddingTunedModel: An instance of EmbeddingTunedModel with the pre-trained weights loaded.

        Example:
            >>> tokenizer = initial_tokenizer_with_vocabulary("vocab.txt", ["HOMO", "LUMO"])
            >>> model = EmbeddingTunedModel.from_pretrained_embtune_model(
            ...     pretrained_path='pretrained_model_dir',
            ...     tokenizer=tokenizer,
            ...     target_name=['HOMO', 'LUMO']
            ... )

        Note:
            - Preserves the pre-trained model's configuration
            - Maintains chemical tokenization through tokenizer
            - Only the embedding tuning block is updated during training
            - Ready for immediate use in both training and inference
        """
        # Initialize base BertForDownstream model
        base_model = BertForDownstream(tokenizer=tokenizer, target_name=target_name)
        model = cls(base_model)

        # Reload the BERT encoder (using HuggingFace pretrained loading)
        model.bert = BertModel.from_pretrained(pretrained_path)

        # Find the saved state dict (assumes a single .pt file in directory)
        state_dict = next(
            torch.load(os.path.join(pretrained_path, f), weights_only=True)
            for f in os.listdir(pretrained_path) if f.endswith('.pt')
        )
        
        mapped_state_dict = {}
        for key, value in state_dict.items():
            if key.startswith("bias_layer."):
                new_key = key.replace("bias_layer.", "embtune_block.", 1)
                mapped_state_dict[new_key] = value
            else:
                mapped_state_dict[key] = value

        # Load state dict (may ignore some keys if embedding tuning block is newly added)
        model.load_state_dict(state_dict, strict=False)

        return model
