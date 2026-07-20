"""
BERT-based model for downstream regression tasks with SMILES strings.

This module implements a BERT-based architecture for predicting chemical properties
from SMILES strings, supporting both training from scratch and fine-tuning of
pre-trained models.

Key Features:
1. BERT-based feature extraction for SMILES strings
2. Mean pooling with attention mask
3. Custom fully-connected layers for regression
"""

import torch
import torch.nn as nn
from typing import List
from transformers import BertConfig, BertModel, BertTokenizer

class BertForDownstream(nn.Module):
    """
    BERT-based model for downstream regression tasks.

    Args:
        tokenizer (BertTokenizer): Pre-trained BERT tokenizer instance.
        target_name (List[str]): List of target column names for prediction.
        hidden_size (int): Dimensionality of the encoder layers. Default: 768
        num_attention_heads (int): Number of attention heads. Default: 12
        num_hidden_layers (int): Number of Transformer encoder layers. Default: 12

    Attributes:
        tokenizer (BertTokenizer): Tokenizer used for SMILES tokenization.
        config (BertConfig): Configuration for the BERT model.
        bert (BertModel): BERT model for feature extraction.
        fc (nn.Sequential): Fully connected layers for regression.
        dropout (nn.Dropout): Dropout layer for regularization.
        target_name (List[str]): List of target column names.

    Example:
        >>> tokenizer = initial_tokenizer_with_vocabulary("vocab.txt", ["HOMO", "LUMO"])
        >>> model = BertForDownstream(
        ...     tokenizer=tokenizer,
        ...     target_name=['HOMO', 'LUMO'],
        ...     hidden_size=768,
        ...     num_attention_heads=12,
        ...     num_hidden_layers=12
        ... )

    Note:
        - Uses mean pooling with attention mask for sequence representation
        - Supports multiple target properties through target_name
        - Applies dropout (0.3) for regularization
    """
    def __init__(self,
                 tokenizer: BertTokenizer,
                 target_name: List[str],
                 hidden_size: int = 768,
                 num_attention_heads: int = 12,
                 num_hidden_layers: int = 12):
        super(BertForDownstream, self).__init__()
        
        # Validate inputs
        if not isinstance(tokenizer, BertTokenizer):
            raise ValueError("tokenizer must be a BertTokenizer instance")
        if not isinstance(hidden_size, int) or hidden_size <= 0:
            raise ValueError("hidden_size must be a positive integer")
        if not isinstance(num_attention_heads, int) or num_attention_heads <= 0:
            raise ValueError("num_attention_heads must be a positive integer")
        if not isinstance(num_hidden_layers, int) or num_hidden_layers <= 0:
            raise ValueError("num_hidden_layers must be a positive integer")

        # Configure BERT model from scratch (random initialization)
        self.tokenizer = tokenizer
        self.config = BertConfig.from_pretrained('bert-base-cased')
        self.config.is_decoder = False
        self.config.hidden_size = hidden_size
        self.config.num_attention_heads = num_attention_heads
        self.config.num_hidden_layers = num_hidden_layers
        self.config.vocab_size = self.tokenizer.vocab_size

        self.bert = BertModel(self.config)
        self.target_name = target_name

        # Create fully connected layers for regression
        self.fc = nn.Sequential(
            nn.Linear(self.bert.config.hidden_size, self.bert.config.hidden_size),
            nn.GELU(),
            nn.Linear(self.bert.config.hidden_size, self.bert.config.hidden_size),
            nn.Linear(self.bert.config.hidden_size, len(self.target_name))
            )

        # Add dropout layer for regularization
        self.dropout = nn.Dropout(0.3)

        # Target scaler buffers
        self.register_buffer('y_mean', torch.zeros(len(self.target_name)))
        self.register_buffer('y_scale', torch.ones(len(self.target_name)))
        self.register_buffer('y_scaler_fitted', torch.tensor(0, dtype=torch.int64))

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
        Forward pass through the model for downstream regression.

        Args:
            input_ids (torch.Tensor): Input token IDs tensor of shape (batch_size, sequence_length).
            attention_mask (Optional[torch.Tensor]): Attention mask tensor of shape (batch_size, sequence_length).

        Returns:
            torch.Tensor: Predicted target values tensor of shape (batch_size, num_targets).

        Example:
            >>> input_ids = torch.tensor([[5, 6, 7, 7, 0]])
            >>> attention_mask = torch.tensor([[1, 1, 1, 1, 0]])
            >>> predictions = model(input_ids, attention_mask)
            >>> predictions.shape
            torch.Size([1, 2])  # Assuming 2 target columns
        """
        # Forward pass through BERT model
        outputs = self.bert(
                input_ids=input_ids, 
                attention_mask=attention_mask
                )
        
        # Extract all token embeddings
        last_hidden = outputs.last_hidden_state

        # Mean pooling with attention mask
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden.size())
        sum_embeddings = torch.sum(last_hidden * input_mask_expanded, 1)
        sum_mask = input_mask_expanded.sum(1).clamp(min=1e-9)
        mean_output = sum_embeddings / sum_mask

        # Apply dropout and FC
        mean_output = self.dropout(mean_output)
        prediction = self.fc(mean_output)

        return prediction

    @classmethod
    def from_pretrained_model(cls, pretrained_path: str, tokenizer: BertTokenizer, target_name: List[str]) -> "BertForDownstream":
        """
        Load a pre-trained BERT model for downstream regression.

        Args:
            pretrained_path (str): Path to the directory containing pre-trained model weights.
                Directory must contain:
                - pytorch_model.bin: Model weights
                - config.json: Model configuration
                - vocab.txt: Vocabulary file
            tokenizer (BertTokenizer): Pre-trained tokenizer instance.
            target_name (List[str]): List of target column names for prediction.

        Returns:
            BertForDownstream: An instance of BertForDownstream with the pre-trained weights loaded.

        Example:
            >>> tokenizer = initial_tokenizer_with_vocabulary("vocab.txt", ["HOMO", "LUMO"])
            >>> model = BertForDownstream.from_pretrained_model(
            ...     pretrained_path='pretrained_model_dir',
            ...     tokenizer=tokenizer,
            ...     target_name=['HOMO', 'LUMO']
            ... )

        Note:
            - Preserves the pre-trained model's configuration
            - Maintains chemical tokenization through tokenizer
            - Ready for immediate use in both training and inference
        """
        model = cls(tokenizer=tokenizer, target_name=target_name)
        model.bert = BertModel.from_pretrained(pretrained_path)
        return model
