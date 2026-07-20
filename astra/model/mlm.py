"""
BERT-based Masked Language Model (MLM) implementation for SMILES sequence prediction.

This module provides a custom implementation of BERT for Masked Language Modeling
tailored for SMILES strings, enabling chemical sequence prediction and generation.

Key Features:
1. Custom BERT configuration for SMILES tokenization
2. Support for pre-trained model loading
3. MLM-specific model architecture
4. Integration with customized tokenizer
"""

import torch
import torch.nn as nn
from typing import List
from transformers import BertConfig, BertForMaskedLM, BertTokenizer
from transformers.modeling_outputs import MaskedLMOutput

class BertForMLM(nn.Module):
    """
    BERT-based Masked Language Model (MLM) for SMILES sequence prediction.

    Args:
        tokenizer (BertTokenizer): Pre-trained BERT tokenizer instance.
        hidden_size (int): Dimensionality of the encoder layers. Default: 768
        num_attention_heads (int): Number of attention heads. Default: 12
        num_hidden_layers (int): Number of Transformer encoder layers. Default: 12

    Example:
        >>> tokenizer = initial_tokenizer_with_vocabulary("vocab.txt", None)
        >>> model = BertForMLM(
        ...     tokenizer=tokenizer,
        ...     hidden_size=768,
        ...     num_attention_heads=12,
        ...     num_hidden_layers=12
        ... )

    Note:
        - Uses BERT-base configuration as default
        - Supports both training and inference modes
        - Preserves chemical tokenization through tokenizer
    """
    def __init__(self,
                 tokenizer: BertTokenizer,
                 hidden_size: int = 768, 
                 num_attention_heads: int = 12, 
                 num_hidden_layers: int = 12):
        super(BertForMLM, self).__init__()
        
        # Validate inputs
        if not isinstance(tokenizer, BertTokenizer):
            raise ValueError("tokenizer must be a BertTokenizer instance")
        if not isinstance(hidden_size, int) or hidden_size <= 0:
            raise ValueError("hidden_size must be a positive integer")
        if not isinstance(num_attention_heads, int) or num_attention_heads <= 0:
            raise ValueError("num_attention_heads must be a positive integer")
        if not isinstance(num_hidden_layers, int) or num_hidden_layers <= 0:
            raise ValueError("num_hidden_layers must be a positive integer")

        # Configure BERT model for Masked Language Modeling
        self.tokenizer = tokenizer
        self.config = BertConfig.from_pretrained('bert-base-cased')
        self.config.is_decoder = False
        self.config.hidden_size = hidden_size
        self.config.num_attention_heads = num_attention_heads
        self.config.num_hidden_layers = num_hidden_layers
        self.config.vocab_size = self.tokenizer.vocab_size

        # Initialize the BERT model for Masked Language Modeling
        self.model = BertForMaskedLM(self.config)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor, attention_mask: torch.Tensor) -> MaskedLMOutput:
        """
        Forward pass through the MLM model.

        Args:
            input_ids (torch.Tensor): Input token IDs tensor of shape (batch_size, sequence_length).
            labels (torch.Tensor): Target token IDs tensor of shape (batch_size, sequence_length).
            attention_mask (torch.Tensor): Attention mask tensor of shape (batch_size, sequence_length).

        Returns:
            transformers.modeling_outputs.MaskedLMOutput:
                - loss: MLM loss if labels are provided (None in inference mode)
                - logits: Prediction scores before Softmax
                - hidden_states: Hidden states from each layer
                - attentions: Attention weights from each layer

        Example:
            >>> input_ids = torch.tensor([[1, 2, 3, 0, 0]])
            >>> labels = torch.tensor([[2, 4, 7, 0, 0]])
            >>> attention_mask = torch.tensor([[1, 1, 1, 0, 0]])
            >>> outputs = model(input_ids, labels, attention_mask)
            >>> loss = outputs.loss
            >>> logits = outputs.logits
        """
        return self.model(
                input_ids=input_ids, 
                labels=labels, 
                attention_mask=attention_mask
                )

    @classmethod
    def from_pretrained_model(cls, pretrained_path: str, tokenizer: BertTokenizer) -> "BertForMLM":
        """
        Load a pre-trained MLM model from a directory.

        Args:
            pretrained_path (str): Path to the directory containing pre-trained model weights.
                Directory must contain:
                - pytorch_model.bin: Model weights
                - config.json: Model configuration
            tokenizer (BertTokenizer): Pre-trained tokenizer instance.

        Returns:
            BertForMLM: An instance of BertForMLM with the pre-trained weights loaded.

        Example:
            >>> tokenizer = initial_tokenizer_with_vocabulary("vocab.txt", None)
            >>> model = BertForMLM.from_pretrained_model('pretrained_model_dir', tokenizer)

        Note:
            - Preserves the pre-trained model's configuration
            - Maintains chemical tokenization through tokenizer
        """
        model = cls(tokenizer=tokenizer)
        model.model = BertForMaskedLM.from_pretrained(pretrained_path)
        return model
