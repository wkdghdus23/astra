"""
GPT-based Causal Language Model (CausalLM) implementation for SMILES generation.

This module provides a custom implementation of GPT-2 for Causal Language Modeling
tailored for SMILES strings, enabling de novo molecule generation.

Key Features:
1. GPT-2 based architecture for autoregressive generation
2. Integration with HuggingFace Transformers library
3. Support for pre-trained model loading and fine-tuning
"""

import math
import torch
import torch.nn as nn
from typing import List, Optional
from transformers import GPT2Config, GPT2LMHeadModel, GPT2PreTrainedModel, GPT2Tokenizer, GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast

class GPTForCausalLM(GPT2PreTrainedModel, GenerationMixin):
    """
    GPT-2 based Causal Language Model for SMILES generation.

    Args:
        config (GPT2Config): Configuration class for GPT-2 model.

    Attributes:
        transformer (GPT2LMHeadModel): The underlying GPT-2 model.

    Example:
        >>> config = GPT2Config(vocab_size=1000, n_embd=768, n_layer=12, n_head=12)
        >>> model = GPTForCausalLM(config)
    
    Note:
        - Inherits from GPT2PreTrainedModel and GenerationMixin
        - Supports standard GPT-2 generation methods (generate, sample, etc.)
    """
    def __init__(self, config: GPT2Config) -> None:
        super().__init__(config)

        self.transformer = GPT2LMHeadModel(config)

    def get_output_embeddings(self) -> nn.Module:
        """Returns the model's output embeddings."""
        return self.transformer.get_output_embeddings()

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        """Sets the model's output embeddings."""
        self.transformer.set_output_embeddings(new_embeddings)

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        """
        Forward pass through the CausalLM model.

        Args:
            input_ids (torch.LongTensor): Indices of input sequence tokens in the vocabulary.
            attention_mask (Optional[torch.Tensor]): Mask to avoid performing attention on padding token indices.
            past_key_values (Optional[List[torch.FloatTensor]]): Pre-computed hidden-states (key and values in the attention blocks).
            labels (Optional[torch.LongTensor]): Labels for computing the language modeling loss.
            use_cache (Optional[bool]): If set to True, past_key_values key value states are returned.

        Returns:
            CausalLMOutputWithPast: Object containing loss, logits, and past key values.
        """

        inputs_embeds = self.transformer.transformer.wte(input_ids)

        outputs = self.transformer(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            labels=labels,
            output_hidden_states=True,
            **kwargs,
        )

        return outputs

    def prepare_inputs_for_generation(self, input_ids: torch.LongTensor, past_key_values: Optional[List[torch.FloatTensor]] = None, **kwargs) -> dict:
        """
        Prepares inputs for generation.

        Args:
            input_ids (torch.LongTensor): Input token IDs.
            past_key_values (Optional[List[torch.FloatTensor]]): Past key values for faster generation.

        Returns:
            dict: Dictionary of model inputs.
        """
        if past_key_values:
            input_ids = input_ids[:, -1:]

        model_inputs = {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "use_cache": kwargs.get("use_cache"),
            "attention_mask": kwargs.get("attention_mask"),
        }
        return model_inputs
