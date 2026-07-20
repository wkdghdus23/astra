"""
Model loading utilities.

This module provides helper functions to load pre-trained regression and generative models,
along with their corresponding tokenizers. It handles the specific initialization steps
required for BERT (regression) and GPT (generation) architectures.

Key Functions:
1. load_pretrained_reg_model: Loads a BERT-based regression model (EmbeddingTunedModel).
2. load_pretrained_gen_model: Loads a GPT-based generative model (GPTForCausalLM).
"""

from typing import List, Tuple
from transformers import GPT2Tokenizer, BertTokenizer, PreTrainedModel

def load_pretrained_reg_model(pretrained_model_path: str,
                              target_name: List[str],
                              freeze: bool = True) -> Tuple[PreTrainedModel, BertTokenizer]:
    """
    Loads a pre-trained regression model and its tokenizer.

    Initializes a BERT tokenizer with a specific vocabulary and loads an
    EmbeddingTunedModel (BERT-based) for property prediction.

    Args:
        pretrained_model_path (str): Path to the pre-trained model directory.
        target_name (List[str]): List of target property names (e.g., ['HOMO', 'LUMO']).
        freeze (bool): If True, freezes the model parameters (sets to eval mode and disables gradients).
                       Default: True.

    Returns:
        Tuple[PreTrainedModel, BertTokenizer]: The loaded model and tokenizer.
    """

    from astra.model import EmbeddingTunedModel

    # Initialize BERT tokenizer with custom vocabulary
    tokenizer = BertTokenizer(vocab_file=f"{pretrained_model_path}/../../vocab.txt", 
                              clean_up_tokenization_spaces=True, 
                              do_basic_tokenize=False, 
                              do_lower_case=False)

    # Load the embedding tuning block architecture
    model = EmbeddingTunedModel.from_pretrained_embtune_model(pretrained_path=pretrained_model_path, 
                                                              tokenizer=tokenizer, 
                                                              target_name=target_name)
    if freeze:
        model.eval()
        model.requires_grad_(False)

    return model, tokenizer


def load_pretrained_gen_model(pretrained_model_path: str,
                              freeze: bool = True) -> Tuple[PreTrainedModel, GPT2Tokenizer]:
    """
    Loads a pre-trained generative model and its tokenizer.

    Initializes a GPT tokenizer with a custom vocabulary and merges file,
    adds special tokens (PAD, BOS, EOS, UNK), and loads a GPTForCausalLM.

    Args:
        pretrained_model_path (str): Path to the pre-trained model directory.
        freeze (bool): If True, freezes the model parameters. Default: True.

    Returns:
        Tuple[PreTrainedModel, GPT2Tokenizer]: The loaded model and tokenizer.
    """

    from astra.model import GPTForCausalLM

    # Initialize GPT tokenizer with custom vocab and merges
    tokenizer = GPT2Tokenizer(vocab_file=f"{pretrained_model_path}/../../vocab.json",
                              merges_file=f"{pretrained_model_path}/../../merges.txt",
                              clean_up_tokenization_spaces=True)

    # Add special tokens required for generation tasks
    tokenizer.add_special_tokens({
        "pad_token": "[PAD]",
        "bos_token": "[BOS]",
        "eos_token": "[EOS]",
        "unk_token": "[UNK]"
        })

    # Load the GPT Causal Language Model
    model = GPTForCausalLM.from_pretrained(pretrained_model_path)

    if freeze:
        model.eval()
        model.requires_grad_(False)

    return model, tokenizer
