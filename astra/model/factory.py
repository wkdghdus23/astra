"""
Model factory for creating and initializing various models.

This module centralizes model creation logic based on command-line arguments,
making the main script cleaner. It handles the instantiation of different model
architectures (BERT-based and GPT-based) and the loading of pre-trained weights.

Key Features:
- Creates models directly from an `argparse.Namespace` object.
- Supports different model architectures (MLM, Downstream, EmbeddingTuned, CausalLM).
- Handles logic for initializing from scratch or loading pre-trained weights.
- Centralizes model creation for training, prediction, and generation tasks.
"""
import os
import torch
import argparse
from typing import List, Union, Optional
from transformers import BertTokenizer, BertModel, GPT2Tokenizer, GPT2Config
from astra.model import BertForMLM, BertForDownstream, EmbeddingTunedModel, GPTForCausalLM

def create_model(args: argparse.Namespace,
                 tokenizer: Union[BertTokenizer, GPT2Tokenizer],
                 target_name: Optional[List[str]],
                 pretrained_path: str) -> torch.nn.Module:
    """
    Creates and initializes a model instance.

    This factory function acts as a dispatcher, interpreting the `args.task`
    and other flags to construct the correct model for the job.

    Args:
        args (argparse.Namespace): An object containing all parsed command-line arguments.
        tokenizer (Union[BertTokenizer, GPT2Tokenizer]): The tokenizer instance.
        target_name (Optional[List[str]]): List of target property names, used for downstream tasks.
        pretrained_path (str): The path to the pre-trained model directory.

    Returns:
        torch.nn.Module: An instantiated PyTorch model, ready for use.
    """
    # --- Model creation logic is dispatched based on the task type ---

    if args.task in ['mlm', 'downstream', 'embtuning', 'predict']:
        if not isinstance(tokenizer, BertTokenizer):
            raise ValueError(f"{args.task} task requires a BertTokenizer.")

    elif args.task in ['causallm', 'generate']:
        if not isinstance(tokenizer, GPT2Tokenizer):
            raise ValueError(f"{args.task} task requires a GPT2Tokenizer.")

    else:
        # In case an unknown task is provided
        raise ValueError(f"Unknown task: {args.task}")

    # Task type: Masked Language Modeling (MLM)
    if args.task == 'mlm':
        # Load pre-trained BERT model or initialize a new one
        if args.pretrained == 'None':
            model = BertForMLM(tokenizer=tokenizer)
        else:
            model = BertForMLM.from_pretrained_model(tokenizer=tokenizer,
                                                     pretrained_path=args.pretrained)

    # Task type: Downstream task for target prediction
    elif args.task == 'downstream':
        # Load pre-trained BERT model
        if args.pretrained == 'None':
            model = BertForDownstream(tokenizer=tokenizer, target_name=args.target)
        else:
            model = BertForDownstream.from_pretrained_model(tokenizer=tokenizer,
                                                            target_name=args.target,
                                                            pretrained_path=args.pretrained)

        if args.trainedFC:
            # Load the fully connected (FC) layer weights from a pre-trained model
            state_dict = next(
                torch.load(os.path.join(args.pretrained, f), weights_only=True)
                for f in os.listdir(args.pretrained) if f.endswith('.pt')
            )
            model.load_state_dict(state_dict)

    # Task type: Embedding tuning task
    elif args.task == 'embtuning':
        # Load a pretrained BERT + FC model to initialize embedding tuning
        base_model = BertForDownstream.from_pretrained_model(tokenizer=tokenizer,
                                                             target_name=args.target,
                                                             pretrained_path=args.pretrained)

        # Load the saved state dict (weights) from the specified pretrained directory
        state_dict = next(
            torch.load(os.path.join(args.pretrained, f), weights_only=True)
            for f in os.listdir(args.pretrained) if f.endswith('.pt')
        )
        base_model.load_state_dict(state_dict)

        # Create an EmbeddingTunedModel using the pretrained BERT and FC layers
        model = EmbeddingTunedModel(base_model)

    # Task type: prediction
    elif args.task == 'predict':
        # Initialize model for prediction
        if args.embtuningmodel:
            model = EmbeddingTunedModel.from_pretrained_embtune_model(
                    pretrained_path=args.pretrained,
                    tokenizer=tokenizer,
                    target_name=args.target
                    )
        else:
            model = BertForDownstream.from_pretrained_model(
                    pretrained_path=args.pretrained,
                    tokenizer=tokenizer,
                    target_name=args.target
                    )
            state_dict = next(
                    torch.load(os.path.join(args.pretrained, f), weights_only=True)
                    for f in os.listdir(args.pretrained) if f.endswith('.pt')
                    )
            model.load_state_dict(state_dict)

    # Task type: Causal Language Modeling, Generation (GPT2)
    elif args.task in ['causallm', 'generate']:
        # Initialize GPT2 model for task
        if args.pretrained == 'None':
            config = GPT2Config(
                    vocab_size=tokenizer.vocab_size,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    n_embd=768,
                    n_layer=12,
                    n_head=12)
            model = GPTForCausalLM(config=config)
        else:
            model = GPTForCausalLM.from_pretrained(args.pretrained)

    return model
