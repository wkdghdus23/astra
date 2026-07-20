"""
Tokenizer functions.

This module provides functions to tokenize SMILES chemical formulas for use
in both BERT and GPT models. It handles vocabulary creation, tokenizer initialization,
and the tokenization process to prepare the data for the models.

Key Functions:
1. initial_bert_tokenizer_with_vocabulary: Creates a custom vocabulary for SMILES
   and initializes a BERT tokenizer.
2. initial_gpt_tokenizer_with_vocabulary: Creates a custom vocabulary for SMILES
   and initializes a GPT2 tokenizer.
3. TokenGenerator: Splits a SMILES string into individual tokens based on the
   vocabulary file.
4. SMItokenizer: Unified function to encode, pad, and truncate split tokens 
   to fit the input format required by either BERT or GPT models.
"""

import os
import re
import json
from typing import Union, List
from transformers import BertTokenizer, GPT2Tokenizer, BatchEncoding

def initialize_vocabulary(path: str) -> List[str]:
    """
    Initializes a standard SMILES vocabulary and writes it to a file.

    Constructs a vocabulary list containing:
    - Special tokens ([PAD], [CLS], etc.)
    - Common element symbols
    - Aromatic symbols
    - Special chemical syntax symbols

    Args:
        path (str): The file path where the vocabulary will be saved.

    Returns:
        List[str]: The complete list of vocabulary tokens.
    """
    # Special tokens
    special_tokens: List[str] = ['[PAD]', '[CLS]', '[SEP]', '[BOS]', '[EOS]', '[MASK]', '[UNK]']

    # List of element symbols in SMILES
    element_symbols: List[str] = ['H', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Na', 'Mg', 'Al', 'Si', 'P', 'S', 'Cl', 
                                  'K', 'Ca', 'Ga', 'Ge', 'As', 'Se', 'Br', 'Rb', 'Sr', 'In', 'Sn', 'Sb', 'Te', 'I']

    # List of aromatic symbols in SMILES
    aromatic_symbols: List[str] = ['b', 'c', 'n', 'o', 'p', 's']

    # List of special symbols in SMILES
    special_symbols: List[str] = ['@', '@@', '/', '\\', '-', '=', '#', '(', ')', '[', ']', '1', '2', '3', '4', '5', '6', '7', '8', '9', '0', '%', '+', '.']

    # Total list of vocabulary tokens
    vocab_list: List[str] = special_tokens + element_symbols + aromatic_symbols + special_symbols

    # Write each token from vocab_list to the vocabulary file
    with open(path, 'w') as f:
        for token in vocab_list:
            f.write(token + '\n')

    return vocab_list

def initial_bert_tokenizer_with_vocabulary(path: str) -> BertTokenizer:
    """
    Initializes a BERT tokenizer with a custom SMILES vocabulary.

    Args:
        path (str): Path to the vocabulary file.

    Returns:
        BertTokenizer: Configured tokenizer for BERT models.
    """
    
    _ = initialize_vocabulary(path)

    # Initialize the BERT tokenizer
    tokenizer = BertTokenizer(vocab_file=path,
                              clean_up_tokenization_spaces=True,
                              do_lower_case=False,
                              do_basic_tokenize=False)

    return tokenizer

def initial_gpt_tokenizer_with_vocabulary(path: str) -> GPT2Tokenizer:
    """
    Initializes a GPT-2 tokenizer with a custom SMILES vocabulary.

    Creates necessary 'vocab.json' and 'merges.txt' files required by GPT2Tokenizer,
    and adds special tokens ([PAD], [BOS], [EOS], [UNK]).

    Args:
        path (str): Path to the base vocabulary file.

    Returns:
        GPT2Tokenizer: Configured tokenizer for GPT models.
    """

    vocab_list = initialize_vocabulary(path)

    # Prepare dictionary and merge rules for GPT2Tokenizer initialization
    vocab = {token: idx for idx, token in enumerate(vocab_list)}
    merges = [""]  # GPT2 merge rules are not used in this case

    vocab_json_path = "vocab.json"
    merges_path = "merges.txt"

    with open(vocab_json_path, 'w') as f:
        json.dump(vocab, f)

    with open(merges_path, 'w') as f:
        f.write("\n".join(merges))

    # Initialize GPT2TokenizerFast with the custom files
    tokenizer = GPT2Tokenizer(vocab_file=vocab_json_path, 
                              merges_file=merges_path,
                              clean_up_tokenization_spaces=True)

    # Add special tokens if necessary
    tokenizer.add_special_tokens({
        "pad_token": "[PAD]",
        "bos_token": "[BOS]",
        "eos_token": "[EOS]",
        "unk_token": "[UNK]"
        })

    return tokenizer

def TokenGenerator(smiles: str, vocab_file: str) -> List[str]:
    """
    Tokenizes a SMILES string into chemical components based on a custom vocabulary.

    Args:
        smiles (str): SMILES string to tokenize.
        vocab_file (str): Path to the vocabulary file containing chemical tokens.

    Returns:
        List[str]: List of chemical tokens representing the SMILES string.
    """
    # Load vocabulary symbols from file
    with open(vocab_file, 'r') as f:
        sorted_symbols = sorted([line.strip() for line in f.readlines()], key=len, reverse=True)

    # Tokenize the SMILES string using the generated pattern
    token_pattern = '(' + '|'.join(map(re.escape, sorted_symbols)) + '|.)'
    tokens = re.findall(token_pattern, smiles)

    return tokens

def SMItokenizer(smiles: Union[str, List[str]], 
                 vocab_file: str, 
                 tokenizer: Union[BertTokenizer, GPT2Tokenizer], 
                 max_len: int) -> BatchEncoding:
    """
    Tokenizes SMILES strings into model-compatible format with padding and truncation.
    Supports both BERT and GPT tokenizers.

    Args:
        smiles (Union[str, List[str]]): SMILES string(s) to tokenize.
        vocab_file (str): Path to vocabulary file containing chemical tokens.
        tokenizer (Union[BertTokenizer, GPT2Tokenizer]): Initialized tokenizer.
        max_len (int): Maximum sequence length.

    Returns:
        BatchEncoding: Encoded input.
    """
    # Ensure smiles is a list
    smiles_list = smiles if isinstance(smiles, list) else [smiles]

    # Initialize lists to store tokenized and encoded information
    all_input_ids, all_attention_mask, all_token_type_ids = [], [], []

    is_bert = isinstance(tokenizer, BertTokenizer)

    # Tokenize each SMILES string
    for smi in smiles_list:
        raw_tokens = TokenGenerator(smi, vocab_file)
        
        if is_bert:
            # BERT handles special tokens via encode_plus(add_special_tokens=True) usually,
            # but here we pass split tokens.
            # BertTokenizer.encode_plus with is_split_into_words=True handles CLS/SEP automatically if add_special_tokens=True.
            tokens = raw_tokens
        else:
            # GPT needs manual BOS/EOS usually if not handled by tokenizer config.
            # In previous code, it was manual.
            tokens = ['[BOS]'] + raw_tokens + ['[EOS]']

        # Encode the tokens using the tokenizer
        output = tokenizer.encode_plus(
                tokens,
                is_split_into_words=True if is_bert else False,
                add_special_tokens=True if is_bert else False, # GPT added manually above
                return_token_type_ids=True if is_bert else False,
                return_attention_mask=True,
                padding='max_length',
                max_length=max_len, 
                truncation=True 
                )

        # Append the encoded components to their respective lists
        all_input_ids.append(output['input_ids'])
        all_attention_mask.append(output['attention_mask'])
        if is_bert:
            all_token_type_ids.append(output['token_type_ids'])

    # Create and return BatchEncoding
    data = {
        'input_ids': all_input_ids,
        'attention_mask': all_attention_mask,
    }
    if is_bert:
        data['token_type_ids'] = all_token_type_ids
        
    return BatchEncoding(data)
