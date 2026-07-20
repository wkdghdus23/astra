"""
SMILES generation and validation modules.

This module provides functions for generating SMILES strings using pre-trained
Causal Language Models (like GPT-2) and validating the generated molecules
using RDKit.

Key Functions:
1. generate: Generates SMILES strings using a causal language model.
2. sort_generated_smiles: Validates, sorts, and filters generated SMILES
   based on chemical validity, uniqueness, and novelty.
"""

import torch
from rdkit import Chem
from rdkit.Chem import AllChem
from typing import List, Tuple, Set
from transformers import GPT2Tokenizer
from astra.model import GPTForCausalLM

def generate(model: GPTForCausalLM,
             tokenizer: GPT2Tokenizer,
             generation_size: int,
             batch_size: int,
             max_length_of_smiles: int = 60,
             temperature: float = 1.0,
             top_k: int = 50,
             top_p: float = 1.0,
             device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")) -> List[str]:
    """
    Generates SMILES strings using a pre-trained Causal Language Model.

    Args:
        model (GPTForCausalLM): Pre-trained GPT-based model for generation.
        tokenizer (GPT2Tokenizer): Tokenizer instance suitable for the model.
        generation_size (int): Total number of SMILES strings to generate.
        batch_size (int): Number of sequences to generate in parallel.
        max_length_of_smiles (int): Maximum length of generated sequences. Default: 60
        temperature (float): Sampling temperature (higher = more random). Default: 1.0
        top_k (int): Top-K sampling parameter. Default: 50
        top_p (float): Top-p (nucleus) sampling parameter. Default: 1.0
        device (torch.device): Device to run generation on. Default: CUDA if available.

    Returns:
        List[str]: A list of generated SMILES strings (raw output from model).

    Note:
        - Uses batch processing for efficiency.
        - Generates tokens until end-of-sequence or max length.
    """
    
    model = model.to(device)
    model.eval()

    # Prepare starting tokens (BOS) for the generation batch
    bos_token_id = tokenizer.bos_token_id
    query_tensors = torch.tensor([[bos_token_id] for _ in range(generation_size)])
    
    # Split the query tensors into manageable chunks (batches)
    chunks = torch.split(query_tensors, batch_size)
    
    generated_smiles = []
    
    # Process each batch
    for chunk in chunks:
        chunk = chunk.to(device)

        with torch.no_grad():
            # Generate sequences using the model
            outputs = model.generate(
                            input_ids=chunk,
                            max_length=max_length_of_smiles,
                            do_sample=True,
                            temperature=temperature,  # Use passed temperature argument
                            top_k=top_k,
                            top_p=top_p,
                            pad_token_id=tokenizer.pad_token_id,
                            eos_token_id=tokenizer.eos_token_id)

        # Decode generated token IDs back to SMILES strings
        generated_smiles += tokenizer.batch_decode(outputs, skip_special_tokens=True)
    
    return generated_smiles

def sort_generated_smiles(generated_smiles: List[str], 
                          trained_smiles_set: Set[str]) -> Tuple[List[str], List[str], List[str]]:
    """
    Validates and sorts generated SMILES strings.

    Args:
        generated_smiles (List[str]): List of raw SMILES strings from the generator.
        trained_smiles_set (Set[str]): Set of SMILES strings used in training (to check novelty).

    Returns:
        Tuple[List[str], List[str], List[str]]:
            - valid_smiles: All chemically valid canonical SMILES.
            - unique_smiles: Unique valid SMILES (deduplicated).
            - novel_smiles: Unique valid SMILES that were not in the training set.

    Note:
        - Uses RDKit for chemical validation (MolFromSmiles, EmbedMolecule).
        - Converts to canonical SMILES for consistent comparison.
    """
    valid_smiles = []

    for smi in generated_smiles:
        try:
            # Attempt to parse SMILES string
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue

            if mol.GetNumAtoms() == 0:
                continue
            
            # Fragment Check
            fragments = Chem.GetMolFrags(mol)
            if len(fragments) > 1:
                continue
            
            # Charge Check
            is_charge_valid = True
            for atom in mol.GetAtoms():
                if atom.GetFormalCharge() != 0: 
                    is_charge_valid = False
                    break

            if not is_charge_valid:
                continue

            # Remove Isotope information for normalization
            for atom in mol.GetAtoms():
                atom.SetIsotope(0)

            # Add hydrogens for 3D embedding check (stricter validity check)
            mol_h = Chem.AddHs(mol)
            
            # Try to generate 3D coordinates; if successful, molecule is likely valid and stable
            if not AllChem.MMFFHasAllMoleculeParams(mol_h):
                continue

            # 7. Convert to canonical SMILES for standardization
            clean_smi = Chem.MolToSmiles(mol, canonical=True)
            valid_smiles.append(clean_smi)

        except Exception:
            # Skip invalid molecules or those that fail conversion/embedding
            continue
    
    # Identify unique SMILES from the valid set
    unique_smiles = list(set(valid_smiles))
    
    # Identify novel SMILES (not present in the training data)
    novel_smiles = [s for s in unique_smiles if s not in trained_smiles_set]

    return valid_smiles, unique_smiles, novel_smiles
