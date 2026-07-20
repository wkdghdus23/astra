"""
SMILES collection module for reinforcement learning or data augmentation.

This module provides functionality to collect a set of valid, unique, and novel SMILES strings
by iteratively generating them using a trained GPT model and filtering them based on
chemical properties and structural rewards.

Key Functions:
1. collect_SMILES: Generates and filters SMILES strings to build a high-quality dataset.
"""

import pandas as pd
from typing import List, Set
from astra.model import GPTForCausalLM, Property_Rewards, SMILES_Rewards
from astra.tasks import generate, sort_generated_smiles
from astra.utils import load_pretrained_gen_model, load_pretrained_reg_model

def collect_SMILES(pretrained_gpt_model_path: str,
                   trained_smiles_set: Set[str],
                   generation_size_per_loop: int,
                   batch_size: int,
                   fo_model_path: str,
                   eb_model_path: str,
                   target_lumo_val: float,
                   target_eb_val: float,
                   target_lumo_val_add: float,
                   target_eb_val_add: float,
                   target_num_atoms: int,
                   target_sascore: float,
                   target_collection_size: int,
                   tol_property_reward: float,
                   tol_SMILES_reward: float,
                   temperature: float,
                   top_k: int,
                   top_p: float,
                   max_loops: int,
                   num_workers: int) -> List[str]:
    """
    Collects a set of high-quality SMILES strings through iterative generation and filtering.

    This function generates SMILES strings using a GPT model, validates them, and calculates
    rewards based on chemical properties (HOMO, LUMO, Eb) and structural constraints (atoms, SA score).
    Only molecules that meet the specified reward tolerances are collected.

    Args:
        pretrained_gpt_model_path (str): Path to the pre-trained GPT model for generation.
        trained_smiles_set (Set[str]): Set of SMILES used in training (to ensure novelty).
        generation_size_per_loop (int): Number of molecules to generate per iteration.
        batch_size (int): Number of sequences to generate in parallel..
        fo_model_path (str): Path to the Frontier Orbital (HOMO/LUMO) regression model.
        eb_model_path (str): Path to the Binding Energy (Eb) regression model.
        target_lumo_val (float): Target LUMO value for reward calculation.
        target_eb_val (float): Target Binding Energy value for reward calculation.
        target_lumo_val_add (float): Additional target LUMO value for reward calculation.
        target_eb_val_add (float): Additional target Binding Energy value for reward calculation.
        target_num_atoms (int): Target number of atoms for structural reward.
        target_sascore (float): Target Synthetic Accessibility score for structural reward.
        target_collection_size (int): Goal number of unique, valid molecules to collect.
        tol_property_reward (float): Minimum property reward threshold for collection.
        tol_SMILES_reward (float): Minimum structural reward threshold for collection.
        temperature (float): Sampling temperature for generation. Default: 1.0
        top_k (int): Top-K sampling parameter. Default: 50
        top_p (float): Top-p sampling parameter. Default: 1.0
        max_loops (int): Maximum number of generation iterations. Default: 30
        num_workers (int): Number of workers for data loading/processing. Default: 0

    Returns:
        List[str]: A list of collected unique, valid, and high-quality SMILES strings.
    """

    # Load pre-trained regression models for property prediction
    fo_model, fo_tokenizer = load_pretrained_reg_model(fo_model_path, ['LUMO'])
    eb_model, eb_tokenizer = load_pretrained_reg_model(eb_model_path, ['Eb'])

    # Initialize Property Rewards (chemistry-based)
    chemistry_reward_model = Property_Rewards(fo_model_path=fo_model_path,
                                              eb_model_path=eb_model_path,
                                              target_lumo_val=target_lumo_val,
                                              target_eb_val=target_eb_val,
                                              target_lumo_val_add=target_lumo_val_add,
                                              target_eb_val_add=target_eb_val_add,
                                              batch_size=batch_size,
                                              num_workers=num_workers)

    # Initialize SMILES Rewards (structure-based: stability, creativity, diversity)
    smiles_reward_model = SMILES_Rewards(target_num_atoms = target_num_atoms,
                                         target_sascore = target_sascore)

    # Load pre-trained generative model (GPT)
    gpt_model, gpt_tokenizer = load_pretrained_gen_model(pretrained_gpt_model_path)

    final_set = set()

    loops = 0

    while len(final_set) < target_collection_size:
        loops += 1

        print(f"---------------------- Generation Loop {loops} ----------------------")
        print(f"Generating SMILES ...")

        generated_smiles = generate(model=gpt_model, 
                                    tokenizer=gpt_tokenizer, 
                                    batch_size=batch_size,
                                    generation_size=generation_size_per_loop,
                                    temperature=temperature,
                                    top_k=top_k,
                                    top_p=top_p)
        print(f"Total generated SMILES: {len(generated_smiles)}")
        
        # Validate and sort generated SMILES
        valid_smiles, unique_smiles, novel_smiles = sort_generated_smiles(generated_smiles=generated_smiles, trained_smiles_set=trained_smiles_set)
        val_ratio = len(valid_smiles)/len(generated_smiles) if len(generated_smiles) > 0 else 0.0
        uni_ratio = len(unique_smiles)/len(valid_smiles) if len(valid_smiles) > 0 else 0.0
        nov_ratio = len(novel_smiles)/len(unique_smiles) if len(unique_smiles) > 0 else 0.0
        print(f"Validity: {val_ratio:.3f} / Uniqueness: {uni_ratio:.3f} / Novelty: {nov_ratio:.3f}")

        # Calculate Property Rewards (HOMO, LUMO, Eb)
        total_property_reward = chemistry_reward_model(valid_smiles)

        # Calculate SMILES Rewards (Validity, Novelty, Atoms, SA Score, Diversity)
        num_atoms_rewards, creative_rewards, stability_rewards, diversity_rewards = smiles_reward_model(valid_smiles=valid_smiles,
                                                                                                        novel_smiles=novel_smiles)
        
        # Combine structural rewards with weighted importance
        total_SMILES_rewards = num_atoms_rewards * (creative_rewards * stability_rewards * diversity_rewards)
        
        df = pd.DataFrame({'input': valid_smiles,
                           'property_rewards': total_property_reward,
                           'SMILES_rewards': total_SMILES_rewards})

        # Filter molecules based on reward thresholds
        sorted_df = df[(df['property_rewards'] >= tol_property_reward) & (df['SMILES_rewards'] >= tol_SMILES_reward)]

        # Add qualified molecules to the final set
        for i in sorted_df['input'].tolist():
            final_set.add(i)

        print(f"Collected Data size: {len(final_set)} / {target_collection_size}")

        if loops == max_loops:
            print(f"Maximum Loop {max_loops} is reached")
            break

    return list(final_set)
