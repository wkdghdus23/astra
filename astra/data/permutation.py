"""
SMILES permutation utilities for ASTRA package.

This module provides functions for generating multiple permutations of SMILES strings
using RDKit for molecular structure augmentation.

Key Functions:
1. permute_smiles: Generate multiple permutations of a single SMILES string
2. permuted_df: Generate augmented SMILES data from DataFrame
3. multiprocess_permutation: Parallel SMILES permutation using multi-processing
"""

import random
import numpy as np
import pandas as pd
from rdkit import Chem
from typing import List, Optional
from tqdm.auto import tqdm
from functools import partial
from multiprocessing import Pool
from rdkit.Chem import CanonSmiles

def permute_smiles(smiles: str, 
                   num_generation: int) -> List[str]:
    """
    Generate multiple permuted SMILES strings by randomizing the atom order.

    Args:
        smiles (str): Input SMILES string to be permuted.
        num_generation (int): Number of permutations to generate.

    Returns:
        List[str]: A list of unique permuted SMILES strings including the canonical SMILES.
            Each string represents a different atom ordering of the same molecule.

    Example:
        >>> permute_smiles("CCO", 3)
        ['CCO', 'COC', 'OCC']

    Note:
        - Uses RDKit for molecular structure manipulation
        - Generates unique permutations only
        - Includes canonical SMILES in the output
    """
    # Convert the input SMILES to a canonical SMILES format.
    smi = CanonSmiles(smiles)
    mol = Chem.MolFromSmiles(smi)
    
    # Initialize the set with the canonical SMILES.
    augmented_smiles = set()

    for _ in range(num_generation):
        if mol is not None:
            randomized_mol = Chem.Mol(mol)
            try:
                Chem.SanitizeMol(randomized_mol)
                Chem.Kekulize(randomized_mol, clearAromaticFlags=True)

                # Randomize the atom order.
                randomized_atoms = list(randomized_mol.GetAtoms())
                random.shuffle(randomized_atoms)

                # Get the new atom order based on the shuffled atoms.
                atom_order = [atom.GetIdx() for atom in randomized_atoms]
                randomized_mol = Chem.RenumberAtoms(randomized_mol, atom_order)

                # Convert the randomized molecule to a SMILES string.
                gen_smi = Chem.MolToSmiles(randomized_mol, canonical=False)

                # Append the generated SMILES if it is unique.
                if not gen_smi == smi:
                    augmented_smiles.add(gen_smi)
                else:
                    continue

            except Exception as e:
                print(f"Error during molecule sanitization or kekulization: {e}")
                continue

    return [smi] + list(augmented_smiles)

def permuted_df(df: pd.DataFrame, 
                num_permutation: int, 
                target_name: Optional[List[str]]) -> pd.DataFrame:
    """
    Generate augmented SMILES data by permuting molecules and duplicating target values.

    Args:
        df (pd.DataFrame): Input DataFrame containing:
            - 'input': SMILES strings to be permuted
            - target columns specified in target_name
        num_permutation (int): Number of permutations to generate per molecule.
        target_name (Optional[List[str]]): List of target column names to duplicate.
            If None, only SMILES permutations will be generated.

    Returns:
        pd.DataFrame: A new DataFrame containing:
            - 'input': Augmented SMILES strings
            - target columns: Duplicated target values

    Example:
        >>> df = pd.DataFrame({
        ...     'input': ['CCO'],
        ...     'HOMO': [-0.5],
        ...     'LUMO': [-1.0]
        ... })
        >>> permuted_df(df, 2, ['HOMO', 'LUMO'])
        input   HOMO   LUMO
        0    CCO   -0.5   -1.0
        1    COC   -0.5   -1.0
    """
    if num_permutation > 1:
        inputs = df['input'].tolist()

        smiles_list, target_list = [], []

        # Loop through each row in the input DataFrame.
        for i in tqdm(range(len(df)), desc="Generating permuted SMILES"):
            # Generate augmented SMILES for the current molecule.
            gen_smi = permute_smiles(inputs[i], num_generation=5*num_permutation)[:num_permutation]

             # Append the generated data to the respective lists.
            smiles_list += gen_smi
            
            # Duplicate target values for each generated SMILES if target columns exist.
            if target_name is not None:
                for _ in range(len(gen_smi)):
                    target_list.append(df.iloc[i][target_name].values)

        # Create a new DataFrame from the augmented data.
        new_df = pd.DataFrame()
        new_df['input'] = smiles_list

        # If target values are present, add them to the new DataFrame.
        if not len(target_list) == 0:
            target_array = np.array(target_list, dtype=float)
            for i, t in enumerate(target_name):
                # Convert target list to a NumPy array and assign to the corresponding column.
                new_df[t] = target_array[:, i]

        # Shuffle the new DataFrame to ensure randomness.
        new_df = new_df.sample(frac=1).reset_index(drop=True)
        return new_df

    else:
        return df

def multiprocess_permutation(df: pd.DataFrame, 
                             num_permutation: int, 
                             target_name: Optional[List[str]], num_workers: int) -> pd.DataFrame:
    """
    Perform parallel SMILES permutation using multi-processing.

    Args:
        df (pd.DataFrame): Input DataFrame containing:
            - 'input': SMILES strings to be permuted
            - target columns specified in target_name
        num_permutation (int): Number of permutations to generate per molecule.
        target_name (Optional[List[str]]): List of target column names to duplicate.
            If None, only SMILES permutations will be generated.
        num_workers (int): Number of CPU cores to use for parallel processing.

    Returns:
        pd.DataFrame: A new DataFrame containing:
            - 'input': Augmented SMILES strings
            - target columns: Duplicated target values

    Example:
        >>> df = pd.DataFrame({
        ...     'input': ['CCO'],
        ...     'HOMO': [-0.5],
        ...     'LUMO': [-1.0]
        ... })
        >>> multiprocess_permutation(df, 2, ['HOMO', 'LUMO'], 4)
        input   HOMO   LUMO
        0    CCO   -0.5   -1.0
        1    COC   -0.5   -1.0

    Note:
        - Uses multiprocessing.Pool for parallel processing
        - Automatically splits DataFrame into chunks
        - Preserves target values during augmentation
        - Progress tracking with tqdm
    """
    # Split DataFrame into chunks based on the number of workers
    chunk_size = len(df) // num_workers
    chunks = [df[i * chunk_size:(i + 1) * chunk_size] for i in range(num_workers - 1)]
    chunks.append(df[(num_workers - 1) * chunk_size:])

    # Bind num_permutation and target_name to the permuted_df function
    partial_func = partial(permuted_df, num_permutation=num_permutation, target_name=target_name)

    # Parallel processing with a progress bar
    with Pool(num_workers) as pool:
        chunk_results = list(tqdm(pool.imap(partial_func, chunks), total=len(chunks), desc="Multi-processing for SMILES permutations"))

    # Merge all processed chunks into a single DataFrame
    final_df = pd.concat(chunk_results, ignore_index=True)
    if target_name is not None:
        for target in target_name:
            final_df[target] = pd.to_numeric(final_df[target])

    return final_df
