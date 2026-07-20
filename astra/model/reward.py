"""
Reward calculation modules for reinforcement learning (RL) in molecular generation.

This module provides classes to compute various rewards for generated molecules,
including property-based rewards (HOMO/LUMO, binding energy) and structural rewards
(stability, creativity, diversity).

Key Classes:
1. Property_Rewards: Computes rewards based on predicted chemical properties.
2. SMILES_Rewards: Computes rewards based on structural validity, uniqueness, and diversity.
"""

import torch
import numpy as np
import pandas as pd
import torch.nn as nn
from typing import List, Tuple, Optional
from tqdm.auto import tqdm
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Contrib.SA_Score import sascorer
from transformers import BertTokenizer
from astra.model import GPTForCausalLM, EmbeddingTunedModel
from astra.utils import load_pretrained_reg_model

RDLogger.DisableLog('rdApp.*')

class Property_Rewards(nn.Module):
    """
    Computes Molecular Property Rewards using pre-trained regression models.

    Args:
        fo_model_path (str): Path to the Frontier Orbital (HOMO/LUMO) regression model.
        eb_model_path (str): Path to the Binding Energy (Eb) regression model.
        target_lumo_val (float): Target LUMO value.
        target_eb_val (float): Target Binding Energy value.
        target_lumo_val_add (float): Additional target LUMO value.
        target_eb_val_add (float): Additional target Binding Energy value.
        width_lumo (float): Gaussian width for LUMO reward. Default: 0.1
        width_eb (float): Gaussian width for Eb reward. Default: 0.1
        fo_target_name (List[str]): Target names for FO model. Default: ['HOMO', 'LUMO']
        eb_target_name (List[str]): Target names for Eb model. Default: ['Eb']
        max_len (int): Maximum sequence length for tokenization. Default: 256
        batch_size (int): Batch size for prediction. Default: 256
        num_workers (int): Number of workers for data loading. Default: 0
        device (torch.device): Device to run models on. Default: CUDA if available.

    Note:
        - Uses Gaussian functions to compute rewards based on the difference between
          predicted and target values.
        - Loads pre-trained BERT-based regression models for property prediction.
    """
    def __init__(self,
                 fo_model_path: str,
                 eb_model_path: str,
                 target_lumo_val: float, 
                 target_eb_val: float,
                 target_lumo_val_add: float,
                 target_eb_val_add: float,
                 width_lumo: float = 0.05, 
                 width_eb: float = 0.05,
                 fo_target_name: List[str] = ['LUMO'],
                 eb_target_name: List[str] = ['Eb'],
                 max_len: int = 256,
                 batch_size: int = 256,
                 num_workers: int = 0,
                 device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")):
        
        super().__init__()
        self.fo_model_path = fo_model_path
        self.eb_model_path = eb_model_path
        self.fo_target_name = fo_target_name
        self.eb_target_name = eb_target_name
        
        self.fo_model, self.fo_tokenizer = load_pretrained_reg_model(self.fo_model_path, self.fo_target_name)
        self.eb_model, self.eb_tokenizer = load_pretrained_reg_model(self.eb_model_path, self.eb_target_name)
        
        self.fo_model.to(device)
        self.eb_model.to(device)

        self.target_lumo_val = target_lumo_val
        self.target_eb_val = target_eb_val
        self.target_lumo_val_add = target_lumo_val_add if target_lumo_val_add is not None else self.target_lumo_val
        self.target_eb_val_add = target_eb_val_add if target_eb_val_add is not None else self.target_eb_val

        self.width_lumo = width_lumo
        self.width_eb = width_eb

        self.max_len = max_len
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.device = device
    
    def compute_gaussian_reward(self,
                                prediction: torch.Tensor,
                                target: float,
                                additional_target: float,
                                width: float) -> torch.Tensor:
        """
        Computes a plateau (flat-top) Gaussian reward based on the difference
        between prediction and a target range.

        If additional_target is provided, the reward is 1.0 for predictions
        falling between target and additional_target. Predictions outside this
        range receive a Gaussian penalty based on the distance to the nearest
        target bound. If additional_target is None, it behaves exactly like a
        standard Gaussian reward.

        Args:
            prediction (torch.tensor): Predicted property values.
            target (float): Primary target property value.
            additional_target (float): Secondary target property value to define the plateau range.
            width (float): Width of the Gaussian decay (controls tolerance outside the plateau).

        Returns:
            torch.Tensor: Calculated reward values between 0 and 1.
        """
        if additional_target is None:
            additional_target = target

        # Create tensors on the same device (CPU/GPU) as the prediction tensor
        target1_tensor = torch.tensor(target, device=prediction.device)
        target2_tensor = torch.tensor(additional_target, device=prediction.device)
        width_tensor = torch.tensor(width, device=prediction.device)

        t_min = torch.min(target1_tensor, target2_tensor)
        t_max = torch.max(target1_tensor, target2_tensor)

        # Add epsilon to prevent division by zero
        width_sq = torch.pow(width_tensor, 2) + 1e-8

        # Initialize all rewards to 1.0 (representing the plateau region)
        rewards = torch.ones_like(prediction)

        # 1. Apply penalty when predictions are below the lower bound of the plateau
        mask_low = prediction < t_min
        error_sq_low = torch.pow(prediction[mask_low] - t_min, 2)
        rewards[mask_low] = torch.exp(-error_sq_low / width_sq)

        # 2. Apply penalty when predictions are above the upper bound of the plateau
        mask_high = prediction > t_max
        error_sq_high = torch.pow(prediction[mask_high] - t_max, 2)
        rewards[mask_high] = torch.exp(-error_sq_high / width_sq)

        return rewards
    
    def forward(self, 
                smiles_list: List[str], 
                attention_mask: Optional[torch.Tensor] = None, 
                **kwargs) -> np.ndarray:
        """
        Calculates the combined property reward for a list of SMILES strings.

        Args:
            smiles_list (List[str]): List of SMILES strings to evaluate.
            attention_mask (torch.Tensor, optional): Attention mask. Default: None.
            **kwargs: Additional arguments.

        Returns:
            np.ndarray: Array of combined rewards (product of LUMO and Eb rewards).
        """ 

        input_df = pd.DataFrame({'input': smiles_list})
        
        from astra.tasks import predict
        # Predict HOMO/LUMO properties using the pre-trained Frontier Orbital model
        fo_preds = predict(model=self.fo_model, 
                           input_df=input_df,
                           vocab_file=f"{self.fo_model_path}/../../vocab.txt",
                           tokenizer=self.fo_tokenizer,
                           max_len=self.max_len,
                           batch_size=self.batch_size,
                           target_name=self.fo_target_name,
                           num_workers=self.num_workers,
                           device=self.device)
        # Predict Binding Energy (Eb) using the pre-trained Eb model
        eb_preds = predict(model=self.eb_model, 
                           input_df=input_df,
                           vocab_file=f"{self.eb_model_path}/../../vocab.txt",
                           tokenizer=self.eb_tokenizer,
                           max_len=self.max_len,
                           batch_size=self.batch_size,
                           target_name=self.eb_target_name,
                           num_workers=self.num_workers,
                           device=self.device)
        
        # Extract predictions for specific targets from the result dictionaries
        lumo_preds = fo_preds['LUMO'].cpu()
        eb_preds = eb_preds['Eb'].cpu()
            
        # Compute Gaussian rewards for each property
        # Reward is higher when prediction is closer to the target value
        lumo_rewards = self.compute_gaussian_reward(
                prediction=lumo_preds,
                target=self.target_lumo_val,
                additional_target=self.target_lumo_val_add,
                width=self.width_lumo
                )

        eb_rewards = self.compute_gaussian_reward(
                prediction=eb_preds, 
                target=self.target_eb_val, 
                additional_target=self.target_eb_val_add,
                width=self.width_eb
                )
        
        # Combine rewards by multiplication (both objectives must be met)
        final_rewards = lumo_rewards * eb_rewards
        
        return final_rewards.numpy()

class SMILES_Rewards(nn.Module):
    """
    Computes Structural Rewards based on validity, stability, and diversity of SMILES.

    Args:
        target_num_atoms (int): Target number of atoms in the molecule. Default: 16
        target_sascore (float): Target Synthetic Accessibility (SA) score. Default: 3.0
        width_num_atoms (float): Gaussian width for number of atoms reward. Default: 2.0
        width_sascore (float): Gaussian width for SA score reward. Default: 0.5
        radius (int): Radius for Morgan fingerprint generation. Default: 2
        nBits (int): Number of bits for Morgan fingerprint. Default: 2048

    Note:
        - Evaluates three main components:
          1. Creativity: Validity, uniqueness, and atom count compliance.
          2. Stability: Synthetic Accessibility (SA) score.
          3. Diversity: Tanimoto similarity to other molecules in the batch.
    """
    def __init__(self,
                 target_num_atoms: int = 16,
                 target_sascore: float = 3.0,
                 width_num_atoms: float = 2.0,
                 width_sascore: float = 0.5,
                 radius: int = 2,
                 nBits: int = 2048):
        
        super().__init__()
        self.target_num_atoms = target_num_atoms
        self.target_sascore = target_sascore
        self.width_num_atoms = width_num_atoms
        self.width_sascore = width_sascore
        self.radius = radius
        self.nBits = nBits

    def compute_step_reward(self, 
                            properties: List[float], 
                            target: float, 
                            width: float) -> torch.Tensor:
        """
        Computes a step-like Gaussian reward.
        
        If property > target, returns 1.0.
        Otherwise, returns a Gaussian decay based on the difference.

        Args:
            properties (List[float]): List of property values.
            target (float): Target value (lower bound for full reward).
            width (float): Width of the Gaussian function.

        Returns:
            torch.Tensor: Calculated reward values.
        """
        
        props_tensor = torch.tensor(properties, dtype=torch.float32)
        target_tensor = torch.tensor(target, dtype=torch.float32)
        width_tensor = torch.tensor(width, dtype=torch.float32)
        
        width_sq = torch.pow(width_tensor, 2) + 1e-8

        # Create a mask for values that exceed the target (which should be penalized)
        mask = props_tensor > target_tensor
        
        # Initialize rewards as 1.0 (perfect score)
        rewards = torch.ones_like(props_tensor)
        
        # Apply Gaussian penalty only to values exceeding the target
        error_sq = torch.pow(props_tensor[mask] - target_tensor, 2)
        rewards[mask] = torch.exp(-error_sq / width_sq)

        return rewards

    def check_allowed_elements(self, mol: Chem.Mol, allowed_symbols={'C', 'H', 'O', 'N', 'F', 'S', 'P'}) -> bool:
        """
        Checks if the molecule contains only allowed atomic symbols.

        Args:
            mol (rdkit.Chem.Mol): RDKit molecule object.
            allowed_symbols (Set[str]): Set of allowed atomic symbols.

        Returns:
            bool: True if all atoms are in the allowed set, False otherwise.
        """
        for atom in mol.GetAtoms():
            if atom.GetSymbol() not in allowed_symbols:
                return False
        return True

    def forward(self, 
                valid_smiles: List[str], 
                novel_smiles: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Calculates creativity, stability, and diversity rewards for the generated SMILES.

        Args:
            valid_smiles (List[str]): List of valid SMILES strings.
            novel_smiles (List[str]): List of SMILES strings that are novel (not in training data).

        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                - Number of atoms rewards
                - Creativity rewards (validity, uniqueness, size)
                - Stability rewards (SA score)
                - Diversity rewards (1 - average Tanimoto similarity)
        """

        # Initialize sets to track uniqueness within the batch
        seen_in_batch, novel_set = set(), set(novel_smiles)
        
        # Lists to store computed properties
        number_of_atoms, total_sascores, fps = [], [], []
        creative_rewards = []
    
        # Iterate over each generated SMILES string
        for i, smi in enumerate(tqdm(valid_smiles, desc="Calculating Creativity rewards")):
            c_score = 0.0
            
            try:
                # Convert SMILES to RDKit Mol object
                mol = Chem.MolFromSmiles(smi)
                mol_h = Chem.AddHs(mol)

                # Check for uniqueness within the current batch
                if smi not in seen_in_batch:
                    c_score += 1.0
                    seen_in_batch.add(smi)

                    # Check for novelty (not in training set) and size constraints
                    if smi in novel_set:
                        # Add reward for novel molecules
                        c_score += 1.0
                    else:
                        c_score += 0.7

                # Check for allowed atomic elements
                if self.check_allowed_elements(mol_h):
                    c_score += 1.0
                
                # Compute Morgan fingerprint for diversity calculation
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=self.radius, nBits=self.nBits)

                # Store properties for batch-level reward calculation
                number_of_atoms.append(float(mol_h.GetNumAtoms()))
                total_sascores.append(sascorer.calculateScore(mol))
                fps.append(fp)

            except:
                # Handle invalid molecules (though input should be valid_smiles)
                number_of_atoms.append(100.0)
                total_sascores.append(10.0)
                fps.append(None)

            # Normalize creativity score (max possible is 3.0)
            creative_rewards.append(c_score / 3.0)

        # Compute rewards based on number of atoms (soft constraint)
        num_atoms_rewards = self.compute_step_reward(properties=number_of_atoms,
                                                     target=self.target_num_atoms,
                                                     width=self.width_num_atoms)
        
        print("Calculating Stability rewards")

        # Compute stability rewards using SA Score
        stability_rewards = self.compute_step_reward(properties=total_sascores,
                                                     target=self.target_sascore,
                                                     width=self.width_sascore)
    
        diversity_rewards = [0.0] * len(valid_smiles)

        # distinct valid fingerprints
        valid_fps_indices = [(i, fp) for i, fp in enumerate(fps) if fp is not None]

        if len(valid_fps_indices) > 1:
            just_fps = [x[1] for x in valid_fps_indices]
            
            # Compute Tanimoto similarity to measure diversity
            for i, fp in tqdm(valid_fps_indices, desc="Calculating Diversity rewards"):
                sims = DataStructs.BulkTanimotoSimilarity(fp, just_fps)
                # Calculate average similarity to other molecules in the batch
                # (excluding self-similarity which is always 1.0)
                sum_sims = sum(sims) - 1.0
                avg_sim = sum_sims / (len(just_fps) - 1)
        
                # Reward is 1 - average similarity (higher diversity = higher reward)
                diversity_rewards[i] = 1.0 - avg_sim
        else:
            # If only 0 or 1 valid molecule, diversity is maximal
            for i, _ in valid_fps_indices:
                diversity_rewards[i] = 1.0
            
        return (num_atoms_rewards.numpy(), 
                np.array(creative_rewards), 
                stability_rewards.numpy(), 
                np.array(diversity_rewards))
