import os
import torch
import pandas as pd
from typing import List
from astra.model import SMILES_Rewards

def compute_gaussian_reward(prediction: torch.Tensor,
                            target: float,
                            additional_target: float,
                            width: float = 0.05) -> torch.Tensor:
    """
    Calculates a reward based on a Gaussian distribution. Returns a maximum reward (1.0)
    if the predicted property falls within the target range (target to additional_target).
    If the prediction falls outside this range, the reward decays according to the Gaussian width.
    This is particularly useful for setting a plateau (flat region) based on the statistical 
    property ranges of existing commercial additives (like FEC or VEC).

    Args:
        prediction (torch.Tensor): Tensor containing predicted property values (e.g., LUMO, Eb).
        target (float): One boundary of the target range.
        additional_target (float): The other boundary of the target range (acts as a single target if None).
        width (float): The Gaussian width controlling how fast the reward decays outside the target range.

    Returns:
        torch.Tensor: A tensor of reward values ranging from 0.0 to 1.0.
    """
    if additional_target is None:
        additional_target = target

    # Allocate target tensors to the same device (CPU/GPU) as the prediction tensor to prevent runtime errors
    target1_tensor = torch.tensor(target, device=prediction.device)
    target2_tensor = torch.tensor(additional_target, device=prediction.device)
    width_tensor = torch.tensor(width, device=prediction.device)

    # Set the minimum and maximum boundaries of the target plateau
    t_min = torch.min(target1_tensor, target2_tensor)
    t_max = torch.max(target1_tensor, target2_tensor)

    # Add a very small epsilon (1e-8) to prevent division by zero
    width_sq = torch.pow(width_tensor, 2) + 1e-8

    # Initialize all rewards to 1.0 (representing the plateau region)
    rewards = torch.ones_like(prediction)

    # 1. Apply Gaussian penalty when predictions are below the minimum bound (t_min)
    mask_low = prediction < t_min
    error_sq_low = torch.pow(prediction[mask_low] - t_min, 2)
    rewards[mask_low] = torch.exp(-error_sq_low / width_sq)

    # 2. Apply Gaussian penalty when predictions are above the maximum bound (t_max)
    mask_high = prediction > t_max
    error_sq_high = torch.pow(prediction[mask_high] - t_max, 2)
    rewards[mask_high] = torch.exp(-error_sq_high / width_sq)

    return rewards

def evaluate_reward(valid_smiles: List[str], 
                    novel_smiles: List[str], 
                    predicted_lumo: torch.Tensor, 
                    predicted_eb: torch.Tensor, 
                    target_lumo_val: float, 
                    target_eb_val: float, 
                    target_lumo_val_add: float, 
                    target_eb_val_add: float, 
                    target_num_atoms: int, 
                    target_sascore: float) -> pd.DataFrame:
    """
    Loads the generated molecular (SMILES) data and predicted properties (LUMO, Eb),
    calculates both structural and physicochemical rewards, and returns them as a combined table.

    Args:
        valid_smiles, novel_smiles: Validated and novel SMILES lists.
        predicted_lumo, predicted_eb: Predicted LUMO and Eb values.
        target_lumo_val, target_lumo_val_add: Target range for LUMO (min, max).
        target_eb_val, target_eb_val_add: Target range for Eb (min, max).
        width: Width parameter for the Gaussian reward function.
        target_num_atoms, target_sascore: Target number of atoms and SA score for structural rewards.

    Returns:
        pd.DataFrame: A dataframe containing detailed reward scores and the final total score (R_Total) for each molecule.
    """
    # 1. Calculate structure-based rewards (Size, Creativity, Stability, Diversity, etc.)
    smiles_reward_model = SMILES_Rewards(target_num_atoms=target_num_atoms, target_sascore=target_sascore)
    num_atoms_rewards, creative_rewards, stability_rewards, diversity_rewards = smiles_reward_model(
        valid_smiles=valid_smiles, 
        novel_smiles=novel_smiles
    )
    
    # 2. Calculate property-based rewards (Gaussian evaluation for target potentials and binding energies)
    lumo_reward = compute_gaussian_reward(prediction=predicted_lumo, 
                                          target=target_lumo_val,
                                          additional_target=target_lumo_val_add)
    
    eb_reward = compute_gaussian_reward(prediction=predicted_eb, 
                                        target=target_eb_val,
                                        additional_target=target_eb_val_add)
    
    # 3. Calculate aggregate scores (Multiply structural rewards and property rewards separately)
    R_smiles = num_atoms_rewards * creative_rewards * stability_rewards * diversity_rewards
    R_prop = lumo_reward * eb_reward
    
    # 4. Organize results into a dataframe format suitable for passing to the Multi-Agent system (Agent 3)
    results_df = pd.DataFrame({
        'input': valid_smiles,
        'R_size': num_atoms_rewards,
        'R_cr': creative_rewards,
        'R_stab': stability_rewards,
        'R_div': diversity_rewards,
        'R_LUMO': lumo_reward,
        'R_Eb': eb_reward,
        'R_SMILES': R_smiles,
        'R_Prop': R_prop, 
        'R_Total': torch.tensor(R_smiles) * R_prop  # The final comprehensive score used for active learning selection
    })

    return results_df
