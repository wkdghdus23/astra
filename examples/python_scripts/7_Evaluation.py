"""
Example Script: ASTRA Reward Evaluation Task

This script demonstrates how to compute comprehensive multi-objective 
reward scores for generated molecules via the ASTRA Python API.
"""

import torch
import pandas as pd
from astra.tasks import evaluate_reward

# ==========================================
# 1. Load Data & Predictions
# ==========================================
# Paths (Replace with your actual paths)
valid_smiles_path = "<path/to/Valid_SMILES.csv>"
novel_smiles_path = "<path/to/Novel_SMILES.csv>"
lumo_pred_path = "<path/to/LUMO_Prediction_results.csv>"
eb_pred_path = "<path/to/Eb_Prediction_results.csv>"

valid_smiles = pd.read_csv(valid_smiles_path)['input'].tolist()
novel_smiles = pd.read_csv(novel_smiles_path)['input'].tolist()
predicted_lumo = torch.tensor(pd.read_csv(lumo_pred_path)['pred_LUMO'].tolist())
predicted_eb = torch.tensor(pd.read_csv(eb_pred_path)['pred_Eb'].tolist())

# ==========================================
# 2. Target Boundaries & Hyperparameters
# ==========================================
target_lumo_val = -1.01
target_lumo_val_add = -0.81
target_eb_val = -1.00
target_eb_val_add = -0.80
target_num_atoms = 16
target_sascore = 4.0

# ==========================================
# 3. Execute Evaluation
# ==========================================
print("Starting Reward Evaluation...")

evaluation_df = evaluate_reward(valid_smiles=valid_smiles,
        novel_smiles=novel_smiles,
        predicted_lumo=predicted_lumo,
        predicted_eb=predicted_eb,
        target_lumo_val=target_lumo_val,
        target_eb_val=target_eb_val,
        target_lumo_val_add=target_lumo_val_add,
        target_eb_val_add=target_eb_val_add,
        target_num_atoms=target_num_atoms,
        target_sascore=target_sascore)

# Save the final results with all calculated rewards
evaluation_df.to_csv("Evaluation_results.csv", index=False)
print("Evaluation completed and saved.")
