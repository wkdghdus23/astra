#!/bin/bash
# ==============================================================================
# Shell Script for ASTRA Reward Evaluation Task
# ==============================================================================
# Description:
# This script executes the 'evaluate' task to compute comprehensive reward scores
# for generated molecules based on structural constraints and predicted properties.
# Please replace the placeholder paths (e.g., <path/to/...>) with your actual 
# file or directory paths before running the script.
# ==============================================================================

# ---------- Input Data Paths ----------
VALID_SMILES_PATH='<path/to/Valid_SMILES.csv>'		# Path to structurally valid SMILES
NOVEL_SMILES_PATH='<path/to/Novel_SMILES.csv>'		# Path to novel SMILES (not in pre-training data)
LUMO_PRED_PATH='<path/to/LUMO_Prediction_results.csv>'	# Path to predicted LUMO values
EB_PRED_PATH='<path/to/Eb_Prediction_results.csv>'	# Path to predicted Binding Energy (Eb) values

# ---------- Target Physicochemical Properties (Gaussian Reward Boundaries) ----------
TARGET_LUMO_VAL=-1.01					# Boundary 1 for the target LUMO range
TARGET_LUMO_VAL_ADD=-0.81				# Boundary 2 for the target LUMO range
TARGET_EB_VAL=-1.00					# Boundary 1 for the target Binding Energy (Eb) range
TARGET_EB_VAL_ADD=-0.80					# Boundary 2 for the target Binding Energy (Eb) range

# ---------- Target Structural Properties ----------
TARGET_NUM_ATOMS=16					# Optimal number of atoms
TARGET_SASCORE=4.0					# Target Synthetic Accessibility (SA) score

# ==============================================================================
# Execute the Evaluation Model via ASTRA CLI
# ==============================================================================

astra_task --task evaluate \
	--valid_smiles_path $VALID_SMILES_PATH \
	--novel_smiles_path $NOVEL_SMILES_PATH \
	--lumo_pred_path $LUMO_PRED_PATH \
	--eb_pred_path $EB_PRED_PATH \
	--target_lumo_val $TARGET_LUMO_VAL \
	--target_eb_val $TARGET_EB_VAL \
	--target_lumo_val_add $TARGET_LUMO_VAL_ADD \
	--target_eb_val_add $TARGET_EB_VAL_ADD \
	--target_num_atoms $TARGET_NUM_ATOMS \
	--target_sascore $TARGET_SASCORE
