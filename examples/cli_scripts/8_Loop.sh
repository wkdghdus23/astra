#!/bin/bash
# ==============================================================================
# Shell Script for ASTRA Autonomous Reinforcement Learning Loop
# ==============================================================================
# Description:
# This script executes the 'astra_loop' command, integrating generation, property
# filtering, and GPT fine-tuning into an active learning loop.
# Please replace the placeholder paths (e.g., <path/to/...>) with your actual 
# file or directory paths before running the script.
# ==============================================================================

# ---------- Paths ----------
PRETRAINED_GPT_MODEL_PATH='<path/to/pretrained_gpt_model_dir>'		# Base GPT model
PRETRAINED_DATA_PATH_GPT='<path/to/gpt_pretrain_dataset.csv>'		# GPT training data (for novelty check)
PRETRAINED_DATA_PATH_LUMO='<path/to/lumo_regression_dataset.csv>'	# LUMO training data (for external diversity check)
PRETRAINED_DATA_PATH_EB='<path/to/eb_regression_dataset.csv>'		# Eb training data (for external diversity check)
FO_MODEL_PATH='<path/to/pretrained_lumo_model_dir>'			# LUMO prediction model
EB_MODEL_PATH='<path/to/pretrained_eb_model_dir>'			# Binding Energy prediction model
MODELSAVEPATH='./results'						# Directory to save fine-tuned models per loop

# ---------- Active Learning & Generation ----------
LOOPS=20					# Total number of AL loops to perform
GENERATION_SIZE_PER_LOOP=10000			# Number of SMILES to generate in each loop
TARGET_COLLECTION_SIZE=1000			# Target number of high-reward SMILES to collect per loop
MAX_LENGTH_OF_SMILES=60				# Maximum length of generated SMILES
TEMPERATURE=1.5					# Temperature for sampling
TOP_K=60					# Top-k value for sampling
TOP_P=1.0					# Top-p (nucleus) value for sampling
MAX_LOOPS=30					# Maximum inner generation iterations per AL loop
SAMPLING=True					# Whether to save top sampled molecules for evaluation at the end
SAMPLING_TOL_LUMO=400				# Final number of candidates to select for LUMO
SAMPLING_TOL_EB=400				# Final number of candidates to select for Eb

# ---------- Reward Constraints ----------
TARGET_LUMO_VAL=-1.01				# Boundary 1 for the target LUMO range
TARGET_EB_VAL=-1.00				# Boundary 1 for the target Binding Energy range
TARGET_LUMO_VAL_ADD=-0.81			# Boundary 2 for the target LUMO range
TARGET_EB_VAL_ADD=-0.80				# Boundary 2 for the target Binding Energy range
TARGET_NUM_ATOMS=16				# Target number of atoms
TARGET_SASCORE=4.0				# Target SA score threshold
TOL_SMILES_REWARD=0.75				# Minimum threshold for SMILES-based reward
TOL_PROPERTY_REWARD=0.2				# Initial threshold for property-based reward
MAX_PROPERTY_REWARD=0.8				# Maximum cap for property reward threshold
RES_PROP_REWARD=0.2				# Step size to increase property reward threshold periodically

# ---------- Training Hyperparameters ----------
BATCH_SIZE=128					# Batch size for generation model training
EPOCHS=5					# Number of epochs for fine-tuning
MAX_LEN=256					# Maximum sequence length
LR=1e-5						# Learning rate
MIN_LR=1e-6					# Minimum learning rate
NUM_PERMUTATION=5				# Number of SMILES permutations
TRAINSIZE=0.99					# Proportion of data used for training
TESTSIZE=0.0					# Proportion of data used for validation
AMP=True					# Use Automatic Mixed Precision
GPU=True					# Use GPU for training
NUM_WORKERS=4					# Number of worker threads

# ==============================================================================
# Execute the Active Learning Loop via ASTRA CLI
# ==============================================================================

astra_loop --pretrained_gpt_model_path $PRETRAINED_GPT_MODEL_PATH  \
	--pretrained_data_path_gpt $PRETRAINED_DATA_PATH_GPT \
	--pretrained_data_path_lumo $PRETRAINED_DATA_PATH_LUMO \
	--pretrained_data_path_eb $PRETRAINED_DATA_PATH_EB \
	--fo_model_path $FO_MODEL_PATH \
	--eb_model_path $EB_MODEL_PATH \
	--modelsavepath $MODELSAVEPATH \
	--loops $LOOPS \
	--generation_size_per_loop $GENERATION_SIZE_PER_LOOP \
	--target_collection_size $TARGET_COLLECTION_SIZE \
	--max_length_of_smiles $MAX_LENGTH_OF_SMILES \
	--temperature $TEMPERATURE \
	--top_k $TOP_K \
	--top_p $TOP_P \
	--max_loops $MAX_LOOPS \
	--sampling $SAMPLING \
	--sampling_tol_lumo $SAMPLING_TOL_LUMO \
	--sampling_tol_eb $SAMPLING_TOL_EB \
	--target_lumo_val $TARGET_LUMO_VAL \
	--target_eb_val $TARGET_EB_VAL \
	--target_lumo_val_add $TARGET_LUMO_VAL_ADD \
	--target_eb_val_add $TARGET_EB_VAL_ADD \
	--target_num_atoms $TARGET_NUM_ATOMS \
	--target_sascore $TARGET_SASCORE \
	--tol_SMILES_reward $TOL_SMILES_REWARD \
	--tol_property_reward $TOL_PROPERTY_REWARD \
	--max_property_reward $MAX_PROPERTY_REWARD \
	--res_prop_reward $RES_PROP_REWARD \
	--batch_size $BATCH_SIZE \
	--epochs $EPOCHS \
	--max_len $MAX_LEN \
	--lr $LR \
	--min_lr $MIN_LR \
	--num_permutation $NUM_PERMUTATION \
	--trainsize $TRAINSIZE \
	--testsize $TESTSIZE \
	--amp $AMP \
	--gpu $GPU \
	--num_workers $NUM_WORKERS > loop_execution.log
