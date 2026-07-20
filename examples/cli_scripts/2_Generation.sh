#!/bin/bash
# ==============================================================================
# Shell Script for ASTRA Molecular Generation (Generate Task)
# ==============================================================================
# Description:
# This script executes the 'generate' task to create a pool of novel SMILES 
# using a trained GPT-2 generator.
# Please replace the placeholder paths (e.g., <path/to/...>) with your actual 
# file or directory paths before running the script.
# ==============================================================================

# ---------- Hardware & Reproducibility Settings ----------
SEED=42						# Random seed for reproducible generation
GPU=True					# Enable GPU acceleration for fast generation
VOCABFILE='./vocab.txt'				# Path to the vocabulary file

# ---------- Model & Reference Data Paths ----------
PRETRAINED='<path/to/pretrained_gpt_model_dir>'	# Path to the trained GPT-2 generator model weights
PRETRAINED_DATA_PATH_GPT='<path/to/pretrain_dataset.csv>'	# Path to the original training dataset (used for novelty check)
BATCHSIZE=256					# Number of molecules generated simultaneously in one batch

# ---------- Generation Hyperparameters ----------
GENERATION_SIZE=1000				# Total number of SMILES to generate
MAX_LENGTH_OF_SMILES=60				# Maximum token sequence length for each generated SMILES
TEMPERATURE=1.5					# Sampling temperature (higher = more diversity/creativity)
TOP_K=50					# Limits sampling to the top-K most likely next tokens
TOP_P=1.0					# Nucleus sampling parameter (1.0 means disabled)

# ==============================================================================
# Execute the Generation Model via ASTRA CLI
# ==============================================================================

astra_task --task generate \
	--vocabfile $VOCABFILE \
	--batchsize $BATCHSIZE \
	--pretrained $PRETRAINED \
	--seed $SEED \
	--pretrained_data_path_gpt $PRETRAINED_DATA_PATH_GPT \
	--generation_size $GENERATION_SIZE \
	--max_length_of_smiles $MAX_LENGTH_OF_SMILES \
	--temperature $TEMPERATURE \
	--top_k $TOP_K \
	--top_p $TOP_P \
	--gpu $GPU
