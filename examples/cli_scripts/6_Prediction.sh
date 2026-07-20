#!/bin/bash
# ==============================================================================
# Shell Script for ASTRA Property Prediction Task
# ==============================================================================
# Description:
# This script executes the 'predict' task using a pre-trained regression model 
# to calculate physicochemical properties for generated SMILES.
# Please replace the placeholder paths (e.g., <path/to/...>) with your actual 
# file or directory paths before running the script.
# ==============================================================================

# ---------- Hardware & Reproducibility Settings ----------
SEED=42						# Random seed for reproducibility
NUM_WORKERS=0					# Number of CPU cores (0 uses main thread)
GPU=True					# Enable GPU acceleration

# ---------- Basic Inference Configuration ----------
DATASET='<path/to/smiles.csv>'			# Path to the input dataset containing SMILES to be evaluated
VOCABFILE='./vocab.txt'				# Path to the vocabulary file
MAX_LEN=256					# Maximum token sequence length
BATCHSIZE=256					# Batch size for processing

# ---------- Pre-trained Model Configuration ----------
PRETRAINED='<path/to/pretrained_regression_model_dir>'	# Path to the pre-trained property predictor weights

# ---------- Task-Specific Configuration ----------
TARGET='<target>'				# The target physicochemical property to predict
EMBTUNINGMODEL=True				# True if the model was trained using 'embtuning' task

# ==============================================================================
# Execute the Prediction Model via ASTRA CLI
# ==============================================================================

astra_task --task predict \
	--dataset $DATASET \
	--vocabfile $VOCABFILE \
	--max_len $MAX_LEN \
	--batchsize $BATCHSIZE \
	--pretrained $PRETRAINED \
	--embtuningmodel $EMBTUNINGMODEL \
	--target $TARGET \
	--seed $SEED \
	--num_workers $NUM_WORKERS \
	--gpu $GPU
