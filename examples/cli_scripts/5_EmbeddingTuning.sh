#!/bin/bash
# ==============================================================================
# Shell Script for ASTRA Embedding Tuning Task
# ==============================================================================
# Description:
# This script executes the 'embtuning' task to tune the embeddings of a 
# pre-trained regression model usning embedding tuning block.
# Please replace the placeholder paths (e.g., <path/to/...>) with your actual 
# file or directory paths before running the script.
# ==============================================================================

# ---------- Hardware & Reproducibility Settings ----------
SEED=42						# Random seed for reproducibility
NUM_WORKERS=4					# Number of CPU cores allocated for data loading
GPU=True					# Enable GPU acceleration
AMP=True					# Enable Automatic Mixed Precision (AMP)

# ---------- Basic Training Configuration ----------
DATASET='<path/to/regression_dataset.csv>'	# Path to the dataset
TRAINSIZE=0.8					# Proportion of data for training
TESTSIZE=0.1					# Proportion of data for testing
VOCABFILE='./vocab.txt'				# Path to the vocabulary file
MAX_LEN=256					# Maximum token sequence length
BATCHSIZE=128					# Batch size for training
EPOCHS=10					# Number of training epochs
LR=1e-4						# Learning rate
SAVEPATH='./results'				# Directory to save the results

# ---------- Pre-trained Model Configuration ----------
PRETRAINED='<path/to/pretrained_downstream_model_dir>'	# Path to the pre-trained Downstream model weights
TRAINEDFC=True					# Must be True to load the pre-trained regression head

# ---------- Dynamic Training & Augmentation ----------
NUM_PERMUTATION=0				# Number of permuted SMILES
MIN_LR=1e-5					# Minimum learning rate for the scheduler

# ---------- Task-Specific Configuration ----------
TARGET='<target>'				# Target properties for prediction

# ==============================================================================
# Execute the Model via ASTRA CLI
# ==============================================================================

astra_task --task embtuning \
	--dataset $DATASET \
	--trainsize $TRAINSIZE \
	--testsize $TESTSIZE \
	--vocabfile $VOCABFILE \
	--max_len $MAX_LEN \
	--batchsize $BATCHSIZE \
	--epochs $EPOCHS \
	--lr $LR \
	--pretrained $PRETRAINED \
	--savepath $SAVEPATH \
	--num_permutation $NUM_PERMUTATION \
	--min_lr $MIN_LR \
	--seed $SEED \
	--num_workers $NUM_WORKERS \
	--gpu $GPU \
	--amp $AMP \
	--target $TARGET \
	--trainedFC $TRAINEDFC > embtuning_training.log
