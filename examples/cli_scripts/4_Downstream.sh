#!/bin/bash
# ==============================================================================
# Shell Script for ASTRA Downstream Regression Task
# ==============================================================================
# Description:
# This script executes the 'downstream' task to train a property predictor 
# based on pre-trained BERT encoder.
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
PRETRAINED='<path/to/pretrained_mlm_model_dir>'	# Path to the pre-trained MLM model weights
TRAINEDFC=False					# Set to True if loading pre-trained fully connected layer weights

# ---------- Dynamic Training & Augmentation ----------
NUM_PERMUTATION=5				# Number of permuted SMILES to generate for data augmentation
MIN_LR=1e-5					# Minimum learning rate for the scheduler

# ---------- Task-Specific Configuration ----------
TARGET='<target>'				# Target properties for prediction (can be a space-separated list)

# ==============================================================================
# Execute the Model via ASTRA CLI
# ==============================================================================

astra_task --task downstream \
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
	--trainedFC $TRAINEDFC > downstream_training.log
