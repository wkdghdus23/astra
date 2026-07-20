#!/bin/bash
# ==============================================================================
# Shell Script for ASTRA Generator Fine-Tuning (CausalLM Task)
# ==============================================================================
# Description:
# This script executes the 'causallm' task to train or finetune the GPT-2 decoder
# based SMILES generator.
# Please replace the placeholder paths (e.g., <path/to/...>) with your actual 
# file or directory paths before running the script.
# ==============================================================================

# ---------- Hardware & Reproducibility Settings ----------
SEED=42						# Random seed for reproducibility
NUM_WORKERS=4					# Number of CPU cores allocated for data loading
GPU=True					# Enable GPU acceleration
AMP=True                        		# Enable Automatic Mixed Precision (AMP)

# ---------- Basic Training Configuration ----------
DATASET='<path/to/generation_dataset.csv>'	# Path to the dataset containing target SMILES strings
TRAINSIZE=0.99					# Proportion of data for training
TESTSIZE=0.0					# Proportion of data for testing
VOCABFILE='./vocab.txt'				# Path to the vocabulary file used for SMILES tokenization
MAX_LEN=256					# Maximum token sequence length for the GPT-2 generator
BATCHSIZE=128					# Batch size for training
EPOCHS=10					# Number of training epochs
LR=1e-5						# Learning rate
SAVEPATH='./results'				# Directory to save the fine-tuned model checkpoints

# ---------- Pre-trained Model Configuration ----------
PRETRAINED='<path/to/pretrained_gpt_model_dir>'	# Path to the pre-trained GPT-2 decoder model weights (or 'None')

# ---------- Dynamic Training & Augmentation ----------
NUM_PERMUTATION=3				# Number of randomized SMILES permutations for data augmentation
MIN_LR=1e-6					# Minimum learning rate for the scheduler

# ==============================================================================
# Execute the Model via ASTRA CLI
# ==============================================================================

astra_task --task causallm \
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
	--amp $AMP > causallm_training.log
