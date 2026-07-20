#!/bin/bash
# ==============================================================================
# Shell Script for ASTRA Masked Language Modeling (MLM) Task
# ==============================================================================
# Description:
# This script executes the 'mlm' task to pre-train the BERT-based encoder.
# Please replace the placeholder paths (e.g., <path/to/...>) with your actual 
# file or directory paths before running the script.
# ==============================================================================

# ---------- Hardware & Reproducibility Settings ----------
SEED=42                         # Random seed for reproducibility
NUM_WORKERS=4                  # Number of CPU cores allocated for data loading
GPU=True                        # Enable GPU acceleration
AMP=True                        # Enable Automatic Mixed Precision (AMP)

# ---------- Basic Training Configuration ----------
DATASET='<path/to/pretrain_dataset.csv>' # Path to the dataset
TRAINSIZE=0.99                  # Proportion of data for training
TESTSIZE=0.0                    # Proportion of data for testing
VOCABFILE='./vocab.txt'         # Path to the vocabulary file
MAX_LEN=256                     # Maximum token sequence length
BATCHSIZE=256                   # Batch size for training
EPOCHS=10                       # Number of training epochs
LR=1e-4                         # Learning rate
SAVEPATH='./results'            # Directory to save the results

# ---------- Pre-trained Model Configuration ----------
PRETRAINED='<path/to/pretrained_gpt_model_dir>' # Path to the pre-trained BERT encoder model weights (or 'None')

# ---------- Dynamic Training & Augmentation ----------
NUM_PERMUTATION=3               # Number of permuted SMILES to generate for data augmentation
MIN_LR=1e-6                     # Minimum learning rate for the scheduler

# ---------- Task-Specific Configuration ----------
MASKING=0.15                    # Masking ratio for the MLM task

# ==============================================================================
# Execute the Model via ASTRA CLI
# ==============================================================================

astra_task --task mlm \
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
		   --masking $MASKING > mlm_training.log
