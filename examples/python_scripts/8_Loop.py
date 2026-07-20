"""
Example Script: ASTRA Autonomous Reinforcement Learning Loop

This script demonstrates how to integrate molecular generation, 
property filtering, and GPT fine-tuning into an active AL loop 
using the ASTRA Python API.
"""

import os
import torch
import pandas as pd
from astra.tasks import train
from astra.optimize import collect_SMILES
from astra.utils import load_pretrained_gen_model, set_seed

# ==========================================
# 1. Base Configurations
# ==========================================
set_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Paths (Replace with your actual paths)
pretrained_gpt_path = "<path/to/pretrained_gpt_model_dir>"
fo_model_path = "<path/to/pretrained_lumo_model_dir>"
eb_model_path = "<path/to/pretrained_eb_model_dir>"
modelsavepath = "<path/to/loop_results_dir>"
gpt_train_data_path = "<path/to/gpt_pretrain_dataset.csv>"

os.makedirs(modelsavepath, exist_ok=True)

# Load existing training data for novelty checks
trained_df = pd.read_csv(gpt_train_data_path)
trained_smiles_set = set(trained_df['input'].tolist())

# Setup vocabulary (assumes vocab.txt is accessible in cwd for tokenizer)
vocab_path = "./vocab.txt"
initial_bert_tokenizer_with_vocabulary(path=vocab_file)

# ==========================================
# 2. AL Loop Hyperparameters
# ==========================================
LOOPS = 10
TOL_PROPERTY_REWARD = 0.2           # Initial Property reward value
TOL_SMILES_REWARD = 0.75

# ==========================================
# 3. Execute Loop
# ==========================================
for loop in range(LOOPS):
    print(f"\n========= Starting Active Learning Loop {loop+1}/{LOOPS} =========")
    
    # ---------------------------------------------------------
    # Step A: Collect High-Reward Data (Generation & Filtering)
    # ---------------------------------------------------------
    collected_smiles = collect_SMILES(pretrained_gpt_model_path=pretrained_gpt_path,
            trained_smiles_set=trained_smiles_set,
            generation_size_per_loop=1000,
            batch_size=128,
            fo_model_path=fo_model_path,
            eb_model_path=eb_model_path,
            target_lumo_val=-1.01,
            target_eb_val=-1.00,
            target_lumo_val_add=-0.81,
            target_eb_val_add=-0.80,
            target_num_atoms=16,
            target_sascore=4.0,
            target_collection_size=100,
            tol_property_reward=TOL_PROPERTY_REWARD,
            tol_SMILES_reward=TOL_SMILES_REWARD,
            temperature=1.5,
            top_k=60,
            top_p=1.0,
            max_loops=30,
            num_workers=0)

    if not collected_smiles:
        print(f"Failed to collect enough high-reward SMILES in loop {loop+1}. Stopping.")
        break

    # ---------------------------------------------------------
    # Step B: Load Generator Model & Tokenizer
    # ---------------------------------------------------------
    gpt_model, gpt_tokenizer = load_pretrained_gen_model(pretrained_gpt_path, freeze=False)
    
    final_model_savepath = os.path.join(modelsavepath, f"loop{str(loop+1).zfill(2)}")
    df_train = pd.DataFrame({'input': collected_smiles})

    # ---------------------------------------------------------
    # Step C: Fine-tune the Generator
    # ---------------------------------------------------------
    print(f"\nFine-tuning Generator with {len(collected_smiles)} new molecules...")
    train(task_type='causallm',
            model=gpt_model,
            batch_size=128,
            epochs=5,
            vocab_file=vocab_path,
            tokenizer=gpt_tokenizer,
            max_len=256,
            lr=1e-5,
            num_permutation=3,
            min_lr=1e-6,
            mask_ratio=0.0,
            target_name=None,
            modelsavepath=final_model_savepath,
            df=df_train,
            trainsize=0.99,
            testsize=0.0,
            num_workers=0,
            device=device,
            amp=True)

    # Update path and reference dataset for the next iteration
    pretrained_gpt_path = final_model_savepath
    trained_smiles_set.update(collected_smiles)
    
    # Example logic to step-up difficulty (optional, based on your loop design)
    TOL_PROPERTY_REWARD = min(0.8, TOL_PROPERTY_REWARD + 0.2)

print("All Active Learning Loops Completed Successfully!")
