"""
Example Script: ASTRA Molecular Generation (Generate Task)

This script demonstrates how to create a pool of novel SMILES using a 
trained GPT-2 generator via the ASTRA Python API.
"""

import torch
import pandas as pd
from astra.tokenizer import initial_gpt_tokenizer_with_vocabulary
from astra.model import GPTForCausalLM
from astra.tasks import generate, sort_generated_smiles
from astra.utils import set_seed

# ==========================================
# 1. Base Configurations
# ==========================================
set_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Paths (Replace with your actual paths)
pretrained_gpt_path = "./results/generator/"
trained_data_path = "<path/to/pretrain_dataset.csv>"
vocab_file = "./vocab.txt"

# ==========================================
# 2. Data & Tokenizer Preparation
# ==========================================
tokenizer = initial_gpt_tokenizer_with_vocabulary(path=vocab_file)

# Load Original Training Data (used for novelty check)
trained_df = pd.read_csv(trained_data_path)
trained_smiles_set = set(trained_df['input'].tolist())

# ==========================================
# 3. Model Initialization
# ==========================================
model = GPTForCausalLM.from_pretrained(pretrained_gpt_path)
model.to(device)

# ==========================================
# 4. Execute Generation
# ==========================================
print("Starting Molecular Generation...")
generated_smiles = generate(model=model,
        tokenizer=tokenizer,
        generation_size=1000,
        batch_size=256,
        max_length_of_smiles=60,
        temperature=1.5,
        top_k=50,
        top_p=1.0,
        device=device)

# ==========================================
# 5. Validate, Sort, and Save
# ==========================================
valid, unique, novel = sort_generated_smiles(generated_smiles, trained_smiles_set)
print(f"Total Generated: {len(generated_smiles)}")
print(f"Valid: {len(valid)} | Unique: {len(unique)} | Novel: {len(novel)}")

# Save Results
pd.DataFrame({'input': valid}).to_csv("Valid_SMILES.csv", index=False)
pd.DataFrame({'input': novel}).to_csv("Novel_SMILES.csv", index=False)
print("Generation completed and saved.")
