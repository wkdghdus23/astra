"""
Example Script: ASTRA Generator Fine-Tuning (CausalLM Task)

This script demonstrates how to train or fine-tune the GPT-2 based 
SMILES generator via the ASTRA Python API.
"""

import torch
import pandas as pd
from transformers import GPT2Config
from astra.tokenizer import initial_gpt_tokenizer_with_vocabulary
from astra.model import GPTForCausalLM
from astra.tasks import train
from astra.utils import set_seed

# ==========================================
# 1. Base Configurations
# ==========================================
set_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Paths (Replace with your actual paths)
dataset_path = "<path/to/generation_dataset.csv>"
save_dir = "./results/generator/"
vocab_file = "./vocab.txt"
pretrained_gpt_path = "None"  # Or path to pretrained GPT2 decoder model

# ==========================================
# 2. Data & Tokenizer Preparation
# ==========================================
tokenizer = initial_gpt_tokenizer_with_vocabulary(path=vocab_file)
df = pd.read_csv(dataset_path)

# ==========================================
# 3. Model Initialization
# ==========================================
if pretrained_gpt_path != "None":
    model = GPTForCausalLM.from_pretrained(pretrained_gpt_path)
else:
    # Initialize from scratch
    config = GPT2Config(vocab_size=len(tokenizer),
            n_positions=256,
            n_embd=768,
            n_layer=12,
            n_head=12)

    model = GPTForCausalLM(config)

# ==========================================
# 4. Execute Training
# ==========================================
print("Starting CausalLM Training...")

train(task_type='causallm',
        model=model,
        batch_size=128,
        epochs=10,
        vocab_file=vocab_file,
        tokenizer=tokenizer,
        max_len=256,
        lr=1e-5,
        num_permutation=5,
        min_lr=1e-6,
        mask_ratio=0.0,
        target_name=None,
        modelsavepath=save_dir,
        df=df,
        trainsize=0.99,
        testsize=0.0,
        num_workers=0,
        device=device,
        amp=True)

print("Training completed!")
