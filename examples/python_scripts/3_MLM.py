"""
Example Script: ASTRA Masked Language Modeling (MLM) Task

This script demonstrates how to pre-train a BERT-based encoder using MLM
via the ASTRA Python API.
"""

import torch
import pandas as pd
from astra.tokenizer import initial_bert_tokenizer_with_vocabulary
from astra.model import BertForMLM
from astra.tasks import train
from astra.utils import set_seed

# ==========================================
# 1. Base Configurations
# ==========================================
set_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Paths (Replace with your actual paths)
dataset_path = "<path/to/pretrain_dataset.csv>"
save_dir = "./results/mlm/"
vocab_file = "./vocab.txt"
pretrained_path = "None"  # Or path to existing model

# ==========================================
# 2. Data & Tokenizer Preparation
# ==========================================
tokenizer = initial_bert_tokenizer_with_vocabulary(path=vocab_file)
df = pd.read_csv(dataset_path)

# ==========================================
# 3. Model Initialization
# ==========================================
if pretrained_path != "None":
    model = BertForMLM.from_pretrained_model(pretrained_path, tokenizer)
else:
    # Initialize from scratch
    model = BertForMLM(tokenizer=tokenizer,
            hidden_size=768,
            num_attention_heads=12,
            num_hidden_layers=12)

# ==========================================
# 4. Execute Training
# ==========================================
print("Starting MLM Pre-training...")

train(task_type='mlm',
        model=model,
        batch_size=256,
        epochs=10,
        vocab_file=vocab_file,
        tokenizer=tokenizer,
        max_len=256,
        lr=1e-4,
        num_permutation=3,
        min_lr=1e-6,
        mask_ratio=0.15,
        target_name=None,
        modelsavepath=save_dir,
        df=df,
        trainsize=0.99,
        testsize=0.0,
        num_workers=0,
        device=device,
        amp=True)

print("Training completed!")
