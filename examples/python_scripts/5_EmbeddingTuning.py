"""
Example Script: ASTRA Embedding Tuning Task

This script demonstrates how to finetune the embeddings of a 
pre-trained regression model usning embedding tuning block.
"""

import torch
import pandas as pd
from astra.tokenizer import initial_bert_tokenizer_with_vocabulary
from astra.model import BertForDownstream, EmbeddingTunedModel
from astra.tasks import train
from astra.utils import set_seed

# ==========================================
# 1. Base Configurations
# ==========================================
set_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Paths (Replace with your actual paths)
dataset_path = "<path/to/regression_dataset.csv>"
pretrained_downstream_path = "./results/downstream/"
save_dir = "./results/embeddingtuning/"

target_name = ["<target>"]  # Target property

vocab_file = "./vocab.txt"
# ==========================================
# 2. Data & Tokenizer Preparation
# ==========================================
tokenizer = initial_bert_tokenizer_with_vocabulary(path=vocab_file)
df = pd.read_csv(dataset_path)

# ==========================================
# 3. Model Initialization
# ==========================================
# Load Pre-trained Downstream Model (with its regression head)
pretrained_model = BertForDownstream.from_pretrained_model(pretrained_path=pretrained_downstream_path, 
        tokenizer=tokenizer, 
        target_name=target_name)

# Wrap it with the Embedding Tuner (Bias Correction Layer)
model = EmbeddingTunedModel(pretrained_model)

# ==========================================
# 4. Execute Training
# ==========================================
print("Starting Embedding Tuning...")

train(task_type='embtuning',
        model=model,
        batch_size=128,
        epochs=10,
        vocab_file=vocab_file,
        tokenizer=tokenizer,
        max_len=256,
        lr=1e-4,
        num_permutation=3,
        min_lr=1e-5,
        mask_ratio=0.0,
        target_name=target_name,
        modelsavepath=save_dir,
        df=df,
        trainsize=0.8,
        testsize=0.1,
        num_workers=0,
        device=device,
        amp=True)

print("Embedding Tuning completed!")
