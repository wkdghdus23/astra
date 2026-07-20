"""
Example Script: ASTRA Downstream Regression Task

This script demonstrates how to train a property predictor using a 
pre-trained BERT model via the ASTRA Python API.
"""

import torch
import pandas as pd
from astra.tokenizer import initial_bert_tokenizer_with_vocabulary
from astra.model import BertForDownstream
from astra.tasks import train
from astra.utils import set_seed

# ==========================================
# 1. Base Configurations
# ==========================================
set_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Paths (Replace with your actual paths)
dataset_path = "<path/to/regression_dataset.csv>"
pretrained_mlm_path = "./results/mlm/"
save_dir = "./results/downstream/"

target_name = ["<target>"]  # Target property to predict

vocab_file = "./vocab.txt"
# ==========================================
# 2. Data & Tokenizer Preparation
# ==========================================
tokenizer = initial_bert_tokenizer_with_vocabulary(path=vocab_file)
df = pd.read_csv(dataset_path)

# ==========================================
# 3. Model Initialization
# ==========================================
# Convert Pre-trained MLM Model to Downstream Regression Model
model = BertForDownstream.from_pretrained_model(pretrained_path=pretrained_mlm_path, 
        tokenizer=tokenizer, 
        target_name=target_name)

# ==========================================
# 4. Execute Training
# ==========================================
print("Starting Downstream Regression Training...")

train(task_type='downstream',
        model=model,
        batch_size=128,
        epochs=10,
        vocab_file=vocab_file,
        tokenizer=tokenizer,
        max_len=256,
        lr=1e-4,
        num_permutation=5,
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

print("Training completed!")
