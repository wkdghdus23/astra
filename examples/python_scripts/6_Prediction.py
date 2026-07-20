"""
Example Script: ASTRA Property Prediction Task

This script demonstrates how to predict physicochemical properties 
for generated SMILES using a trained regression model via the 
ASTRA Python API.
"""

import torch
import pandas as pd
from astra.tokenizer import initial_bert_tokenizer_with_vocabulary
from astra.model import BertForDownstream, EmbeddingTunedModel
from astra.tasks import predict
from astra.utils import set_seed

# ==========================================
# 1. Base Configurations
# ==========================================
set_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Paths (Replace with your actual paths)
dataset_path = "<path/to/generated_smiles.csv>"
pretrained_model_path = "./results/embeddingtuning/"

target_name = ["<target>"]
is_embtuning_model = True  # Set to True if using EmbeddingTunedModel

vocab_file = "./vocab.txt"

# ==========================================
# 2. Data & Tokenizer Preparation
# ==========================================
tokenizer = initial_bert_tokenizer_with_vocabulary(path=vocab_file)
df = pd.read_csv(dataset_path)

# ==========================================
# 3. Model Initialization
# ==========================================
if is_embtuning_model:
    model = EmbeddingTunedModel.from_pretrained_embtune_model(pretrained_path=pretrained_model_path, 
            tokenizer=tokenizer, 
            target_name=target_name)
else:
    model = BertForDownstream.from_pretrained_model(pretrained_path=pretrained_model_path, 
            tokenizer=tokenizer, 
            target_name=target_name)

model.to(device)

# ==========================================
# 4. Execute Prediction
# ==========================================
print(f"Starting Prediction for {target_name}...")

predictions = predict(model=model,
        input_df=df,
        vocab_file=vocab_file,
        tokenizer=tokenizer,
        max_len=256,
        batch_size=256,
        target_name=target_name,
        num_workers=0,
        device=device)

# Append predictions to dataframe
for target in target_name:
    df[f"pred_{target}"] = predictions[target].cpu().numpy()

# Save results
df.to_csv("Prediction_results.csv", index=False)
print("Prediction completed and saved.")
