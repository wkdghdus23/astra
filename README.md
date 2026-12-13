![Platform Support](https://img.shields.io/badge/platform-Linux%20(recommended)%20%7C%20macOS%20%7C%20Windows-lightgrey?style=plastic&logo=linux&logoColor=white)
[![Python Version](https://img.shields.io/badge/python-3.12+-blue?logo=python&logoColor=white&style=plastic)](https://www.python.org/downloads/)
[![CUDA Version](https://img.shields.io/badge/CUDA-12.2+-green?style=plastic&logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![License: MIT](https://img.shields.io/badge/License-MIT-red.svg?style=plastic)](https://opensource.org/licenses/MIT)

[![NumPy](https://img.shields.io/badge/NumPy-1.24.3+-9cf?style=plastic&logo=numpy&link=https://numpy.org/)](https://numpy.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.2.2+-navy?style=plastic&logo=pandas)](https://pandas.pydata.org/)
[![tqdm](https://img.shields.io/badge/tqdm-4.67.0+-yellow?style=plastic&logo=tqdm)](https://github.com/tqdm/tqdm)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7.0-red?style=plastic&logo=pytorch)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformers-4.57.1-yellow?style=plastic&logo=huggingface)](https://huggingface.co/docs/transformers/index)
[![RDKit](https://img.shields.io/badge/RDKit-2025.9.3+-orange?style=plastic)](https://www.rdkit.org/)

<p align="center">
  <img src="./images/ASTRA_Scheme.png" alt="ASTRA Framework Architecture" width="80%">
</p>

# ASTRA (Advanced Solvation Transformer for Rational Additives)

ASTRA (Advanced Solvation Transformer for Rational Additives) is a unified dual-loop framework combining Transformer-based models (BERT and GPT) with Active Learning to accelerate the discovery of next-generation electrolyte additives for Li-ion batteries. It enables end-to-end active optimization by autonomously generating molecular structures, filtering them based on critical electronic and thermodynamic criteria (such as LUMO levels and binding energies), and continuously fine-tuning the generative policy. This continuous cycle allows researchers to rationally design optimal candidate molecules for complex electrochemical interfaces.


## Table of Contents
- [Prerequisites & Platform Support](#prerequisites--platform-support)
- [Repository Structure](#repository-structure)
- [Dataset](#dataset)
- [Installation](#installation)
- [Usage](#usage)
- [Features](#features)
- [Citation](#citation)
- [License](#license)


## Prerequisites & Platform Support

### Platform Support
- **Linux**: Recommended for command-line tools and model training with GPU.
- **macOS**: Fully supported, but some command-line tools may need adaptation.
- **Windows**: Python API works well, but Linux-based commands may require adjustment.

### Requirements
- **Python**: 3.12 or later
- **CUDA**: 12.2 or later
- **PyTorch**: 2.7.0
- **Transformers**: 4.57.1
- **ASE**: 3.27.0 or later
- **RDKit**: 2025.9.3 or later
- *Other dependencies*: NumPy, Pandas, tqdm (See `astra/setup.py`)
- **Miniconda/Conda**: Highly recommended for creating virtual environment.


## Repository Structure

The repository is structured to separate the core framework (`astra/`) from the datasets (`dataset/`) and example (`examples/`) scripts.

```plaintext
astra/
├── astra/                  # Core Python package
│   ├── data/               # Data processing, loading, and SMILES permutation scripts
│   ├── model/              # PyTorch implementations of BERT, GPT based models, and Embedding tuning models
│   ├── optimize/           # Active Learning utilities, reward calculation, and policy optimization
│   ├── tasks/              # Task execution logic (training, prediction, generation, etc.)
│   ├── tokenizer/          # Custom SMILES Tokenizer and vocabulary utilities
│   ├── utils/              # General helper functions (logging, configuration, etc.)
│   ├── main_loop.py        # CLI entry point for the autonomous active learning loop (`astra_loop`)
│   ├── main_task.py        # CLI entry point for individual tasks (`astra_task`)
│   └── setup.py            # Package installation script
├── dataset/                # Initial training datasets
├── examples/               # Tutorial scripts
│   ├── cli_scripts/        # Bash (.sh) examples
│   └── python_scripts/     # Python (.py) examples
├── images/                 # Architecture figures
└── README.md               # This file
```


##  Dataset
The `dataset/` directory contains the initial training data used for pre-training the models and finetuning the downstream property predictors. All datasets are provided as compressed `.tar.gz` archives containing `.csv` files.
- **`Canonical_SMILES_under20.tar.gz`**: Canonical SMILES dataset of molecules with atom count under 20.
- **`Canonical_SMILES_under40.tar.gz`**: Canonical SMILES dataset of molecules with atom count under 40.
- **`IsolatedMolecule_FrontierOrbital.tar.gz`**: Frontier orbital energies (LUMO, HOMO) calculated for isolated molecules.
- **`QM9_FrontierOrbital.tar.gz`**: A processed subset of the standard QM9 database focusing on frontier orbital properties.
- **`SolvationStructure_Eb.tar.gz`**: Binding energies (`Eb`) evaluating the interaction strength within solvation structures.
- **`SolvationStructure_FrontierOrbital.tar.gz`**: Frontier orbital energies calculated for the solvation structures.


## Pre-trained Models (Hugging Face)
We provide pre-trained and finetuned models hosted on Hugging Face. You can easily download them or load them directly using the `transformers` library.

### 1. SMILES Generators
| Stage | Target / Task | Model Name | Link |
| :--- | :--- | :--- | :--- |
| **Initial** | CausalLM (Large-scale SMILES) | `astra-generator-initial` | [![Hugging Face](https://img.shields.io/badge/AstraGeneratorInitial-gray?style=plastic&logo=huggingface)](https://huggingface.co/wkdghdus23/astra-generator-initial) |
| **Final** | Optimized Generator (After AL) | `astra-generator-final` | [![Hugging Face](https://img.shields.io/badge/AstraGeneratorFinal-gray?style=plastic&logo=huggingface)](https://huggingface.co/wkdghdus23/astra-generator-final) |

### 2. Property Predictors
| Stage | Target / Task | Model Name | Link |
| :--- | :--- | :--- | :--- |
| **Pre-trained** | MLM (Large-scale SMILES) | `astra-bert-mlm` | [![Hugging Face](https://img.shields.io/badge/AstraBertMLM-gray?style=plastic&logo=huggingface)](https://huggingface.co/wkdghdus23/astra-bert-mlm) |
| **Initial** | LUMO / Eb (Before AL) | `astra-predictor-initial-lumo` <br> `astra-predictor-initial-eb` | [![Hugging Face](https://img.shields.io/badge/AstraPredictorInitialLumo-gray?style=plastic&logo=huggingface)](https://huggingface.co/wkdghdus23/astra-predictor-initial-lumo) <br> [![Hugging Face](https://img.shields.io/badge/AstraPredictorInitialEb-gray?style=plastic&logo=huggingface)](https://huggingface.co/wkdghdus23/astra-predictor-initial-eb) |
| **Final** | LUMO / Eb (After AL) | `astra-predictor-final-lumo` <br> `astra-predictor-final-eb` | [![Hugging Face](https://img.shields.io/badge/AstraPredictorFinalLumo-gray?style=plastic&logo=huggingface)](https://huggingface.co/wkdghdus23/astra-predictor-final-lumo) <br> [![Hugging Face](https://img.shields.io/badge/AstraPredictorFinalEb-gray?style=plastic&logo=huggingface)](https://huggingface.co/wkdghdus23/astra-predictor-final-eb) |


## Installation
### 1. Install Miniconda
If you do not have **Miniconda** installed, download it from [Miniconda Downloads](https://docs.conda.io/en/latest/miniconda.html) and follow the installation instructions for your OS.

### 2. Create and activate a virtual environment
```bash
conda create -n astra python=3.12 -y
conda activate astra
```

### 3. Clone this repository
```bash
git clone https://github.com/wkdghdus23/astra.git
cd astra
```

### 4. Install the package
```bash
pip install -e .
```
**Note:** Ensure that your GPU's CUDA version is compatible with your PyTorch installation. Check your CUDA version using nvidia-smi and PyTorch support via python -c "import torch; print(torch.version.cuda)".

### 5. Add the Python path to your environment:
   - **Step 1**. Create an activation script that sets the `PYTHONPATH` every time the environment is activated:
   ```bash
   mkdir -p $CONDA_PREFIX/etc/conda/activate.d
   echo "export PYTHONPATH=\$PYTHONPATH:$(pwd)" >> $CONDA_PREFIX/etc/conda/activate.d/env_vars.sh
   ```
   - **Step 2**. Create a deactivation script to unset `PYTHONPATH` when the environment is deactivated:
   ```bash
   mkdir -p $CONDA_PREFIX/etc/conda/deactivate.d
   echo "unset PYTHONPATH" >> $CONDA_PREFIX/etc/conda/deactivate.d/env_vars.sh
   ```
   - **Step 3**. Restart your virtual environment
   ```bash
   conda deactivate
   conda activate astra
   ```

### 6. Verify the installation:
   ```bash
   python -c "import astra; print('ASTRA package installed successfully.')"
   ```


## Usage
### Command Line Arguments
The ASTRA package provides two primary command-line interfaces: `astra_task` (for running individual modular steps) and `astra_loop` (for the fully autonomous active learning loop).

- `--task`: The specific module to run in `astra_task`. Options include:
  - `mlm`: Masked Language Modeling for BERT encoder pre-training.
  - `downstream`: Train downstream surrogate model for property prediction.
  - `embtuning`: Perform embedding tuning on a pre-trained prediction model.
  - `causallm`: Train/fine-tune the GPT-based SMILES generator.
  - `generate`: Use the GPT2 model to generate pool of SMILES.
  - `predict`: Run inference on SMILES using a trained property predictor.
  - `evaluate`: Calculate reward scores on SMILES.
- `--pretrained`: Path to a pre-trained model directory.
- `--dataset`: Path to the dataset file in `.csv` format.
- `--vocabfile`: Path to the vocabulary file used for tokenization.
- `--target`: Chemical properties to predict during regression (e.g., `--target LUMO Eb`).

### Task 1 (CLI). Train the BERT-based Models (MLM & Downstream)
   ```bash
   # 1. MLM Pre-training
   astra_task --task mlm --masking 0.15 --batchsize 256 --epochs 10 --dataset ./data.csv > mlm.log

   # 2. Downstream Fine-tuning
   astra_task --task downstream --target LUMO --batchsize 128 --epochs 10 --dataset ./data.csv --pretrained (/path/to/mlm/results/model/) > downstream.log
   ```

### Task 2 (CLI). Train the GPT2-based Models (CausalLM)
   ```bash
   astra_task --task causallm --batchsize 128 --epochs 10 --dataset ./data.csv > causallm.log
   ```

### Task 3 (Python API). Loading Generative Model and Generating SMILES
   ```python
   import torch
   import pandas as pd
   from astra.tokenizer import initial_gpt_tokenizer_with_vocabulary
   from astra.model import GPTForCausalLM
   from astra.tasks import generate, sort_generated_smiles

   device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

   # Paths (Replace with your actual paths)
   pretrained_gpt_path = "./results/generator/"
   trained_data_path = "<path/to/pretrain_dataset.csv>"
   vocab_file = "./vocab.txt"

   tokenizer = initial_gpt_tokenizer_with_vocabulary(path=vocab_file)

   trained_df = pd.read_csv(trained_data_path)
   trained_smiles_set = set(trained_df['input'].tolist())

   model = GPTForCausalLM.from_pretrained(pretrained_gpt_path)
   model.to(device)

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

   print(f"Total Generated: {len(generated_smiles)}")
   print("Generation completed")
   ```

### Task 4 (Python API). Loading Predictive Model and Predicting Properties
   ```python
   import torch
   import pandas as pd
   from astra.tokenizer import initial_bert_tokenizer_with_vocabulary
   from astra.model import BertForDownstream, EmbeddingTunedModel
   from astra.tasks import predict

   device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

   # Paths (Replace with your actual paths)
   dataset_path = "<path/to/generated_smiles.csv>"
   pretrained_model_path = "<path/to/pre-trained/model>"
   vocab_file = "./vocab.txt"

   target_name = ["LUMO"]

   tokenizer = initial_bert_tokenizer_with_vocabulary(path=vocab_file)
   df = pd.read_csv(dataset_path)


   model = BertForDownstream.from_pretrained_model(pretrained_path=pretrained_model_path,
                                                   tokenizer=tokenizer,
                                                   target_name=target_name)

   model.to(device)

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

   print(predictions)
   print("Prediction completed and saved.")
   ```

### More Examples (`examples/` directory)
For highly detailed, please refer to the **`examples/`** directory in this repository. It provides a complete 1:1 mapping of **Bash (`.sh`) scripts** and **Python (`.py`) scripts** for:
- `MLM`: Training the BERT encoder via Masked Language Modeling task
- `Downstream`: Training surrogate model for property prediction
- `EmbeddingTuning`: Training the embedding tuning block in predictor
- `CausalLM`: Training the GPT2-based generator for SMILES generation
- `Generation`: SMILES generation task
- `Prediction`: Property prediction task
- `Evaluation`: Multi-objective reward calculation
- `Loop`: Full autonomous active learning loop


## Features
- **Unified Modeling Environment**: Seamlessly integrates `BertForMLM`, `BertForDownstream`, `EmbeddingTunedModel`, and `GPTForCausalLM`.
- **Automated Discovery (Active Learning Loop)**: `astra_loop` runs an active learning sequence (Generate -> Predict -> Evaluate Reward -> Fine-tune) continuously.
- **Robust Multi-Objective Evaluation**: Scores molecules not only on desired thermodynamic properties but also on synthetic accessibility (SA score) and structural validity.
- **Easy Integration**: Comes with comprehensive CLI commands (`astra_task`, `astra_loop`) and Python APIs.
- **Hardware Acceleration**: Built-in support for Automatic Mixed Precision (AMP) and parallel data processing (`multiprocess_permutation`).


## Citation
If you use ASTRA in your research or find this tutorial helpful, please cite our work:

```bibtex
@article{jang2026discovery,
  title={Discovery of electrolyte additives using generative artificial intelligence and dual loop active learning},
  author={Jang, Ho Yeon and Kim, Jaemin and Kim, Hyun-seung and Back, Seoin},
  journal={Journal of Materials Chemistry A},
  year={2026},
  publisher={Royal Society of Chemistry},
  doi={10.1039/D6TA07521E}
}
```


## License
This project is licensed under the MIT License.
