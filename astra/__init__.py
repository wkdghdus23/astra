"""
ASTRA: Autonomous SMILES-based Transformer for Reinforcement learning and Augmentation.

ASTRA is a unified, state-of-the-art Python framework designed for molecular generation,
property prediction, and active optimization. It leverages Transformer-based language
models (BERT for representation learning, GPT for generative modeling) and Reinforcement 
Learning (RL) to autonomously discover novel molecular structures with targeted chemical properties.

Architectural Overview:
-----------------------
The framework is designed in a highly modular fashion to support end-to-end active learning loops:

1. `astra.model` (Core Architectures & Rewards)
    - Implements HuggingFace-compatible wrappers for Chemical Language Models.
    - Features BERT-based models (`BertForMLM`, `BertForDownstream`, `EmbeddingTunedModel`) 
      for property prediction and masked language modeling.
    - Features GPT-based models (`GPTForCausalLM`) for de novo molecular generation.
    - Implements complex multi-objective Reward functions (`SMILES_Rewards`, `Property_Rewards`)
      evaluating validity, novelty, synthesizability (SA score), and quantum chemical properties.

2. `astra.tasks` (Execution Pipelines)
    - Provides high-level execution pipelines for all supported learning modes:
        - Training: MLM pre-training, downstream property regression, and embedding bias tuning.
        - Generation: Auto-regressive SMILES generation with temperature scaling.
        - Evaluation: Validating generated molecules and calculating structural/property rewards.
        - Prediction: High-throughput batch inference for downstream properties.

3. `astra.optimize` (Active Learning & RL Engine)
    - Houses the reinforcement learning utilities essential for the autonomous generation loop.
    - `collect_SMILES`: Iteratively generates and filters SMILES based on reward thresholds
      to construct high-quality, task-specific fine-tuning datasets.
    - `sampler.py`: Balances exploitation (high reward) and exploration (external diversity 
      via Tanimoto similarity) to select the most optimal molecular candidates.

4. `astra.data` & `astra.tokenizer` (Data Engineering)
    - Customized `MyDataLoader` and PyTorch Datasets tailored for SMILES string processing.
    - Includes advanced data augmentation techniques (`multiprocess_permutation`) to generate 
      non-canonical SMILES, enriching the training data and improving model robustness.
    - Employs robust regex-based tokenization (`SMItokenizer`) optimized for chemical semantics.

Execution Entry Points:
-----------------------
ASTRA can be operated via two primary command-line scripts located in the root directory:
- `main_task.py`: A unified CLI for running individual, modular tasks (e.g., pre-training, 
  regression, single-shot generation).
- `main_loop.py`: The autonomous RL pipeline that seamlessly integrates generation, property 
  filtering, and continuous GPT fine-tuning in a closed loop to navigate the chemical space.

Example Usage:
--------------
    >>> from astra.model import GPTForCausalLM
    >>> from astra.tokenizer import initial_gpt_tokenizer_with_vocabulary
    >>> from astra.tasks import generate
    >>> 
    >>> tokenizer = initial_gpt_tokenizer_with_vocabulary("vocab.txt")
    >>> model = GPTForCausalLM.from_pretrained("my_pretrained_dir", tokenizer=tokenizer)
    >>> smiles_list = generate(model, tokenizer, generation_size=100, temperature=1.0)
"""

__version__ = "1.0.0"
