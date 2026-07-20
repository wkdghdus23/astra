"""
Unified entry point for ASTRA tasks.

This script manages various molecular processing tasks including:
- MLM: Pre-training using Masked Language Modeling
- Downstream: Training regression models for property prediction
- EmbTuning: Fine-tuning embedding layers
- Predict: Predicting properties for new molecules
- CausalLM: Training generative models (GPT)
- Generate: Generating new SMILES strings
- Evaluate: Evaluate Reward for generated SMILES

Usage:
    python main_task.py --task mlm --dataset data.csv ...
    python main_task.py --task predict --pretrained models/bert ...
"""

import os
import torch
import argparse
import pandas as pd
from astra.tokenizer import initial_bert_tokenizer_with_vocabulary, initial_gpt_tokenizer_with_vocabulary
from astra.model import create_model
from astra.tasks import train, predict, generate, sort_generated_smiles, evaluate_reward
from astra.utils import set_seed, get_savepath, save_pretrained_path, str2bool, validate_arguments

torch.set_float32_matmul_precision('high')

def main() -> None:
    """
    Main function for executing ASTRA tasks.

    Parses command-line arguments to select usage mode (training, prediction, generation),
    configures models and data loaders, and dispatches execution to the appropriate task function.
    """
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Unified ASTRA Training, Prediction and Generation")

    # 1. Task Selection (Main Group)
    task_group = parser.add_argument_group('Task Selection')
    task_group.add_argument('--task', type=str, required=True,
                            choices=['mlm', 'downstream', 'embtuning', 'predict', 'causallm', 'generate', 'evaluate'],
                            help='Task to perform: mlm, downstream, embtuning, predict, causallm, generate, evaluate')

    # 2. Data Configuration
    data_group = parser.add_argument_group('Data Configuration')
    data_group.add_argument('--dataset', type=str, default='None',
                            help='Path to the dataset in CSV format')
    data_group.add_argument('--vocabfile', type=str, default='./vocab.txt',
                            help='Path to the vocabulary file')
    data_group.add_argument('--target', nargs='+', default=None,
                            help='List of target columns for downstream/prediction tasks')

    # 3. Model Configuration
    model_group = parser.add_argument_group('Model Configuration')
    model_group.add_argument('--pretrained', type=str, default='None',
                            help='Path to pre-trained model directory')
    model_group.add_argument('--trainedFC', type=str2bool, default=False,
                            help='Whether to load pre-trained FC layer weights')
    model_group.add_argument('--embtuningmodel', type=str2bool, default=False,
                            help='Whether to use an embedding-tuned model for prediction')

    # 4. Training Hyperparameters
    train_group = parser.add_argument_group('Training Hyperparameters')
    train_group.add_argument('--epochs', type=int, default=10, 
                             help='Number of training epochs')
    train_group.add_argument('--batchsize', type=int, default=32, 
                             help='Batch size for task')
    train_group.add_argument('--lr', type=float, default=1e-4, 
                             help='Learning rate')
    train_group.add_argument('--min_lr', type=float, default=1e-6, 
                             help='Minimum learning rate for scheduler')
    train_group.add_argument('--max_len', type=int, default=256, 
                             help='Maximum sequence length')
    train_group.add_argument('--masking', type=float, default=0.15, 
                             help='Masking ratio for MLM task')
    train_group.add_argument('--num_permutation', type=int, default=0, 
                             help='Number of SMILES permutations for augmentation')

    # 5. Generation Parameters
    gen_group = parser.add_argument_group('Generation Configuration')
    gen_group.add_argument('--pretrained_data_path_gpt', type=str, default=False,
                           help='Path to the CSV file containing pre-training data for training GPT model(for novelty check)')
    gen_group.add_argument('--generation_size', type=int, default=1000, 
                           help='Total number of SMILES to generate')
    gen_group.add_argument('--max_length_of_smiles', type=int, default=60, 
                           help='Maximum length of generated SMILES')
    gen_group.add_argument('--temperature', type=float, default=1.0, 
                           help='Sampling temperature (higher = more diversity)')
    gen_group.add_argument('--top_k', type=int, default=50, 
                           help='Top-k value for sampling')
    gen_group.add_argument('--top_p', type=float, default=1.0, 
                           help='Top-p (nucleus) value for sampling')

    # 6. Reward Evaluation Parameters
    reward_group = parser.add_argument_group('Reward Evaluation Configuration')

    reward_group.add_argument('--valid_smiles_path', type=str, default=None,
                              help='Path to the CSV file containing validated SMILES strings')
    reward_group.add_argument('--novel_smiles_path', type=str, default=None,
                              help='Path to the CSV file containing novel SMILES strings')
    reward_group.add_argument('--lumo_pred_path', type=str, default=None,
                              help='Path to the CSV file containing predicted LUMO values')
    reward_group.add_argument('--eb_pred_path', type=str, default=None,
                              help='Path to the CSV file containing predicted Binding Energy (Eb) values')
    reward_group.add_argument('--target_lumo_val', type=float, default=None,
                              help='Target LUMO value (eV)')
    reward_group.add_argument('--target_eb_val', type=float, default=None,
                              help='Target Binding Energy value (eV)')
    reward_group.add_argument('--target_lumo_val_add', type=float, default=None,
                              help='Additional target LUMO value (eV)')
    reward_group.add_argument('--target_eb_val_add', type=float, default=None,
                              help='Additional target Binding Energy value (eV)')
    reward_group.add_argument('--target_num_atoms', type=int, default=None,
                              help='Target number of atoms (for size reward)')
    reward_group.add_argument('--target_sascore', type=float, default=None,
                              help='Target SA Score threshold')

    # 7. Data Split Settings
    split_group = parser.add_argument_group('Data Split Settings')
    split_group.add_argument('--trainsize', type=float, default=0.8, 
                             help='Ratio of data used for training (0.0 - 1.0)')
    split_group.add_argument('--testsize', type=float, default=0.1, 
                             help='Ratio of data used for testing (0.0 - 1.0)')

    # 8. System & Output Settings
    sys_group = parser.add_argument_group('System & Output')
    sys_group.add_argument('--seed', type=int, default=42, 
                           help='Random seed for reproducibility')
    sys_group.add_argument('--num_workers', type=int, default=0, 
                           help='Number of workers for DataLoader and SMILES permutation')
    sys_group.add_argument('--gpu', type=str2bool, default=True, 
                           help='Use GPU for computation')
    sys_group.add_argument('--amp', type=str2bool, default=True, 
                           help='Use Automatic Mixed Precision (AMP)')
    sys_group.add_argument('--savepath', type=str, default='./results', 
                           help='Directory path to save results')

    args = parser.parse_args()

    # Validate arguments
    validate_arguments(args)

    # Set seed
    set_seed(args.seed)
    
    # Set device
    device = torch.device("cuda" if args.gpu and torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load Data
    df = None
    if args.task not in ['generate', 'evaluate']:
        df = pd.read_csv(args.dataset)

    if args.task in ['causallm', 'generate']:
        tokenizer = initial_gpt_tokenizer_with_vocabulary(path=args.vocabfile)
    else:
        tokenizer = initial_bert_tokenizer_with_vocabulary(path=args.vocabfile)

    # Create Model
    model = None
    if args.task != 'evaluate':
        model = create_model(args, tokenizer, args.target, args.pretrained)

    # Execute Task based on the selected mode
    if args.task in ['mlm', 'downstream', 'embtuning', 'causallm']:
        savepath = get_savepath(args)
        # Train model (Pre-training or Fine-tuning)
        train(task_type=args.task,
              model=model,
              batch_size=args.batchsize,
              epochs=args.epochs,
              vocab_file=args.vocabfile,
              tokenizer=tokenizer,
              max_len=args.max_len,
              lr=args.lr,
              num_permutation=args.num_permutation,
              min_lr=args.min_lr,
              mask_ratio=args.masking,
              target_name=args.target,
              modelsavepath=savepath,
              df=df,
              trainsize=args.trainsize,
              testsize=args.testsize,
              num_workers=args.num_workers,
              device=device,
              amp=args.amp)
        
        if args.pretrained != 'None':
            save_pretrained_path(savepath, args.pretrained)

    elif args.task == 'predict':
        # Predict properties using a trained regression model
        predicted = predict(model=model,
                            input_df=df,
                            vocab_file=args.vocabfile,
                            tokenizer=tokenizer,
                            max_len=args.max_len,
                            batch_size=args.batchsize,
                            target_name=args.target,
                            num_workers=args.num_workers,
                            device=device)

        for target in args.target:
            df[f"pred_{target}"] = predicted[target].cpu().numpy()

        df.drop(df.filter(regex='Unnamed').columns, axis=1, inplace=True)
        df.to_csv('./Prediction_results.csv')

    elif args.task == 'generate':
        # Load initial trained SMILES set
        trained_smiles_set = set(pd.read_csv(args.pretrained_data_path_gpt)['input'].tolist())

        # Generate new SMILES strings using a trained generative model
        generated_smiles = generate(model=model,
                                    tokenizer=tokenizer,
                                    generation_size=args.generation_size,
                                    batch_size=args.batchsize,
                                    max_length_of_smiles=args.max_length_of_smiles,
                                    temperature=args.temperature,
                                    top_k=args.top_k,
                                    top_p=args.top_p,
                                    device=device)

        valid_smiles, unique_smiles, novel_smiles = sort_generated_smiles(generated_smiles=generated_smiles, trained_smiles_set=trained_smiles_set)
        print(f"Validity: {len(valid_smiles)/len(generated_smiles):.3f} / Uniqueness: {len(unique_smiles)/len(valid_smiles):.3f} / Novelty: {len(novel_smiles)/len(unique_smiles):.3f}")

        gen_df = pd.DataFrame({'input': generated_smiles})
        gen_df.to_csv('./Generated_SMILES.csv')

        val_df = pd.DataFrame({'input': valid_smiles})
        val_df.to_csv('./Valid_SMILES.csv')

        uni_df = pd.DataFrame({'input': unique_smiles})
        uni_df.to_csv('./Unique_SMILES.csv')

        nov_df = pd.DataFrame({'input': novel_smiles})
        nov_df.to_csv('./Novel_SMILES.csv')

    elif args.task == 'evaluate':
        valid_smiles = pd.read_csv(args.valid_smiles_path, index_col=0)['input'].tolist()
        novel_smiles = pd.read_csv(args.novel_smiles_path, index_col=0)['input'].tolist()
        predicted_lumo = torch.tensor(pd.read_csv(args.lumo_pred_path, index_col=0)['pred_LUMO'].tolist())
        predicted_eb = torch.tensor(pd.read_csv(args.eb_pred_path, index_col=0)['pred_Eb'].tolist())

        evaluate_df = evaluate_reward(valid_smiles=valid_smiles, 
                                      novel_smiles=novel_smiles, 
                                      predicted_lumo=predicted_lumo, 
                                      predicted_eb=predicted_eb, 
                                      target_lumo_val=args.target_lumo_val, 
                                      target_eb_val=args.target_eb_val, 
                                      target_lumo_val_add=args.target_lumo_val_add, 
                                      target_eb_val_add=args.target_eb_val_add, 
                                      target_num_atoms=args.target_num_atoms, 
                                      target_sascore=args.target_sascore)

        evaluate_df.to_csv('./Evaluation_results.csv')

if __name__ == "__main__":
    main()
