"""
Main execution script for the ASTRA Reinforcement Learning Loop.

This script orchestrates the autonomous molecular generation process using Reinforcement Learning.
It iteratively:
1. Generates molecules using a GPT model.
2. Filters them based on predicted properties and structural constraints.
3. Fine-tunes the GPT model on the high-quality collected data.

Usage:
    python main_loop.py --pretrained_gpt_model_path ... --loops 10 ...
"""

import os
import torch
import argparse
import pandas as pd
from astra.tasks import train, generate, sort_generated_smiles
from astra.optimize import collect_SMILES, save_generated_molecules
from astra.utils import str2bool, load_pretrained_gen_model

torch.set_float32_matmul_precision('high')

def main() -> None:
    """
    Main function to run the Reinforcement Learning loop.

    Parses arguments, initializes models, and executes the iterative process of:
    Generation -> Collection -> Fine-tuning.
    """
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="ASTRA Reinforcement Learning Loop for Molecular Generation")

    # 1. Path Arguments
    path_group = parser.add_argument_group('Paths')
    path_group.add_argument('--pretrained_gpt_model_path', type=str, required=True,
                            help='Path to the pre-trained GPT model directory')
    path_group.add_argument('--pretrained_data_path_gpt', type=str, required=True,
                            help='Path to the CSV file containing pre-training data for training GPT model(for novelty check)')
    path_group.add_argument('--pretrained_data_path_lumo', type=str, default=None,
                            help='Path to the CSV file containing pre-training data for training LUMO prediction model (for diversity check)')
    path_group.add_argument('--pretrained_data_path_eb', type=str, default=None,
                            help='Path to the CSV file containing pre-training data for training Eb prediction model (for diversity check)')
    path_group.add_argument('--fo_model_path', type=str, required=True,
                            help='Path to the Frontier Orbital (LUMO) prediction model')
    path_group.add_argument('--eb_model_path', type=str, required=True,
                            help='Path to the Binding Energy (Eb) prediction model')
    path_group.add_argument('--modelsavepath', type=str, default='./results',
                            help='Directory to save fine-tuned models per loop')

    # 2. Active Learning & Generation Configuration
    al_group = parser.add_argument_group('Active Learning & Generation')
    al_group.add_argument('--loops', type=int, required=True,
                            help='Total number of active learning loops to perform')
    al_group.add_argument('--generation_size_per_loop', type=int, required=True,
                            help='Number of SMILES to generate in each loop for filtering')
    al_group.add_argument('--target_collection_size', type=int, required=True,
                            help='Target number of high-reward SMILES to collect per loop')
    al_group.add_argument('--max_length_of_smiles', type=int, default=60,
                            help='Maximum length of generated SMILES')
    al_group.add_argument('--temperature', type=float, default=1.0,
                            help='Temperature for sampling (higher = more diversity)')
    al_group.add_argument('--top_k', type=int, default=50, 
                            help='Top-k value for sampling')
    al_group.add_argument('--top_p', type=float, default=1.0, 
                            help='Top-p (nucleus) value for sampling')
    al_group.add_argument('--max_loops', type=int, default=30,
                            help='Maximum number of generation iterations')
    al_group.add_argument('--sampling', type=str2bool, default=True,
                            help='Whether to sample the new data')
    al_group.add_argument('--sampling_tol_lumo', type=int, default=400,
                            help='The final number of candidates to select for training LUMO prediction model')
    al_group.add_argument('--sampling_tol_eb', type=int, default=200,
                            help='The final number of candidates to select for training Eb prediction model')

    # 3. Reward & Property Constraints
    reward_group = parser.add_argument_group('Reward Constraints')
    reward_group.add_argument('--target_lumo_val', type=float, required=True, 
                              help='Target LUMO value (eV)')
    reward_group.add_argument('--target_eb_val', type=float, required=True,
                              help='Target Binding Energy value (eV)')
    reward_group.add_argument('--target_lumo_val_add', type=float, default=None,
                              help='Additional target LUMO value (eV)')
    reward_group.add_argument('--target_eb_val_add', type=float, default=None,
                              help='Additional target Binding Energy value (eV)')
    reward_group.add_argument('--target_num_atoms', type=int, required=True,
                              help='Target number of atoms (for size reward)')
    reward_group.add_argument('--target_sascore', type=float, required=True,
                              help='Target SA Score threshold')
    reward_group.add_argument('--tol_SMILES_reward', type=float, default=0.75, 
                              help='Threshold for SMILES-based reward (validity/uniqueness/novelty)')
    reward_group.add_argument('--tol_property_reward', type=float, default=0.2, 
                              help='Initial threshold for property-based reward')
    reward_group.add_argument('--max_property_reward', type=float, default=0.8, 
                              help='Maximum cap for property reward threshold')
    reward_group.add_argument('--res_prop_reward', type=float, default=0.2, 
                              help='Step size to increase property reward threshold every N loops')

    # 4. Training (Finetuning generator) Hyperparameters
    train_group = parser.add_argument_group('Training Hyperparameters')
    train_group.add_argument('--batch_size', type=int, default=64, 
                             help='Batch size for generation model training')
    train_group.add_argument('--epochs', type=int, default=1, 
                             help='Number of epochs for generator finetuning')
    train_group.add_argument('--max_len', type=int, default=256, 
                             help='Maximum sequence length for tokenization')
    train_group.add_argument('--lr', type=float, default=5e-5, 
                             help='Learning rate')
    train_group.add_argument('--min_lr', type=float, default=1e-6, 
                             help='Minimum learning rate for scheduler')
    train_group.add_argument('--num_permutation', type=int, default=0, 
                             help='Number of SMILES permutations for data augmentation')
    train_group.add_argument('--trainsize', type=float, default=0.9, 
                             help='Proportion of data used for training (0.0 - 1.0)')
    train_group.add_argument('--testsize', type=float, default=0.1, 
                             help='Proportion of data used for validation (0.0 - 1.0)')
    train_group.add_argument('--amp', type=str2bool, default=True, 
                             help='Use Automatic Mixed Precision (1: True, 0: False)')
    train_group.add_argument('--gpu', type=str2bool, default=True, 
                             help='Use GPU for training')
    train_group.add_argument('--num_workers', type=int, default=0, 
                             help='Number of worker threads for data loading')

    args = parser.parse_args()

    # Set device
    device = torch.device("cuda" if args.gpu and torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load initial trained SMILES set
    trained_smiles_set = set(pd.read_csv(args.pretrained_data_path_gpt)['input'].tolist())

    tol_property_reward = args.tol_property_reward
    pretrained_gpt_model_path = args.pretrained_gpt_model_path
    temperature = args.temperature

    # Copy vocabulary files to the current working directory for tokenizer usage
    os.system(f"cp {pretrained_gpt_model_path}/../../vocab.* .")
    os.system(f"cp {pretrained_gpt_model_path}/../../merges.txt .")

    # Start the Reinforcement Learning Loop
    res = int(args.loops/5)

    for loop in range(args.loops):
        print(f"\n========= Starting Loop {loop+1}/{args.loops} =========")
        
        # Update property reward threshold periodically
        if (loop + 1) % res == 1 and (loop + 1) != 1:
            if tol_property_reward < args.max_property_reward:
                tol_property_reward += args.res_prop_reward
                print(f"Updated Property Reward Threshold: {tol_property_reward:.4f}")

        # 1. Collect Data (Generation & Filtering)
        # Generate a batch of SMILES, validate them, and filter based on the current reward thresholds
        collected_smiles = collect_SMILES(pretrained_gpt_model_path=pretrained_gpt_model_path,
                trained_smiles_set=trained_smiles_set,
                generation_size_per_loop=args.generation_size_per_loop,
                batch_size=args.batch_size,
                fo_model_path=args.fo_model_path,
                eb_model_path=args.eb_model_path,
                target_lumo_val=args.target_lumo_val,
                target_eb_val=args.target_eb_val,
                target_lumo_val_add=args.target_lumo_val_add,
                target_eb_val_add=args.target_eb_val_add,
                target_num_atoms=args.target_num_atoms,
                target_sascore=args.target_sascore,
                target_collection_size=args.target_collection_size,
                tol_property_reward=tol_property_reward,
                tol_SMILES_reward=args.tol_SMILES_reward,
                temperature=temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                max_loops=args.max_loops,
                num_workers=args.num_workers)

        if not collected_smiles:
            print("No valid SMILES collected. Skipping this loop.")
            continue

        # 2. Load Model & Tokenizer
        gpt_model, gpt_tokenizer = load_pretrained_gen_model(pretrained_gpt_model_path, freeze=False)

        # 3. Fine-tuning
        # Fine-tune the GPT model on the newly collected high-quality SMILES
        final_model_savepath = os.path.join(args.modelsavepath, f"loop{str(loop+1).zfill(2)}")
        
        # Prepare Data for Training
        df = pd.DataFrame({'input': collected_smiles})
        
        # vocab path handling (Assuming standard structure, adjust if needed)
        vocab_path = f"{pretrained_gpt_model_path}/../../vocab.txt"

        train(task_type='causallm',
              model=gpt_model,
              batch_size=args.batch_size,
              epochs=args.epochs,
              vocab_file=vocab_path,
              tokenizer=gpt_tokenizer,
              max_len=args.max_len,
              lr=args.lr,
              num_permutation=args.num_permutation,
              min_lr=args.min_lr,
              mask_ratio=0.0,
              target_name=None,
              modelsavepath=final_model_savepath,
              df=df,
              trainsize=args.trainsize,
              testsize=args.testsize,
              num_workers=args.num_workers,
              device=device,
              amp=args.amp)

        # Update for next loop
        pretrained_gpt_model_path = final_model_savepath
        trained_smiles_set.update(collected_smiles)

        # Save cumulative training set for record
        trained_df = pd.DataFrame(list(trained_smiles_set), columns=['input'])
        trained_df.to_csv(os.path.join(final_model_savepath, "TrainingSet.csv"), index=False)

    if args.sampling:
        # ==============================================================================
        # 1. Load Training Data History (for Novelty Calculation)
        # ==============================================================================
        # Load the training datasets for both LUMO and Binding Energy (Eb) models.
        # These are used to calculate 'External Diversity' (Novelty), ensuring that
        # the newly sampled molecules are structurally different from the training data.
        trained_smiles_lumo=pd.read_csv(args.pretrained_data_path_lumo)['input'].tolist()
        trained_smiles_eb=pd.read_csv(args.pretrained_data_path_eb)['input'].tolist()

        # ==============================================================================
        # 2. Load Generative Model & Generate Common Pool
        # ==============================================================================
        # Load the fine-tuned GPT-2 generative model and tokenizer once.
        print(f"Loading Generative Model from {pretrained_gpt_model_path} ...")
        final_model, final_tokenizer = load_pretrained_gen_model(pretrained_gpt_model_path)

        # Generate a large, shared pool of candidate molecules.
        # This improves efficiency by performing the computationally expensive generation step 
        # only once, then reusing the pool for multiple sampling tasks.
        print(f"Generating {args.generation_size_per_loop} candidate molecules ...")
        generated_smiles_final = generate(model=final_model,
                                          tokenizer=final_tokenizer,
                                          generation_size=args.generation_size_per_loop,
                                          temperature=args.temperature,
                                          batch_size=args.batch_size,
                                          device=device)

        valid_smiles, unique_smiles, novel_smiles = sort_generated_smiles(generated_smiles=generated_smiles_final, trained_smiles_set=trained_smiles_set)
        print(f"Validity: {len(valid_smiles)/len(generated_smiles_final):.3f} / Uniqueness: {len(unique_smiles)/len(valid_smiles):.3f} / Novelty: {len(novel_smiles)/len(unique_smiles):.3f}")

        # ==============================================================================
        # 3. Task 1: Sampling for LUMO Dataset
        # ==============================================================================
        # Filter the common pool specifically for the LUMO regression model.
        # It prioritizes candidates with target LUMO values and high novelty against 'trained_smiles_lumo'.
        save_generated_molecules(generated_smiles=unique_smiles,
                                 fo_model_path=args.fo_model_path,
                                 eb_model_path=args.eb_model_path,
                                 trained_smile_reg_model=trained_smiles_lumo,
                                 target_num_atoms=args.target_num_atoms,
                                 target_sascore=args.target_sascore,
                                 target_lumo_val=args.target_lumo_val,
                                 target_eb_val=args.target_eb_val,
                                 target_lumo_val_add=args.target_lumo_val_add,
                                 target_eb_val_add=args.target_eb_val_add,
                                 batch_size=args.batch_size,
                                 num_workers=args.num_workers,
                                 reward_tol=args.target_collection_size,
                                 sampling_tol=args.sampling_tol_lumo,
                                 sample_save_path='./sampled_results_lumo/',
                                 device=device)

        # ==============================================================================
        # 4. Task 2: Sampling for Binding Energy (Eb) Dataset
        # ==============================================================================
        # Filter the same common pool for the Binding Energy regression model.
        # It prioritizes candidates with target Eb values and high novelty against 'trained_smiles_eb'.
        save_generated_molecules(generated_smiles=unique_smiles,
                                 fo_model_path=args.fo_model_path,
                                 eb_model_path=args.eb_model_path,
                                 trained_smile_reg_model=trained_smiles_eb,
                                 target_num_atoms=args.target_num_atoms,
                                 target_sascore=args.target_sascore,
                                 target_lumo_val=args.target_lumo_val,
                                 target_eb_val=args.target_eb_val,
                                 target_lumo_val_add=args.target_lumo_val_add,
                                 target_eb_val_add=args.target_eb_val_add,
                                 batch_size=args.batch_size,
                                 num_workers=args.num_workers,
                                 reward_tol=args.target_collection_size,
                                 sampling_tol=args.sampling_tol_eb,
                                 sample_save_path='./sampled_results_eb/',
                                 device=device)



if __name__ == "__main__":
    main()
