"""
Geometry utility functions.

This module provides essential utilities for molecular geometry processing,
specifically focusing on converting 1D SMILES representations into 
optimized 3D structures suitable for simulation inputs.

Key Functions:
1. smiles2structures: Generates optimized 3D conformers from SMILES strings
"""

from typing import Optional
from ase.atoms import Atoms
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolTransforms

# Disable RDKit logging to prevent cluttering the output
RDLogger.DisableLog('rdApp.*')

def smiles2structures(smiles: str, 
                      num_confs: int = 7, 
                      mmff_variant: str = 'MMFF94s',
                      seed: int = 42) -> Optional[Atoms]:
    """
    Generates optimized 3D atomic structures from SMILES strings.

    Args:
        smiles (str): SMILES string representation of the molecule.
        num_confs (int): Number of conformers to generate for optimization (default: 7).
        mmff_variant (str): MMFF force field variant for energy minimization (default: 'MMFF94s').
        seed (int): Random seed for reproducible conformer generation (default: 42).

    Returns:
        Optional[Atoms]: Optimized 3D ASE Atoms object, or None if generation fails.

    Note:
        - Uses RDKit's ETKDG algorithm for initial conformer embedding
        - Performs MMFF energy optimization to find the most stable conformer
        - Returns None if invalid SMILES is provided or embedding fails
    """
    # Create RDKit molecule object from SMILES string
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    # Add hydrogen atoms which are essential for accurate 3D geometry generation
    mol = Chem.AddHs(mol)
    
    # Set up embedding parameters with random seed for reproducibility
    params = AllChem.ETKDG()
    params.randomSeed = seed

    # Generate multiple 3D conformers to explore conformational space
    conformers = AllChem.EmbedMultipleConfs(mol, numConfs=num_confs, params=params)
    if not conformers:
        return None
        
    # Optimize geometry of all conformers using Molecular Mechanics Force Field (MMFF)
    AllChem.MMFFOptimizeMoleculeConfs(mol, mmffVariant=mmff_variant)
    ff_props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant=mmff_variant)
    
    if ff_props is None:
        return None
    
    # Calculate energy for each conformer to identify the most stable structure
    energies = []
    for conf_id in conformers:
        ff = AllChem.MMFFGetMoleculeForceField(mol, ff_props, confId=conf_id)
        if ff:
            energies.append((conf_id, ff.CalcEnergy()))
            
    if not energies:
        return None
    
    # Select the conformer with the lowest energy
    best_conf_id = min(energies, key=lambda x: x[1])[0]
    
    # Canonicalize the best conformer to ensure standard orientation
    rdMolTransforms.CanonicalizeConformer(mol.GetConformer(best_conf_id))
    conf = mol.GetConformer(best_conf_id)
    
    # Extract atom symbols and 3D coordinates for ASE Atoms creation
    symbols = []
    coords = []
    for i, atom in enumerate(mol.GetAtoms()):
        pos = conf.GetAtomPosition(i)
        symbols.append(atom.GetSymbol())
        coords.append([pos.x, pos.y, pos.z])
    
    # Create and return the final ASE Atoms object
    atoms = Atoms(symbols=symbols, positions=coords)
    
    return atoms
