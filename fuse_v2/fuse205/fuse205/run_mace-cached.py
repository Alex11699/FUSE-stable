import ase
from mace.calculators import MACECalculator
import os
import glob
from ase.io import *
import spglib

import sys
import time
import pandas
import statistics
import pickle

from ase.visualize import *
from ase.filters import FrechetCellFilter

from ase.optimize import BFGS
from ase.optimize import FIRE

from ase.io import Trajectory
from ase.io import read, write
from ase import Atoms

import torch


# Global calculator cache
_MACE_CALCULATOR_CACHE = {}

def get_mace_calculator(device='cuda', mace_model_path=None, force_reload=False):
    """
    Get or create a MACE calculator with caching to avoid reloading the model.
    
    Parameters:
    -----------
    device : str
        Device to use ('cuda' or 'cpu')
    mace_model_path : str or None
        Path to MACE model file
    force_reload : bool
        If True, force reloading the model even if cached
    
    Returns:
    --------
    calc : MACECalculator
        Cached or newly created MACE calculator
    """
    global _MACE_CALCULATOR_CACHE
    
    # Determine device
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA requested but not available, falling back to CPU")
        device = 'cpu'
    
    # Find model path if not provided
    if mace_model_path is None:
        model_search_paths = [
            '/home/m/msrbzq/mace_models/*.model',
            './mace_models/*.model',
            '*.model'
        ]
        
        mace_model_path = None
        for search_path in model_search_paths:
            models = glob.glob(search_path)
            if models:
                mace_model_path = models[0]
                break
        
        if mace_model_path is None:
            print("No local MACE model found, attempting to use default MACE-MP model")
            mace_model_path = "medium"
    
    # Create cache key
    cache_key = f"{mace_model_path}_{device}"
    
    # Check if calculator is already cached
    if cache_key in _MACE_CALCULATOR_CACHE and not force_reload:
        print(f"Using cached MACE calculator (device: {device})")
        return _MACE_CALCULATOR_CACHE[cache_key]
    
    # Create new calculator
    print(f"Loading MACE model: {mace_model_path}")
    print(f"Device: {device}")
    
    cueq = (device == "cuda")
    if device == "cuda":
        print(f"cuEQ acceleration: {'enabled' if cueq else 'disabled'}")
    
    try:
        # Suppress the weights_only warning by setting the environment variable
        #os.environ['TORCH_FORCE_WEIGHTS_ONLY_LOAD'] = '0'
        
        calc = MACECalculator(
            model_paths=mace_model_path, 
            device=device, 
            default_dtype="float64",
            cueq=cueq
        )
        
        # Cache the calculator
        _MACE_CALCULATOR_CACHE[cache_key] = calc
        print(f"MACE calculator loaded and cached successfully")
        
        return calc
        
    except Exception as e:
        print(f"Failed to initialize MACE calculator: {e}")
        raise


def run_mace(atoms):
    """
    Relax atomic structure using MACE calculator.
    
    Args:
        atoms: ASE Atoms object
        use_spglib: Whether to standardize with spglib (default: True)
    
    Returns:
        tuple: (atoms, energy, converged)
    """
    ftol = 0.05
    
    try:	
        lattice, positions, numbers = spglib.standardize_cell(atoms, symprec=1.e-5)
        temp2 = Atoms(numbers=numbers, pbc=True)
        temp2.cell = lattice
        temp2.set_scaled_positions(positions)
        atoms = temp2.copy()
    except:
        pass

    # Get the cached calculator
    calc = get_mace_calculator()
    atoms.calc = calc
    
    # First relaxation with FIRE
    ecf = FrechetCellFilter(atoms)
    qn = FIRE(ecf)
    traj = Trajectory("relax.traj", "w", atoms)
    qn.attach(traj)
    qn.run(fmax=0.1, steps=500)
    
    # Check forces after first relaxation
    forces = atoms.get_forces()
    if abs(forces.max()) >= 0.5:
        converged = False
        energy = atoms.get_potential_energy()
        return atoms, energy, converged

    try:	
        lattice, positions, numbers = spglib.standardize_cell(atoms, symprec=1.e-5)
        temp2 = Atoms(numbers=numbers, pbc=True)
        temp2.cell = lattice
        temp2.set_scaled_positions(positions)
        atoms = temp2.copy()
        atoms.calc = calc  # Reassign calculator after creating new atoms
    except:
        pass

    # Final relaxation with BFGS
    ecf = FrechetCellFilter(atoms)
    qn = BFGS(ecf)
    traj = Trajectory("relax.traj", "w", atoms)
    qn.attach(traj)
    qn.run(fmax=ftol, steps=500)
    
    # Get final energy and check convergence
    energy = atoms.get_potential_energy()
    
    forces = atoms.get_forces()
    if abs(forces.max()) <= ftol * 1.2:
        converged = True
    else:
        converged = False
    
    return atoms, energy, converged

def clear_mace_cache():
    """Clear the MACE calculator cache to free memory."""
    global _MACE_CALCULATOR_CACHE
    _MACE_CALCULATOR_CACHE.clear()
    print("MACE calculator cache cleared")