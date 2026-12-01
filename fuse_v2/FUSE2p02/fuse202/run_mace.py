from ase.io import read, write
from ase.optimize import FIRE, BFGSLineSearch, BFGS
import spglib
from ase import Atoms
from mace.calculators import MACECalculator
import glob
import torch
import os

# Global cache for MACE calculator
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


def run_mace(atoms, n_opts=2, rel=None, relaxer_opts={
    'fmax': [0.1, 0.05],
    'steps': [250, 750]
    },
    opt_class=['FIRE', 'BFGSLineSearch'],
    mode='relax',
    opt_device='cuda',
    use_spglib=True,
    mace_model_path=None
    ):
    """
    Run MACE calculation on an ASE atoms object.
    
    Parameters:
    -----------
    atoms : ase.Atoms
        Structure to optimize
    n_opts : int
        Number of optimization stages
    rel : None
        Kept for compatibility, not used for MACE
    relaxer_opts : dict
        Options for relaxation (fmax, steps)
    opt_class : list
        List of optimizer classes to use
    mode : str
        'relax' or 'single'
    opt_device : str
        Device to use ('cuda' or 'cpu')
    use_spglib : bool
        Whether to standardize cell with spglib
    mace_model_path : str or None
        Path to MACE model
    
    Returns:
    --------
    atoms : ase.Atoms
        Optimized structure
    energy : float
        Final energy
    converged : bool
        Whether optimization converged
    """
    
    # First do a quick test to make sure that there are no isolated atoms (> 6 angstroms from their nearest neighbour)
    for i in range(len(atoms)):
        j = list(range(len(atoms)))
        j.remove(i)
        distances = atoms.get_distances(i, j, mic=True)
        if min(distances) > 6.0:
            converged = False
            energy = 1.e20
            print(f"Isolated atom detected: min distance = {min(distances)}")
            return atoms, energy, converged
    
    # Get cached calculator
    try:
        calc = get_mace_calculator(device=opt_device, mace_model_path=mace_model_path)
        atoms.calc = calc
    except Exception as e:
        print(f"Failed to get MACE calculator: {e}")
        converged = False
        energy = 1.e20
        return atoms, energy, converged
    
    if mode == 'relax':
        try:
            for i in range(n_opts):
                # Map optimizer class names to ASE optimizer classes
                if opt_class[i] == 'FIRE':
                    optimizer = FIRE(atoms, logfile=None)
                elif opt_class[i] == 'BFGSLineSearch':
                    optimizer = BFGSLineSearch(atoms, logfile=None)
                elif opt_class[i] == 'BFGS':
                    optimizer = BFGS(atoms, logfile=None)
                else:
                    raise ValueError(f"Unknown optimizer: {opt_class[i]}")
                
                print(f"Optimization step {i+1}/{n_opts}: {opt_class[i]}, fmax={relaxer_opts['fmax'][i]}, max_steps={relaxer_opts['steps'][i]}")
                
                # Run optimization
                optimizer.run(fmax=relaxer_opts['fmax'][i], steps=relaxer_opts['steps'][i])
            
            # Get final energy and forces
            energy = atoms.get_potential_energy()
            forces = atoms.get_forces()
            max_force = abs(forces.max())
            
            print(f"Final: E={energy:.6f} eV, F_max={max_force:.6f} eV/Å")
            
            # Check convergence based on maximum force
            if max_force <= relaxer_opts['fmax'][-1]:
                converged = True
                print("Converged")
            else:
                converged = False
                print(f"Not converged (F_max={max_force:.6f} > {relaxer_opts['fmax'][-1]})")
            
            # Standardize cell with spglib if requested
            if use_spglib:
                try:
                    lattice, positions, numbers = spglib.standardize_cell(atoms, symprec=1.e-5)
                    temp2 = Atoms(numbers=numbers, pbc=True)
                    temp2.cell = lattice
                    temp2.set_scaled_positions(positions)
                    atoms = temp2.copy()
                    # Re-attach calculator and recalculate energy
                    atoms.calc = calc
                    energy = atoms.get_potential_energy()
                    print("Structure standardized with spglib")
                except Exception as e:
                    print(f"spglib standardization failed: {e}")
                    pass
        
        except Exception as e:
            print(f"Relaxation failed: {e}")
            import traceback
            traceback.print_exc()
            converged = False
            energy = 1.e20
    
    elif mode == 'single':
        try:
            energy = atoms.get_potential_energy()
            converged = True
            print(f"Single point: E={energy:.6f} eV")
        except Exception as e:
            print(f"Single point calculation failed: {e}")
            import traceback
            traceback.print_exc()
            converged = False
            energy = 1.e20
    
    return atoms, energy, converged


def clear_mace_cache():
    """Clear the MACE calculator cache to free memory."""
    global _MACE_CALCULATOR_CACHE
    _MACE_CALCULATOR_CACHE.clear()
    print("MACE calculator cache cleared")


# Example usage:
if __name__ == "__main__":
    atoms = read("structure.cif")
    atoms, energy, converged = run_mace(atoms, opt_device='cpu')
    print(f"Energy: {energy}, Converged: {converged}")
    write("optimized.cif", atoms)