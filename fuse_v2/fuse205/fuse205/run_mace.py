#from sevenn.sevennet_calculator import SevenNetCalculator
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

#from ase.io import read,write
from ase.visualize import *
from ase.filters import ExpCellFilter
from ase.filters import FrechetCellFilter

from ase.optimize import QuasiNewton
from ase.optimize import BFGS
from ase.optimize import MDMin
from ase.optimize import FIRE
from ase.md.langevin import Langevin

from ase.io import Trajectory

#check=os.environ['orb']

#calc=SevenNetCalculator(check)

device="cuda" # or device="cuda"
cueq = (device == "cuda")
if device == "cuda":
    print(f"cuEQ acceleration: {'enabled' if cueq else 'disabled'}")

# Model selection: set os.environ['MACE_MODEL'] (path to a .model file) in the input file.
# Fallback (original behaviour): first match of ~/mace_models/*omat*.model
MACE_model_path = os.environ.get('MACE_MODEL')
if MACE_model_path is None:
	MACE_model_paths = sorted(glob.glob(os.path.expanduser('~/mace_models/*omat*.model')))
	if not MACE_model_paths:
		raise FileNotFoundError("No MACE model found: set os.environ['MACE_MODEL'] in the input file, "
		                        "or put an *omat*.model file in ~/mace_models/")
	MACE_model_path = MACE_model_paths[0]
elif not os.path.isfile(MACE_model_path):
	raise FileNotFoundError(f"MACE_MODEL is set but the file does not exist: {MACE_model_path}")
# Collapse guard: a relaxed structure with any two atoms closer than this (Angstrom) is treated as a
# failed relaxation (energy 1e20). Default 1.0 A: shorter than any real bond between the elements FUSE is
# used for here (O-O in O2 is 1.21 A, cation-O >~1.8 A), so it only removes model failures and does not
# filter chemistry. (A MACE collapse seen in Dec 2026 had O-O at 1.01 A, ~1 eV/atom too low; with 1.0 A
# such a case is caught afterwards by fuse_bh_curves.py / the hull's --pin warnings, not here.)
# Superoxide/peroxide-like O-O pairs (1.0-1.6 A) are kept but noted in the output ('Relax note').
# Set os.environ['FUSE_MIN_DIST'] in the input file to change it, or '0' to switch it off; systems with
# hydrogen need it lower or off (O-H is 0.96 A).
# relax.traj (every optimiser step) costs ~4% of FUSE's time on GPFS and is rarely looked at;
# set os.environ['FUSE_WRITE_TRAJ'] = '1' in the input file to write it again.
WRITE_TRAJ = os.environ.get('FUSE_WRITE_TRAJ', '0') == '1'

MIN_DIST = float(os.environ.get('FUSE_MIN_DIST', '1.0'))
OO_NOTE = 1.6   # O-O pairs shorter than this (and not rejected) are reported, not rejected
print(f"Collapse guard: relaxed structures with interatomic distances < {MIN_DIST} A are rejected")

# Optional energy floor (eV/atom): relaxed energies below it count as failed. Off unless set, because a
# sensible value depends on the chemistry. For In-Ga-Zn-O with MACE-OMAT, real structures sit around
# -4 to -6 eV/atom, so os.environ['FUSE_MIN_EPA'] = '-8' is a safe backstop there.
MIN_EPA = float(os.environ['FUSE_MIN_EPA']) if os.environ.get('FUSE_MIN_EPA') else None

def _too_close(atoms):
	if MIN_DIST <= 0:
		return None
	from ase.neighborlist import neighbor_list
	d = neighbor_list('d', atoms, MIN_DIST)
	return float(d.min()) if len(d) else None

def _short_oo(atoms):
	from ase.neighborlist import neighbor_list
	if 'O' not in atoms.get_chemical_symbols():
		return None
	i, j, d = neighbor_list('ijd', atoms, OO_NOTE)
	sym = atoms.get_chemical_symbols()
	oo = [x for a, b, x in zip(i, j, d) if sym[a] == 'O' and sym[b] == 'O']
	return float(min(oo)) if oo else None

def _max_force(atoms):
	import numpy as np
	return float(np.linalg.norm(atoms.get_forces(), axis=1).max())

calc = MACECalculator(model_paths=MACE_model_path, device=device, default_dtype="float64", cueq=cueq)
print(f"Using MACE model at: {MACE_model_path} with device={device}")



#atoms = bulk('Cu', 'fcc', a=3.58, cubic=True)
#
#atoms.set_calculator(calc)
#atoms.get_potential_energy()

def run_mace(atoms):
	ftol=0.05
	
	try:	
		lattice,positions,numbers=spglib.standardize_cell(atoms,symprec=1.e-5)
		temp2=Atoms(numbers=numbers,pbc=True)
		temp2.cell=lattice
		temp2.set_scaled_positions(positions)
		atoms=temp2.copy()
		#f=open("spglib.log",'w')
		#print("\n\nI'm using SPGLIB! ",str(i),"\n\n")
		#f.close()
    
	except:
		#f=open("spglib.log",'w')
		#print("\n\nI failed at using SPGLIB!! ",str(i),"\n\n")
		#f.close()
		pass

	atoms.calc=calc
	ecf= FrechetCellFilter(atoms)
	qn=FIRE(ecf)
	if WRITE_TRAJ:
		qn.attach(Trajectory("relax.traj","w",atoms))
	qn.run(fmax=0.1,steps=500)
	
	# reject structures FIRE could not bring near a minimum. They count as FAILED (energy 1e20), as in
	# the original code (where this branch raised NameError, which FUSE caught as a failure). Returning
	# their real energy let runaway relaxations (-10 to -32 eV/atom) become global minima (Dec 2026).
	fmax_fire = _max_force(atoms)
	if fmax_fire >= 0.5:
		print(f"Relax outcome: fire_unconverged (max force {fmax_fire:.2f} eV/A, "
		      f"E = {atoms.get_potential_energy()/len(atoms):.3f} eV/atom)")
		return atoms,1.e20,False

	try:	
		lattice,positions,numbers=spglib.standardize_cell(atoms,symprec=1.e-5)
		temp2=Atoms(numbers=numbers,pbc=True)
		temp2.cell=lattice
		temp2.set_scaled_positions(positions)
		atoms=temp2.copy()
		#f=open("spglib.log",'w')
		#print("\n\nI'm using SPGLIB! ",str(i),"\n\n")
		#f.close()
    
	except:
		#f=open("spglib.log",'w')
		#print("\n\nI failed at using SPGLIB!! ",str(i),"\n\n")
		#f.close()
		pass

#	#intermediate step, run short MD run
#	T=1000 #T in kelvin
#	total_time=5000 #time in fs
#	step_size = 5 #step size in fs
#	steps=total_time/step_size
#	dyn = Langevin(atoms, step_size * units.fs, T * units.kB, 0.002)

#	def printenergy(a=atoms):  # store a reference to atoms in the definition.
#	    """Function to print the potential, kinetic and total energy."""
#	    epot = a.get_potential_energy() / len(a)
#	    ekin = a.get_kinetic_energy() / len(a)
#	    print('Energy per atom: Epot = %.3feV  Ekin = %.3feV (T=%3.0fK)  '
#	          'Etot = %.3feV' % (epot, ekin, ekin / (1.5 * units.kB), epot + ekin))
	
	
#	dyn.attach(printenergy, interval=50)
	
#	# We also want to save the positions of all atoms after every 100th time step.
#	traj = Trajectory('moldyn3.traj', 'w', atoms)
#	dyn.attach(traj.write, interval=50)
	
	# Now run the dynamics
#	printenergy()
#	dyn.run(steps)
	
	#part 3, relax the full structure
	atoms.calc=calc   # spglib's standardised copy (if made) has no calculator
	ecf= FrechetCellFilter(atoms)
	qn=BFGS(ecf)
    #qn=BFGS(ecf)
	if WRITE_TRAJ:
		qn.attach(Trajectory("relax.traj","a",atoms))
	qn.run(fmax=ftol,steps=500)
	#write(j+"_after.cif",atoms)
	
	energy=atoms.get_potential_energy()
	fmax_final = _max_force(atoms)
	epa = energy/len(atoms)

	dmin = _too_close(atoms)
	if dmin is not None:
		print(f"Collapse guard: rejected {atoms.get_chemical_formula()} (shortest distance {dmin:.2f} A, "
		      f"E = {epa:.3f} eV/atom)")
		print("Relax outcome: collapse")
		return atoms,1.e20,False
	if MIN_EPA is not None and epa < MIN_EPA:
		print(f"Relax outcome: energy_floor (E = {epa:.3f} eV/atom < FUSE_MIN_EPA = {MIN_EPA})")
		return atoms,1.e20,False
	if fmax_final > ftol*1.2:
		# BFGS used its 500 steps without converging: failed, so an unrelaxed structure can't win
		print(f"Relax outcome: bfgs_unconverged (max force {fmax_final:.2f} eV/A, E = {epa:.3f} eV/atom)")
		return atoms,1.e20,False

	doo = _short_oo(atoms)
	if doo is not None:
		print(f"Relax note: O-O pair {doo:.2f} A (superoxide/peroxide-like), kept")
	print(f"Relax outcome: ok (E = {epa:.3f} eV/atom)" + (f" [O-O {doo:.2f} A]" if doo is not None else ""))
	return atoms,energy,True
