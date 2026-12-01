#!/usr/bin/env python3
# fuse_update_registry.py
# Updates registry rows with status=running, filling in results if complete
# Usage: python3 fuse_update_registry.py <registry.csv> <root_dir>
#
# Runs submitted with the auto-continuing submit_FUSE write ./fuse_state:
#   continuing <jobid> -> still running (a continuation is queued/running)
#   converged          -> status 'converged' (BH reached rmax)
#   limit              -> status 'complete'  (finished, NOT converged: MAX_CONT used up)
#   failed ...         -> status 'failed'
# Energy is taken from the most recent slurm output; time_taken is summed over all jobs.
# Runs without fuse_state (older submit_FUSE) are handled as before.

import csv, sys, os, re, glob
import spglib
from ase.io import read
from ase.formula import Formula

csv_path = sys.argv[1]
root_dir = sys.argv[2]

def get_slurm_status(dirpath, job_id):
    """Check slurm output for terminal status."""
    slurm_files = glob.glob(os.path.join(dirpath, f'slurm-{job_id}.out'))
    if not slurm_files:
        slurm_files = glob.glob(os.path.join(dirpath, 'slurm-*.out'))
    if not slurm_files:
        return 'running'

    with open(slurm_files[0]) as fh:
        lines = fh.readlines()

    # Check full file for traceback, last 50 lines for terminal status
    full_text = ''.join(lines)
    tail_text = ''.join(lines[-50:])

    if 'DUE TO TIME LIMIT' in tail_text:
        return 'timeout'
    if 'CANCELLED' in tail_text:
        return 'failed'
    if 'Traceback (most recent call last)' in full_text:
        return 'failed'
    if 'Error' in tail_text or 'error' in tail_text:
        return 'failed'
    if 'total time:' in tail_text:
        return 'no_cif'  # completed cleanly but no structure produced
    return 'running'


with open(csv_path) as f:
    rows = list(csv.DictReader(f))
    fieldnames = list(rows[0].keys())

updated = 0

def read_state(run_dir):
    try:
        with open(os.path.join(run_dir, 'fuse_state')) as fh:
            return fh.read().split()
    except OSError:
        return None


def hms(sec):
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


for row in rows:
    if row['status'] != 'running':
        continue

    run_dir = os.path.join(root_dir, row['path'])

    if not os.path.isdir(run_dir):
        print(f"  WARNING: directory not found: {row['path']}")
        continue

    state = read_state(run_dir)
    final_status = 'complete'
    if state:
        if state[0] == 'continuing':
            job = state[1] if len(state) > 1 else ''
            st = get_slurm_status(run_dir, job) if os.path.exists(os.path.join(run_dir, f'slurm-{job}.out')) else 'running'
            if st == 'timeout':
                row['status'] = 'timeout'
                print(f"  timeout (continuation job {job}): {row['path']}")
                updated += 1
            else:
                print(f"  still running (auto-continuation, job {job}): {row['path']}")
            continue
        if state[0] == 'failed':
            row['status'] = 'failed'
            print(f"  failed ({' '.join(state[1:])}): {row['path']}")
            updated += 1
            continue
        final_status = 'converged' if state[0] == 'converged' else 'complete'

    cif = os.path.join(run_dir, 'global_minimum.cif')

    if not os.path.exists(cif):
        slurm_status = get_slurm_status(run_dir, row['slurm_job_id'])
        if slurm_status != 'running':
            row['status'] = slurm_status
            print(f"  {slurm_status}: {row['path']}")
            updated += 1
        else:
            print(f"  still running: {row['path']}")
        continue

    # Has cif - extract results: energy from the most recent job, time summed over all jobs
    energy = time_taken = 'N/A'
    total_sec, n_times = 0, 0
    for sf in sorted(glob.glob(os.path.join(run_dir, 'slurm-*.out')), key=os.path.getmtime):
        with open(sf) as fh:
            for line in fh:
                m = re.search(r'Lowest energy structure is: \d+ with energy: ([-\d.]+) eV/atom', line)
                if m:
                    energy = m.group(1)
                m = re.search(r'total time: (\d+):(\d+):(\d+)', line)
                if m:
                    h, mi, se = map(int, m.groups())
                    total_sec += h * 3600 + mi * 60 + se
                    n_times += 1
    if n_times:
        time_taken = hms(total_sec)

    try:
        atoms = read(cif)
        cell = (atoms.get_cell(), atoms.get_scaled_positions(), atoms.get_atomic_numbers())
        sg = spglib.get_spacegroup(cell, symprec=1e-1)
        formula = str(Formula(atoms.get_chemical_formula()).reduce()[0])
    except Exception as e:
        print(f"  WARNING: could not read {cif}: {e}")
        sg = formula = 'N/A'

    row['status']             = final_status
    row['energy_ev_per_atom'] = energy
    row['space_group']        = sg
    row['formula_reduced']    = formula
    row['time_taken']         = time_taken

    print(f"  {final_status}: {row['path']} | {sg} | {energy} | {time_taken}")
    updated += 1

with open(csv_path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"\nDone — {updated} rows updated in {csv_path}")
