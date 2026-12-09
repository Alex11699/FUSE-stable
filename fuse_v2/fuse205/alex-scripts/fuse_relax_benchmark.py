#!/usr/bin/env python3
# fuse_relax_benchmark.py
# Where does FUSE's relaxation time go? Relaxes the same structures several ways on one GPU and
# reports time, optimiser steps, atoms and the final energy against FUSE's current settings.
#
# Usage: python fuse_relax_benchmark.py <structure files ...> [--perturb <files ...>] [--variants ...]
#                                       [--rattle 0.15] [--strain 0.04] [--csv bench.csv] [--seed 0]
#   <structure files>: unrelaxed starts, e.g. gn-boss originals
#        (<run>/gn-boss/**/structures/gnboss_*.cif) - closest to what FUSE relaxes
#   --perturb: relaxed structures (e.g. fuseall .res) that are rattled (--rattle A) and strained
#        (--strain fraction) first, to mimic a basin-hopping move
#
# Variants (default: all):
#   fuse        FUSE now: float64, spglib standardize_cell, FIRE to 0.1 (<=500) + force check + BFGS to 0.05 (<=500), trajectory written
#   fuse_f32    as fuse, float32
#   fuse_nostd  as fuse, without standardize_cell
#   bfgs        float64, no standardize, one BFGS to 0.05 (<=500), trajectory written (like ML_runner)
#   fast        float32, no standardize, one BFGS to 0.05 (<=500), no trajectory
# All use FrechetCellFilter, cuEquivariance if available, and the model from $MACE_MODEL
# (else ~/mace_models/*omat*.model).

import argparse, csv, glob, os, statistics as st, sys, tempfile, time

VARIANTS = {
    'fuse':       dict(dtype='float64', std=True,  two_stage=True,  traj=True),
    'fuse_f32':   dict(dtype='float32', std=True,  two_stage=True,  traj=True),
    'fuse_nostd': dict(dtype='float64', std=False, two_stage=True,  traj=True),
    'bfgs':       dict(dtype='float64', std=False, two_stage=False, traj=True),
    'fast':       dict(dtype='float32', std=False, two_stage=False, traj=False),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='*'); ap.add_argument('--perturb', nargs='*', default=[])
    ap.add_argument('--variants', nargs='+', default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument('--rattle', type=float, default=0.15); ap.add_argument('--strain', type=float, default=0.04)
    ap.add_argument('--csv', default='relax_bench.csv'); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    import numpy as np, torch, spglib
    from ase import Atoms
    from ase.io import read, Trajectory
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE, BFGS
    from mace.calculators import MACECalculator

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if dev == 'cpu' and not os.environ.get('BENCH_CPU'):
        sys.exit('No GPU visible: this benchmark is meant to run in a GPU job')
    gpu = torch.cuda.get_device_name(0) if dev == 'cuda' else 'CPU'
    sync = torch.cuda.synchronize if dev == 'cuda' else (lambda: None)
    model = os.environ.get('MACE_MODEL') or (sorted(glob.glob(os.path.expanduser('~/mace_models/*omat*.model'))) or [None])[0]
    if not model:
        sys.exit('No MACE model: set MACE_MODEL')

    rng = np.random.default_rng(a.seed)
    starts = []
    for f in a.files:
        starts.append((os.path.basename(f), read(f)))
    for f in a.perturb:
        at = read(f)
        at.set_cell(at.cell @ (np.eye(3) + a.strain * rng.uniform(-1, 1, (3, 3))), scale_atoms=True)
        at.positions += rng.normal(0, a.rattle, at.positions.shape)
        starts.append((os.path.basename(f) + '+perturbed', at))
    if not starts:
        sys.exit('no structures given')

    calcs = {}
    def get_calc(dtype):
        if dtype not in calcs:
            torch.set_default_dtype(getattr(torch, dtype))
            try:
                calcs[dtype] = MACECalculator(model_paths=model, device=dev, default_dtype=dtype, cueq=(dev == 'cuda'))
            except Exception as e:
                print(f"cuEquivariance unavailable ({str(e)[:60]}); running without it")
                calcs[dtype] = MACECalculator(model_paths=model, device=dev, default_dtype=dtype)
            w = starts[0][1].copy(); w.calc = calcs[dtype]; w.get_potential_energy()   # warm-up
        return calcs[dtype]

    def standardize(at):
        try:
            lat, pos, num = spglib.standardize_cell((at.cell[:], at.get_scaled_positions(), at.numbers), symprec=1e-5)
            return Atoms(numbers=num, cell=lat, scaled_positions=pos, pbc=True)
        except Exception:
            return at

    tmp = tempfile.mkdtemp(dir='.')
    rows = []
    print(f"GPU {gpu}; {len(starts)} structures x {len(a.variants)} variants\n")
    order = sorted(a.variants, key=lambda v: VARIANTS[v]['dtype'] != 'float64')
    for v in order:
        cfg = VARIANTS[v]
        for name, at0 in starts:
            at = standardize(at0.copy()) if cfg['std'] else at0.copy()
            at.calc = get_calc(cfg['dtype'])
            steps, ok = 0, True
            sync(); t0 = time.time()
            try:
                if cfg['two_stage']:
                    opt = FIRE(FrechetCellFilter(at), logfile=None)
                    if cfg['traj']: opt.attach(Trajectory(os.path.join(tmp, 'r.traj'), 'w', at))
                    opt.run(fmax=0.1, steps=500); steps += opt.nsteps
                    if np.linalg.norm(at.get_forces(), axis=1).max() >= 0.5:
                        ok = False
                    elif cfg['std']:
                        at = standardize(at); at.calc = get_calc(cfg['dtype'])
                if ok:
                    opt = BFGS(FrechetCellFilter(at), logfile=None)
                    if cfg['traj']: opt.attach(Trajectory(os.path.join(tmp, 'r.traj'), 'w', at))
                    opt.run(fmax=0.05, steps=500); steps += opt.nsteps
                e = at.get_potential_energy() / len(at)
                fmax = float(np.linalg.norm(at.get_forces(), axis=1).max())
            except Exception as ex:
                e, fmax, ok = float('nan'), float('nan'), False
                print(f"  {name} {v}: failed ({str(ex)[:60]})")
            sync(); dt = time.time() - t0
            rows.append(dict(structure=name, variant=v, natoms_in=len(at0), natoms=len(at), steps=steps,
                             seconds=round(dt, 2), ms_per_step=round(1000 * dt / max(steps, 1), 1),
                             energy=e, fmax=fmax, ok=ok and fmax <= 0.06))
            print(f"  {name[:40]:40s} {v:11s} {len(at):4d} atoms {steps:5d} steps {dt:7.1f} s  E {e:.4f}  ok {rows[-1]['ok']}")

    with open(a.csv, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    refv = next((v for v in ('fuse', 'fuse_f32') if any(r['variant'] == v and r['ok'] for r in rows)), None)
    ref = {r['structure']: r['energy'] for r in rows if r['variant'] == refv}
    print(f"\nSummary on {gpu}, {torch.get_num_threads()} CPU threads (medians over structures; dE vs '{refv}' in meV/atom,"
          f" positive = higher than {refv}):")
    print(f"{'variant':11s}{'total s':>9s}{'s/relax':>9s}{'steps':>7s}{'ms/step':>9s}{'atoms':>7s}{'ok':>6s}{'|dE|':>7s}{'>5 meV higher':>15s}{'>5 meV lower':>14s}")
    for v in a.variants:
        rr = [r for r in rows if r['variant'] == v]
        dE = [1000 * (r['energy'] - ref[r['structure']]) for r in rr
              if r['structure'] in ref and r['energy'] == r['energy'] and ref[r['structure']] == ref[r['structure']]]
        print(f"{v:11s}{sum(r['seconds'] for r in rr):9.0f}{st.median(r['seconds'] for r in rr):9.1f}"
              f"{st.median(r['steps'] for r in rr):7.0f}{st.median(r['ms_per_step'] for r in rr):9.1f}"
              f"{st.median(r['natoms'] for r in rr):7.0f}{sum(r['ok'] for r in rr):>4d}/{len(rr):<2d}"
              + (f"{st.median(abs(x) for x in dE):7.1f}{sum(x > 5 for x in dE):>9d}/{len(dE):<5d}{sum(x < -5 for x in dE):>8d}/{len(dE)}"
                 if dE and v != refv else ''))
    print(f"\nPer-relaxation results: {a.csv}")


if __name__ == '__main__':
    main()
