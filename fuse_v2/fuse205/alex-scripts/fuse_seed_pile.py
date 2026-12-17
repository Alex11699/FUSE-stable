#!/usr/bin/env python3
# fuse_seed_pile.py
# Builds a "seed pile" for FUSE from relaxed structures (e.g. MatterGen outputs after ML_runner):
# every structure is converted to CIF and filed by its ACTUAL composition (read from the atoms, not
# the file name), ready for fuse_setup_runs.sh --seed.
#
#   <out>/<Composition>/<name>.cif      e.g. seeds/In2Ga2Zn5O11/In2Ga2Zn5O11_Mat_R41_gen_3.cif
#   <out>/index.csv                     composition, file, natoms, energy_ev_per_atom, source
#
# Usage: python fuse_seed_pile.py <dir or glob> [...] --out <pile dir> [--dry-run] [--pattern '*.res']
#   e.g. python fuse_seed_pile.py ~/work/ML-opts/MatterGen/opts --out ~/work/ML-opts/FUSE_v2/seeds/mattergen
#   Directories are searched recursively for files matching --pattern (default *.res).
#   Only files with an energy (the .res TITL line) are used: relaxed outputs, not raw generator files.
#   The same file name found in several folders is filed once; if the copies differ (different energy
#   or atoms), the lowest-energy copy is kept and the clash is reported.
#   Composition folders use FUSE's element order where it applies (In, Ga, Zn, O, then the rest).
#   Existing CIFs in the pile are never overwritten; re-running adds only new structures.
#   --dry-run: report what would be filed, per composition, without writing anything.
#   --exclude-dirs: comma-separated folder names never searched (default: inputs,unconverged,
#     raw_structures,raw-unique - ML_runner inputs and failed relaxations, generator output).
#     --exclude-dirs '' searches everything.

import argparse, csv, glob, os, re, sys
from collections import defaultdict

ORDER = ['In', 'Ga', 'Zn', 'O']


def comp_name(symbols):
    from collections import Counter
    from math import gcd
    from functools import reduce
    c = Counter(symbols); g = reduce(gcd, c.values())
    els = [e for e in ORDER if e in c] + sorted(e for e in c if e not in ORDER)
    return ''.join(f"{e}{c[e] // g if c[e] // g > 1 else ''}" for e in els)


def read_res(path):
    """(symbols, energy per atom or None) from a .res, without ASE (fast)."""
    L = open(path).read().splitlines()
    sf = next((l.split()[1:] for l in L if l.startswith('SFAC')), None)
    if not sf or not L or not L[0].startswith('TITL'):
        return None, None
    at = [sf[int(l.split()[1]) - 1] for l in L if re.match(r'^[A-Z][a-z]? \d+ ', l)]
    try:
        e = float(L[0].split()[4]) / len(at)
    except (IndexError, ValueError, ZeroDivisionError):
        e = None
    return at, e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('sources', nargs='+'); ap.add_argument('--out', required=True)
    ap.add_argument('--pattern', default='*.res'); ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--exclude-dirs', default='inputs,unconverged,raw_structures,raw-unique')
    a = ap.parse_args()
    excl = {d.strip() for d in a.exclude_dirs.split(',') if d.strip()}

    files = []
    for s in a.sources:
        for p in (glob.glob(s) or [s]):
            if os.path.isdir(p):
                files += glob.glob(os.path.join(p, '**', a.pattern), recursive=True)
            elif os.path.isfile(p):
                files.append(p)
    files = sorted(set(os.path.abspath(x) for x in files))
    n_found = len(files)
    excluded = [f for f in files if excl & set(os.path.dirname(f).split(os.sep))]
    files = [f for f in files if f not in set(excluded)]
    best, clashes, no_energy, unreadable = {}, 0, 0, 0
    for f in files:
        try:
            at, e = read_res(f)
        except Exception:
            at, e = None, None
        if not at:
            unreadable += 1; continue
        if e is None or not (e == e) or abs(e) > 1e10:
            no_energy += 1; continue
        name = os.path.splitext(os.path.basename(f))[0]
        if name in best:
            if (best[name][1], best[name][0]) != (e, sorted(at)) :
                clashes += 1
                if e < best[name][1]:
                    best[name] = (sorted(at), e, f, at)
            continue
        best[name] = (sorted(at), e, f, at)

    by_comp = defaultdict(list)
    for name, (_, e, f, at) in best.items():
        by_comp[comp_name(at)].append((e, name, f, len(at)))

    print(f"{n_found} files found, {len(excluded)} skipped in excluded folders ({','.join(sorted(excl)) or 'none'})")
    print(f"{len(files)} files read; {len(best)} distinct structures with energies "
          f"({no_energy} without an energy, {unreadable} unreadable, {clashes} name clashes with different contents)")
    print(f"{len(by_comp)} compositions:")
    for c in sorted(by_comp, key=lambda c: -len(by_comp[c])):
        v = sorted(by_comp[c])
        print(f"  {c:16s} {len(v):5d}  best {v[0][0]:.3f} eV/atom  atoms {min(x[3] for x in v)}-{max(x[3] for x in v)}")
    if a.dry_run:
        print("dry run: nothing written"); return

    from ase.io import read, write
    os.makedirs(a.out, exist_ok=True)
    idx_path = os.path.join(a.out, 'index.csv'); new_idx = not os.path.exists(idx_path)
    written = skipped = failed = 0
    with open(idx_path, 'a', newline='') as fh:
        w = csv.writer(fh)
        if new_idx:
            w.writerow(['composition', 'file', 'natoms', 'energy_ev_per_atom', 'source'])
        for c, v in by_comp.items():
            d = os.path.join(a.out, c); os.makedirs(d, exist_ok=True)
            for e, name, f, n in sorted(v):
                dest = os.path.join(d, name + '.cif')
                if os.path.exists(dest):
                    skipped += 1; continue
                try:
                    write(dest, read(f, format='res'))
                except Exception as ex:
                    failed += 1; print(f"  could not convert {f}: {str(ex)[:60]}"); continue
                w.writerow([c, os.path.relpath(dest, a.out), n, f"{e:.6f}", f]); written += 1
    print(f"written {written}, already in the pile {skipped}, failed {failed} -> {a.out}")


if __name__ == '__main__':
    main()
