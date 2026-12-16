#!/usr/bin/env python3
# fuse_cell_size_check.py
# Is the cell size (formula units, Z) set by max_atoms buying anything?
#
# A cell of Z formula units contains every structure whose repeat unit is a divisor of Z, plus
# structures that genuinely need all Z (cation orderings, stacking, tilts). This checks, per run:
#   * how FUSE's relaxed structures are spread over Z, and the best energy found at each Z
#   * for the run's best few structures: their Z, and the Z of their primitive cell (spglib) -
#     a best structure at Z=4 that reduces to Z=1 did not need the big cell.
#
# Input: harvest directories written by fuse_pickles_to_res.py (fuseall_summary.csv + .res files),
# or the summary csv paths directly. Several can be given; rows are combined.
#
# Usage: python3 fuse_cell_size_check.py <harvest_dir|summary.csv> [...] [--top 5] [--window 25]
#                                       [--runs 'Dec*'] [--out cell_size.csv]
#   --top N      primitive-cell analysis for up to N best structures per run (default 5) ...
#   --window M   ... that lie within M meV/atom of the run's best (default 25)
#   --runs GLOB  only runs whose label matches (fnmatch), e.g. '*-s3' or 'nopool*'
#   --out FILE   per-structure csv of the analysed best structures
#
# Z cap per run is read from the run's mlgen_mace_input.py (max_atoms), found via the summary's
# 'source' column, when that directory is still reachable; otherwise shown as '?'.
# Primitive cells at two tolerances: symprec 0.01 A (strict) and 0.1 A (loose, catches structures
# that are a repeat apart from small relaxation noise). Needs ase + spglib (FUSE_205 env has both).

import argparse, csv, fnmatch, math, os, re, sys
from collections import defaultdict
from functools import reduce

TOKEN = re.compile(r'([A-Z][a-z]?)(\d*)')


def fu_atoms(comp):
    counts = [int(n or 1) for _, n in TOKEN.findall(comp)]
    g = reduce(math.gcd, counts)
    return sum(c // g for c in counts)


def zcap_for(source, cache):
    # source = <run>/structures/S-12.p  or  <run>/structures.zip:S-12.p
    run = os.path.dirname(source.split('structures.zip:')[0].rstrip('/')) if 'structures.zip:' in source \
        else os.path.dirname(os.path.dirname(source))
    if run not in cache:
        cache[run] = None
        f = os.path.join(run, 'mlgen_mace_input.py')
        try:
            m = re.search(r'^max_atoms\s*=\s*(\d+)', open(f).read(), re.M)
            cache[run] = int(m.group(1)) if m else None
        except OSError:
            pass
    return cache[run]


def primitive_z(path, fu, symprec):
    import spglib
    from ase.io import read
    at = read(path, format='res')
    cell = (at.get_cell()[:], at.get_scaled_positions(), at.get_atomic_numbers())
    sg = spglib.get_spacegroup(cell, symprec=symprec) or 'P1 (1)'
    prim = spglib.find_primitive(cell, symprec=symprec)
    n = len(prim[2]) if prim is not None else len(at)
    return n / fu, sg


def zfmt(z):
    return str(int(round(z))) if abs(z - round(z)) < 1e-6 else f"{z:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inputs', nargs='+')
    ap.add_argument('--top', type=int, default=5)
    ap.add_argument('--window', type=float, default=25.0)
    ap.add_argument('--runs', default=None)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    runs, seen = defaultdict(list), set()
    for inp in a.inputs:
        summ = os.path.join(inp, 'fuseall_summary.csv') if os.path.isdir(inp) else inp
        base = os.path.dirname(os.path.abspath(summ))
        for r in csv.DictReader(open(summ)):
            if a.runs and not fnmatch.fnmatch(r['run'], a.runs):
                continue
            try:
                e = float(r['energy_ev_per_atom'])
            except ValueError:
                continue
            if r['file'] in seen:     # older summaries can list a file twice (re-converted runs)
                continue
            seen.add(r['file'])
            r['_e'] = e; r['_path'] = os.path.join(base, r['file'])
            runs[(r['composition'], r['run'])].append(r)
    if not runs:
        sys.exit('no structures found')

    cache, out_rows, agg = {}, [], defaultdict(int)
    print(f"{'composition':<14}{'run':<20}{'cap':>4}  {'structures per Z':<26}{'best per Z (meV/atom above run best)':<38}"
          f"{'best: Z -> prim Z (0.01/0.1 A)  space group'}")
    for (comp, label), recs in sorted(runs.items()):
        fu = fu_atoms(comp)
        recs.sort(key=lambda r: r['_e'])
        best = recs[0]['_e']
        by_z = defaultdict(list)
        for r in recs:
            by_z[int(r['natoms']) / fu].append(r['_e'])
        cap_atoms = zcap_for(recs[0].get('source', ''), cache) if recs[0].get('source') else None
        cap = str(cap_atoms // fu) if cap_atoms else '?'
        counts = ' '.join(f"{zfmt(z)}:{len(v)}" for z, v in sorted(by_z.items()))
        per_z = ' '.join(f"{zfmt(z)}:{1000 * (min(v) - best):.0f}" for z, v in sorted(by_z.items()))

        picked = [r for r in recs if 1000 * (r['_e'] - best) <= a.window][:a.top]
        first = None
        for r in picked:
            z = int(r['natoms']) / fu
            try:
                p1, _ = primitive_z(r['_path'], fu, 0.01)
                p2, sg = primitive_z(r['_path'], fu, 0.1)
            except Exception as ex:
                p1 = p2 = float('nan'); sg = f"unreadable ({type(ex).__name__})"
            row = dict(composition=comp, run=label, structure=r['structure'], energy_ev_per_atom=r['_e'],
                       dE_meV=round(1000 * (r['_e'] - best), 1), natoms=r['natoms'], Z=zfmt(z),
                       Z_cap=cap, Z_prim_001=zfmt(p1) if p1 == p1 else '', Z_prim_01=zfmt(p2) if p2 == p2 else '',
                       spacegroup_01=sg)
            out_rows.append(row)
            if first is None:
                first = row
                agg['runs'] += 1
                if cap != '?' and row['Z'] == cap:
                    agg['best_at_cap'] += 1
                if p2 == p2 and p2 < z - 1e-6:
                    agg['best_reduces'] += 1
                if z == min(by_z):
                    agg['best_at_smallest'] += 1
        print(f"{comp:<14}{label:<20}{cap:>4}  {counts:<26}{per_z:<38}"
              f"{first['Z']} -> {first['Z_prim_001']}/{first['Z_prim_01']}  {first['spacegroup_01']}")

    n = agg['runs']
    print(f"\n{n} runs. Best structure: at the Z cap in {agg['best_at_cap']}, "
          f"reduces to a smaller primitive cell (0.1 A) in {agg['best_reduces']}, "
          f"at the smallest Z the run visited in {agg['best_at_smallest']}.")
    print("Read 'best per Z' as: how much worse the best structure at each cell size is than the run's best. "
          "Large Z with Z_prim = Z means the big cell was genuinely used.")

    if a.out and out_rows:
        with open(a.out, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(out_rows[0])); w.writeheader(); w.writerows(out_rows)
        print(f"wrote {a.out} ({len(out_rows)} structures)")


if __name__ == '__main__':
    main()
