#!/usr/bin/env python3
# fuse_harvest_pool.py
# Collects the lowest-energy MACE-relaxed structures from every FUSE gn-boss pool
# (<run>/reference_structures/ranking.csv) into one folder, ready for uniqueness / hull filtering.
#
# FUSE's ranking step relaxes every pool structure with MACE and overwrites the .cif with the
# relaxed geometry, so these are finished candidates. With pull_spp_rank=False the best of them
# were often never used by the search, so they can beat the run's own global_minimum.cif.
#
# Usage: python3 fuse_harvest_pool.py <root_dir> <out_dir> [--top N] [--window EV] [--floor EV]
#                                     [--registry <registry.csv>] [--dry-run]
#   --top N        keep at most N structures per composition (default 20)
#   --window EV    keep only structures within EV eV/atom of that composition's best pool structure
#   --floor EV     energies below this (eV/atom) are treated as exploded relaxations (default -15)
#   --registry     FUSE registry; adds each composition's best FUSE result to the summary for comparison
#   --dry-run      report only, copy nothing
#
# Output: <out_dir>/<composition>_gnpool_<gn-boss id>.cif and <out_dir>/harvest_summary.csv
# (the gn-boss id's decimal point is written as 'p', e.g. _32_0p241155_254_4520, so names contain no extra dots)
#
# Pool structures from older FUSE runs may not be fully relaxed (the ranking relaxation stops after
# 500 steps either way), so re-relax them, e.g. with ML_runner.py, before using their energies.
# Identical pools (repeat runs with the old fixed gn-boss seed) are de-duplicated by file name.
# Converged runs zip their pool (reference_structures.zip) and delete the folder; those are read too.
# Entries listed in ranking.csv but absent were deleted by FUSE when it rejected them for the
# initial population, so they are reported as 'rejected_by_fuse' and skipped.
# Existing files in out_dir are never overwritten.

import argparse, csv, io, math, os, re, sys, zipfile

ELEMENTS = set('''H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se
Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb
Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu'''.split())
TOKEN = re.compile(r'([A-Z][a-z]?)(\d*)')


def is_formula(name):
    """True for names like In2Ga2ZnO7: only real element symbols, at least two elements."""
    if not re.fullmatch(r'([A-Z][a-z]?\d*)+', name):
        return False
    els = [el for el, _ in TOKEN.findall(name)]
    return len(els) >= 2 and all(el in ELEMENTS for el in els) and len(set(els)) == len(els)


def num(s):
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def composition_of(run_dir, root):
    """Nearest ancestor directory named as a formula (e.g. In2Ga2ZnO7), or None."""
    d = os.path.abspath(run_dir)
    root = os.path.abspath(root)
    while True:
        if is_formula(os.path.basename(d)):
            return os.path.basename(d)
        if d == root or os.path.dirname(d) == d:
            return None
        d = os.path.dirname(d)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root')
    ap.add_argument('out_dir')
    ap.add_argument('--top', type=int, default=20)
    ap.add_argument('--window', type=float, default=None)
    ap.add_argument('--floor', type=float, default=-15.0)
    ap.add_argument('--registry', default=None)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()

    out_abs = os.path.abspath(a.out_dir)
    cands = {}            # (comp, file) -> dict
    skipped = {'unphysical': 0, 'failed': 0, 'rejected_by_fuse': 0}
    no_comp = []
    pools = {'folder': 0, 'zip': 0}

    def add(comp, f, e, reader, src):
        key = (comp, f)
        c = cands.get(key)
        if c is None:
            cands[key] = {'comp': comp, 'file': f, 'energy': e, 'read': reader, 'src': src, 'n_sources': 1}
        else:
            c['n_sources'] += 1
            if e < c['energy']:
                c['energy'], c['read'], c['src'] = e, reader, src

    def read_pool(rows, exists, reader, src_of, comp):
        for row in rows:
            e = num(row.get('energy'))
            f = row.get('file', '')
            if e is None or e >= 1e19:
                skipped['failed'] += 1
                continue
            if e < a.floor:
                skipped['unphysical'] += 1
                continue
            if not f.endswith('.cif') or f in ('temp.cif', 'gnboss_temp.cif'):
                continue
            if not exists(f):
                skipped['rejected_by_fuse'] += 1
                continue
            add(comp, f, e, reader(f), src_of(f))

    for dirpath, dirnames, filenames in os.walk(a.root):
        if os.path.abspath(dirpath).startswith(out_abs):
            dirnames[:] = []
            continue
        here = os.path.basename(dirpath)
        # 1) unzipped pool folder
        if here == 'reference_structures' and 'ranking.csv' in filenames:
            comp = composition_of(os.path.dirname(dirpath), a.root)
            if comp is None:
                no_comp.append(dirpath); continue
            pools['folder'] += 1
            with open(os.path.join(dirpath, 'ranking.csv')) as fh:
                read_pool(csv.DictReader(fh),
                          exists=lambda f, d=dirpath: os.path.isfile(os.path.join(d, f)),
                          reader=lambda f, d=dirpath: (lambda: open(os.path.join(d, f), 'rb').read()),
                          src_of=lambda f, d=dirpath: os.path.join(d, f), comp=comp)
        # 2) zipped pool of a converged run (folder deleted by FUSE)
        if 'reference_structures.zip' in filenames and not os.path.isfile(
                os.path.join(dirpath, 'reference_structures', 'ranking.csv')):
            zpath = os.path.join(dirpath, 'reference_structures.zip')
            try:
                z = zipfile.ZipFile(zpath)
                names = set(z.namelist())
            except zipfile.BadZipFile:
                print(f"WARNING: unreadable zip {zpath}"); continue
            if 'ranking.csv' not in names:
                continue
            comp = composition_of(dirpath, a.root)
            if comp is None:
                no_comp.append(zpath); continue
            pools['zip'] += 1
            rows = csv.DictReader(io.TextIOWrapper(z.open('ranking.csv'), encoding='utf-8'))
            read_pool(list(rows),
                      exists=lambda f, n=names: f in n,
                      reader=lambda f, zp=zpath: (lambda: zipfile.ZipFile(zp).read(f)),
                      src_of=lambda f, zp=zpath: f"{zp}:{f}", comp=comp)

    # best FUSE result per composition from the registry
    fuse_best = {}
    if a.registry:
        with open(a.registry) as fh:
            for r in csv.DictReader(fh):
                e = num(r.get('energy_ev_per_atom'))
                if e is not None and e > a.floor:
                    s = r.get('stoich')
                    fuse_best[s] = min(e, fuse_best.get(s, e))

    by_comp = {}
    for c in cands.values():
        by_comp.setdefault(c['comp'], []).append(c)

    rows = []
    if not a.dry_run:
        os.makedirs(a.out_dir, exist_ok=True)
    print(f"pools read: {pools['folder']} folders + {pools['zip']} zips (converged runs); skipped entries: {skipped}")
    if no_comp:
        print(f"WARNING: {len(no_comp)} pools skipped, no composition-named folder above them, e.g.:")
        for x in no_comp[:5]: print("   ", x)
    print(f"{'composition':16s} {'unique':>6s} {'kept':>5s} {'pool best':>10s} {'FUSE best':>10s} {'pool-FUSE':>10s}")
    for comp in sorted(by_comp):
        lst = sorted(by_comp[comp], key=lambda c: c['energy'])
        best = lst[0]['energy']
        keep = [c for c in lst if a.window is None or c['energy'] - best <= a.window][:a.top]
        fb = fuse_best.get(comp)
        diff = f"{best - fb:+10.4f}" if fb is not None else f"{'':>10s}"
        fbs = f"{fb:10.4f}" if fb is not None else f"{'':>10s}"
        print(f"{comp:16s} {len(lst):6d} {len(keep):5d} {best:10.4f} {fbs} {diff}")
        for rank, c in enumerate(keep, 1):
            stem = os.path.splitext(c['file'])[0]
            stem = re.sub(r'^gnboss_[A-Za-z0-9]+_', '', stem)       # drop gn-boss's own formula prefix
            stem = stem.replace('.', 'p')                             # no dots: tools that split names on '.' collide
            out_name = f"{comp}_gnpool_{stem}.cif"
            dest = os.path.join(a.out_dir, out_name)
            status = 'dry-run'
            if not a.dry_run:
                data = c['read']()
                if os.path.exists(dest):
                    status = 'exists-identical' if open(dest, 'rb').read() == data else 'exists-DIFFERENT-not-copied'
                else:
                    with open(dest, 'wb') as fh:
                        fh.write(data)
                    status = 'copied'
            rows.append({'composition': comp, 'rank': rank, 'energy_ev_per_atom': f"{c['energy']:.6f}",
                         'above_pool_best_ev': f"{c['energy'] - best:.6f}",
                         'fuse_best_ev_per_atom': '' if fb is None else f"{fb:.6f}",
                         'below_fuse_best_ev': '' if fb is None else f"{fb - c['energy']:.6f}",
                         'out_file': out_name, 'source': c['src'], 'n_pools_containing': c['n_sources'],
                         'status': status})

    if rows and not a.dry_run:
        summ = os.path.join(a.out_dir, 'harvest_summary.csv')
        with open(summ, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\n{sum(r['status'] == 'copied' for r in rows)} copied, "
              f"{sum(r['status'].startswith('exists') for r in rows)} already present -> {a.out_dir}")
        print(f"summary: {summ}")
        bad = [r for r in rows if r['status'] == 'exists-DIFFERENT-not-copied']
        if bad:
            print(f"WARNING: {len(bad)} files already existed with different content and were not overwritten")
    if fuse_best:
        print("\npool-FUSE < 0: the pool's best structure is lower than any FUSE result for that composition.")
        print("Check those carefully (re-relax / DFT) before trusting them.")


if __name__ == '__main__':
    main()
