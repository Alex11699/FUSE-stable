#!/usr/bin/env python3
# fuse_pool_rank_test.py
# Retroactive test: could FUSE rank its gn-boss pool with cheap MACE single points (or gn-boss's own
# predicted energy) instead of fully relaxing every pool structure?
#
# For each finished run with a ranked pool it compares, for the same structures:
#   relaxed  : reference_structures/ranking.csv (what FUSE did: full MACE relaxation, eV/atom)
#   sp       : MACE single point on the original, unrelaxed gn-boss structure
#              (gn-boss/.../results/*/structures/gnboss_*.cif; ranking overwrote the copies in
#              reference_structures with relaxed ones, but gn-boss's own copies are untouched)
#   gn       : gn-boss's predicted energy, read from the file name (gnboss_<comp>_<n>_<E>_..., the
#              4th field); free, needs no MACE at all
# and reports Spearman rank correlation with the relaxed ranking, how many of the relaxed top-k
# each cheap ranking would also have picked, and where the relaxed best would have ranked.
#
# Usage: python fuse_pool_rank_test.py <runs root> [--top 30] [--max-per-run 400] [--csv out.csv]
#        Single points run on the GPU if there is one, otherwise CPU (fine: they're quick).
#        Model: $MACE_MODEL, else ~/mace_models/*omat*.model (same rule as FUSE).
# Runs whose gn-boss folder is gone (or only inside a zip) are listed and skipped.

import argparse, csv, glob, os, re, sys, time


def spearman(x, y):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y); n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float('nan')


def find_runs(root):
    for dirpath, dirnames, filenames in os.walk(root):
        if os.path.basename(dirpath) == 'reference_structures' and 'ranking.csv' in filenames:
            yield os.path.dirname(dirpath)
            dirnames[:] = []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root'); ap.add_argument('--top', type=int, default=30)
    ap.add_argument('--max-per-run', type=int, default=400)
    ap.add_argument('--csv', default='pool_rank_test.csv')
    a = ap.parse_args()

    import numpy as np, torch
    from ase.io import read
    from mace.calculators import MACECalculator
    model = os.environ.get('MACE_MODEL') or (sorted(glob.glob(os.path.expanduser('~/mace_models/*omat*.model'))) or [None])[0]
    if not model or not os.path.isfile(model):
        sys.exit('No MACE model: set MACE_MODEL or put an *omat*.model in ~/mace_models/')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    calc = MACECalculator(model_paths=model, device=dev, default_dtype='float64')
    print(f"model {model} on {dev}\n")

    out_rows, summary = [], []
    for run in sorted(find_runs(a.root)):
        name = os.path.relpath(run, a.root)
        rel = {}
        for r in csv.DictReader(open(os.path.join(run, 'reference_structures', 'ranking.csv'))):
            e = float(r['energy'])
            if abs(e) < 1e15 and r.get('converged', 'True') != 'False':
                rel[r['file']] = e
        originals = {os.path.basename(f): f for f in
                     glob.glob(os.path.join(run, 'gn-boss', '**', 'structures', 'gnboss_*.cif'), recursive=True)}
        common = sorted(set(rel) & set(originals))
        if len(common) < max(5, a.top // 3):
            print(f"{name}: skipped ({len(rel)} ranked, {len(originals)} gn-boss originals found, {len(common)} matched)")
            continue
        common = sorted(common, key=lambda f: rel[f])[:a.max_per_run] if len(common) > a.max_per_run else common
        t0 = time.time(); R, S, G, kept = [], [], [], []
        for f in common:
            try:
                at = read(originals[f]); at.calc = calc
                sp = at.get_potential_energy() / len(at)
            except Exception:
                continue
            fields = f[:-4].split('_')
            try:
                gn = float(fields[3])
            except (IndexError, ValueError):
                gn = float('nan')
            R.append(rel[f]); S.append(sp); G.append(gn); kept.append(f)
            out_rows.append(dict(run=name, file=f, natoms=len(at), relaxed=f"{rel[f]:.6f}", sp=f"{sp:.6f}", gn=gn))
        n = len(R); k = min(a.top, n)
        if n < 5:
            continue
        def top(v):
            return set(sorted(range(n), key=lambda i: v[i])[:k])
        best = min(range(n), key=lambda i: R[i])
        rank_of = lambda v: sorted(range(n), key=lambda i: v[i]).index(best) + 1
        gn_ok = all(g == g for g in G)
        row = dict(run=name, n=n, k=k,
                   rho_sp=spearman(R, S), overlap_sp=len(top(R) & top(S)), best_rank_sp=rank_of(S),
                   rho_gn=spearman(R, G) if gn_ok else float('nan'),
                   overlap_gn=len(top(R) & top(G)) if gn_ok else -1, best_rank_gn=rank_of(G) if gn_ok else -1,
                   relax_drop=1000 * float(np.median([s - r for s, r in zip(S, R)])), secs=time.time() - t0)
        summary.append(row)
        print(f"{name}: {n} structures | single point: rho {row['rho_sp']:.2f}, top-{k} overlap {row['overlap_sp']}/{k}, "
              f"relaxed-best ranked {row['best_rank_sp']} | gn-boss energy: rho {row['rho_gn']:.2f}, "
              f"overlap {row['overlap_gn']}/{k}, best ranked {row['best_rank_gn']} | median relaxation drop "
              f"{row['relax_drop']:.0f} meV/atom | {row['secs']:.0f} s")

    if out_rows:
        with open(a.csv, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(out_rows[0])); w.writeheader(); w.writerows(out_rows)
    if summary:
        med = lambda key: float(np.median([r[key] for r in summary if r[key] == r[key] and r[key] != -1]))
        print(f"\n{len(summary)} runs. Medians: single point rho {med('rho_sp'):.2f}, top-k overlap {med('overlap_sp'):.0f}, "
              f"relaxed-best rank {med('best_rank_sp'):.0f} | gn-boss energy rho {med('rho_gn'):.2f}, "
              f"overlap {med('overlap_gn'):.0f}, best rank {med('best_rank_gn'):.0f}")
        print(f"Relaxed-best 'rank' <= {a.top} means a cheap ranking would still have put the best structure "
              f"into the initial population. Per-structure energies: {a.csv}")


if __name__ == '__main__':
    main()
