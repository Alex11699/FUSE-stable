#!/usr/bin/env python3
# fuse_bh_curves.py
# Best-energy-so-far curves for FUSE runs, from <run>/restart/graph_output.csv, printed as a compact
# table so they can be pasted/compared without moving the files. Optionally writes the curves to a
# CSV and a plot.
#
# Usage: python3 fuse_bh_curves.py <run_dir or root> [...] [--every 25] [--csv curves.csv] [--png curves.png]
#
# graph_output.csv (FUSE 2.05), one row per relaxed structure in order:
#   move                  basin-hopping move number, or 'initial' for the initial population
#   type                  I (initial population) or S (basin-hopping step)
#   step                  structure number (matches structures/I-n.p, S-n.p)
#   energy                eV/atom; failed relaxations are 1e20 / n_atoms (~1e18)
#   temperature, current energy, global minimum energy (before this step), structure file name, accepted?
#
# Per run it prints: structures done, failed relaxations, acceptance rate, the best energy so far
# every --every structures (relative to the run's final best, in meV/atom), where the best was found,
# and which move types gave a new global minimum. A best far below the best of the initial
# population (default 300 meV/atom; real basin-hopping gains are typically tens of meV/atom) is
# flagged as suspect: a likely MACE artefact such as a collapsed structure.

import argparse, csv, glob, os, statistics as st
from collections import Counter

FAIL = 1e10


def find_graphs(paths):
    out = []
    for p in paths:
        if os.path.isfile(p):
            out.append((os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(p)))), p)); continue
        root = os.path.dirname(os.path.abspath(p.rstrip('/')))
        for dirpath, dirnames, filenames in os.walk(p):
            if 'graph_output.csv' in filenames and os.path.basename(dirpath) == 'restart':
                out.append((root, os.path.join(dirpath, 'graph_output.csv')))
                dirnames[:] = []
    return sorted(out, key=lambda t: t[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--every', type=int, default=25)
    ap.add_argument('--suspect', type=float, default=300.0, help='meV/atom, see above')
    ap.add_argument('--csv'); ap.add_argument('--png')
    a = ap.parse_args()

    graphs = find_graphs(a.paths)
    if not graphs:
        raise SystemExit('no restart/graph_output.csv found')
    curves, bests = {}, {}
    for root, g in graphs:
        run = os.path.relpath(os.path.dirname(os.path.dirname(os.path.abspath(g))), root)
        rows = list(csv.DictReader(open(g)))
        E = [float(r['energy']) for r in rows]
        ok = [e for e in E if e < FAIL]
        if not ok:
            print(f"{run}: no successful relaxations"); continue
        best, best_at, curve, newmin_moves = float('inf'), None, [], Counter()
        for i, (r, e) in enumerate(zip(rows, E), 1):
            if e < best and e < FAIL:
                if r['type'] == 'S' and best < float('inf'):
                    newmin_moves[r['move']] += 1
                best, best_at = e, (i, r['type'], r['step'])
            curve.append(best)
        final = best
        curves[run] = curve; bests[run] = final
        acc = [r['accepted?'] for r in rows if r['type'] == 'S' and r['accepted?'] in ('True', 'False')]
        okI = [e for r, e in zip(rows, E) if r['type'] == 'I' and e < FAIL]
        ref = min(okI) if okI else sorted(ok)[len(ok) // 2]
        suspect = (ref - final) * 1000 > a.suspect
        nI = sum(r['type'] == 'I' for r in rows)
        print(f"\n{run}: {len(rows)} structures ({nI} initial), {len(E) - len(ok)} failed, "
              f"accepted {sum(x == 'True' for x in acc)}/{len(acc)} steps")
        print(f"  best {final:.5f} eV/atom at structure #{best_at[0]} ({best_at[1]}-{best_at[2]})"
              + (f"   ** SUSPECT: {1000 * (ref - final):.0f} meV/atom below the best initial structure **" if suspect else ''))
        marks = list(range(a.every, len(curve) + 1, a.every))
        if not marks or marks[-1] != len(curve):
            marks.append(len(curve))
        print('  best so far, meV/atom above final:  ' +
              '  '.join(f"{m}:{1000 * (curve[m - 1] - final):.0f}" for m in marks))
        if newmin_moves:
            print('  new minima from moves: ' + ', '.join(f"{k}x{v}" for k, v in newmin_moves.most_common()))

    # runs of the same composition (same parent folder) should agree to within tens of meV/atom
    by_comp = {}
    for run, b in bests.items():
        by_comp.setdefault(os.path.dirname(run), []).append((run, b))
    for comp, lst in by_comp.items():
        for run, b in lst:
            others = [x for r, x in lst if r != run]
            if others and (st.median(others) - b) * 1000 > a.suspect:
                print(f"\n** SUSPECT: {run} best {b:.3f} eV/atom is {1000 * (st.median(others) - b):.0f} meV/atom "
                      f"below the other {comp or 'runs'} runs (median {st.median(others):.3f}) **")

    if a.csv:
        n = max(len(c) for c in curves.values())
        with open(a.csv, 'w', newline='') as fh:
            w = csv.writer(fh); runs = list(curves)
            w.writerow(['structure'] + runs)
            for i in range(n):
                w.writerow([i + 1] + [f"{curves[r][i]:.6f}" if i < len(curves[r]) else '' for r in runs])
        print(f"\nCurves written to {a.csv}")
    if a.png:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 5))
        for run, c in curves.items():
            ax.plot(range(1, len(c) + 1), [1000 * (x - c[-1]) for x in c], label=run)
        ax.set_xlabel('structures relaxed'); ax.set_ylabel('best so far, meV/atom above run best')
        ax.set_ylim(bottom=-5); ax.set_yscale('symlog', linthresh=10); ax.legend(fontsize=7); fig.tight_layout()
        fig.savefig(a.png, dpi=150); print(f"Plot written to {a.png}")


if __name__ == '__main__':
    main()
