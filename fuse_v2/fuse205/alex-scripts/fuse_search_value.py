#!/usr/bin/env python3
# fuse_search_value.py
# How much does FUSE's basin hopping add over its initial population, and how soon does a run
# find its best structure? Answers both from fuseall_summary.csv (written by fuse_pickles_to_res.py),
# so it needs no pickles and no hull.
#
# Usage: python3 fuse_search_value.py <fuseall_summary.csv> [--tol 5] [--per-run runs.csv]
#
# Per run (composition + run label):
#   n_I, n_S         structures in the initial population / from basin-hopping steps
#   best_I, best_S   lowest energy (eV/atom) in each
#   gain_meV         best_I - best of the run (meV/atom): what basin hopping added (0 = nothing)
#   found_at         how many structures (in FUSE's order, I then S) it took to get within --tol
#                    meV/atom of the run's best
# Run types from the label: 'short' (…-sN), 'long' (algo, algo-N), 'other' (e.g. Bora's Try runs).
# cont1/ copies repeat their parent's structures; they are reported as separate runs.
# Energies are per atom, so comparisons within a run are fine; across cell sizes they are too.

import argparse, csv, re, statistics as st
from collections import defaultdict


def run_type(label):
    first = label.split('-cont')[0]
    if re.search(r'-s\d+$', first):
        return 'short'
    if re.fullmatch(r'(pso|rand|tpe|tperank|randrank|nopool|sample|seeded)(-\d+)?', first):
        return 'long'
    return 'other'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('summary'); ap.add_argument('--tol', type=float, default=5.0)
    ap.add_argument('--per-run', default=None)
    a = ap.parse_args()

    runs = defaultdict(list)
    for r in csv.DictReader(open(a.summary)):
        m = re.fullmatch(r'([IS])-(\d+)', r['structure'])
        if not m:
            continue
        runs[(r['composition'], r['run'])].append((int(m.group(2)), m.group(1), float(r['energy_ev_per_atom'])))

    rows = []
    for (comp, label), recs in sorted(runs.items()):
        recs.sort()
        I = [e for _, k, e in recs if k == 'I']; S = [e for _, k, e in recs if k == 'S']
        best = min(e for _, _, e in recs)
        found = next(i + 1 for i, (_, _, e) in enumerate(recs) if e <= best + a.tol / 1000)
        rows.append(dict(composition=comp, run=label, type=run_type(label), n_I=len(I), n_S=len(S),
                         best_I=min(I) if I else '', best_S=min(S) if S else '',
                         gain_meV=round(1000 * (min(I) - best), 1) if I else '',
                         found_at=found, n_total=len(recs)))

    if a.per_run:
        with open(a.per_run, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    print(f"{'type':<7}{'runs':>5}{'with BH':>9}{'BH beat I':>11}{'by >' + str(int(a.tol)) + ' meV':>11}"
          f"{'median gain':>13}{'median n':>10}{'median found_at':>17}")
    for t in ('short', 'long', 'other', 'all'):
        sel = [r for r in rows if t == 'all' or r['type'] == t]
        bh = [r for r in sel if r['n_S'] and r['n_I']]
        if not sel:
            continue
        beat = [r for r in bh if r['gain_meV'] > 0.1]
        big = [r for r in bh if r['gain_meV'] > a.tol]
        med = lambda xs: f"{st.median(xs):.1f}" if xs else '-'
        print(f"{t:<7}{len(sel):>5}{len(bh):>9}{len(beat):>11}{len(big):>11}"
              f"{med([r['gain_meV'] for r in bh]):>13}{med([r['n_total'] for r in sel]):>10}"
              f"{med([r['found_at'] for r in sel]):>17}")
    print(f"\n'BH beat I': runs whose best structure came from basin hopping rather than the initial population.")
    print(f"'found_at': structures needed to get within {a.tol:g} meV/atom of the run's best (compare with 'median n').")
    if a.per_run:
        print(f"Per-run table: {a.per_run}")


if __name__ == '__main__':
    main()
